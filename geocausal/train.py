from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from .graph import (
    gcn_normalized_adjacency,
    scipy_to_torch_sparse,
    select_ufgw_support,
    support_geometry_matrices,
)
from .ufgw import UFGWConfig, UFGWSolver
from .model import GeoCausalPredictor
from .evaluate import _factual_loss, evaluate, _best_state
from .utils import resolve_device, save_json, _write_csv


def _prepare_geometry(data, cli, seed, run_dir):
    (treated, control) = select_ufgw_support(
        data.t.numpy().astype(np.int64),
        data.train_mask.numpy().astype(bool),
        cli.support_per_group,
        seed + 101,
        data.structure_coordinates,
    )
    (c1, c0) = support_geometry_matrices(data.structure_coordinates, treated, control)
    np.savez_compressed(
        run_dir / "fixed_support_geometry.npz",
        treated_idx=treated,
        control_idx=control,
        c_treated=c1,
        c_control=c0,
    )
    return (treated, control, c1, c0)


def _schedule_eta(epoch: int, target: float, warmup: int, ramp: int) -> float:
    if epoch <= warmup:
        return 0.0
    if ramp <= 0:
        return target
    return target * min(1.0, (epoch - warmup) / ramp)


def train_one(
    eta: float, data, cli: argparse.Namespace, run_dir: Path, seed: int
) -> dict:
    (treated_np, control_np, c1_np, c0_np) = _prepare_geometry(data, cli, seed, run_dir)
    device = resolve_device(cli.device)
    data.to(device)
    adjacency_source = data.adjacency
    adjacency = scipy_to_torch_sparse(
        gcn_normalized_adjacency(adjacency_source), device
    )
    treated = torch.as_tensor(treated_np, dtype=torch.long, device=device)
    control = torch.as_tensor(control_np, dtype=torch.long, device=device)
    c1 = torch.as_tensor(c1_np, dtype=torch.float32, device=device)
    c0 = torch.as_tensor(c0_np, dtype=torch.float32, device=device)
    model = GeoCausalPredictor(data.x.shape[1]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cli.learning_rate, weight_decay=cli.weight_decay
    )
    solver = UFGWSolver(
        UFGWConfig(
            alpha=cli.ufgw_alpha,
            rho=cli.ufgw_rho,
            eps=cli.ufgw_eps,
            plan_lr=cli.plan_lr,
            plan_steps=cli.plan_steps,
            plan_tol=cli.plan_tol,
            geometry_normalization="shared_quantile",
            geometry_quantile=0.95,
            feature_cost_normalization="dimension",
        )
    )
    best_score = float("inf")
    best_epoch = 0
    best_state = None
    gamma = None
    cached_transport_components = {
        "ufgw_feature": 0.0,
        "ufgw_structural": 0.0,
        "ufgw_marginal": 0.0,
        "ufgw_entropy": 0.0,
        "ufgw_mass": 0.0,
        "ufgw_total": 0.0,
    }
    rows: list[dict] = []
    started = time.time()
    for epoch in range(1, cli.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(data.x, adjacency)
        prediction = _factual_loss(
            {key: value[data.train_mask] for (key, value) in output.items()},
            data.t[data.train_mask],
            data.y_factual_normalized[data.train_mask],
            reweight=False,
        )
        balance = prediction.new_zeros(())
        weighted_balance = prediction.new_zeros(())
        marginal_factual = prediction.new_zeros(())
        eta_effective = 0.0
        components = {
            "ufgw_feature": 0.0,
            "ufgw_structural": 0.0,
            "ufgw_marginal": 0.0,
            "ufgw_entropy": 0.0,
            "ufgw_mass": 0.0,
            "ufgw_ess_treated": 0.0,
            "ufgw_ess_control": 0.0,
        }
        eta_effective = _schedule_eta(
            epoch, eta, cli.factual_warmup_epochs, cli.eta_ramp_epochs
        )
        if eta_effective > 0:
            if gamma is None or (epoch - 1) % cli.ufgw_every == 0:
                gamma = solver.solve_plan(
                    output["representation"][treated],
                    output["representation"][control],
                    c1,
                    c0,
                    device,
                    gamma,
                ).detach()
                cached_transport_components.update(
                    {
                        key: float(value)
                        for (key, value) in solver.last_loss.items()
                        if key in cached_transport_components
                    }
                )
            components.update(cached_transport_components)
            balance = prediction.new_tensor(cached_transport_components["ufgw_total"])
            gamma_detached = gamma.detach()
            treated_weights = gamma_detached.sum(dim=1)
            control_weights = gamma_detached.sum(dim=0)
            components["ufgw_ess_treated"] = float(
                (
                    treated_weights.sum().pow(2)
                    / treated_weights.pow(2).sum().clamp_min(1e-12)
                ).cpu()
            )
            components["ufgw_ess_control"] = float(
                (
                    control_weights.sum().pow(2)
                    / control_weights.pow(2).sum().clamp_min(1e-12)
                ).cpu()
            )
            treated_error = (
                output["y1"][treated] - data.y_factual_normalized[treated]
            ).pow(2)
            control_error = (
                output["y0"][control] - data.y_factual_normalized[control]
            ).pow(2)
            marginal_factual = 0.5 * (
                torch.sum(treated_weights * treated_error)
                / treated_weights.sum().clamp_min(1e-12)
                + torch.sum(control_weights * control_error)
                / control_weights.sum().clamp_min(1e-12)
            )
            weighted_balance = eta_effective * (marginal_factual - prediction)
        objective = prediction + weighted_balance
        if not torch.isfinite(objective):
            raise FloatingPointError("GeoCausal objective became non-finite")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        optimizer.step()
        if epoch % cli.eval_every == 0 or epoch == cli.epochs:
            metrics = evaluate(model, data, adjacency)
            score = metrics[cli.selection_metric]
            if score < best_score:
                best_score = score
                best_epoch = epoch
                best_state = _best_state(model)
            ratio = float(
                weighted_balance.detach().abs().cpu()
                / prediction.detach().abs().clamp_min(1e-12).cpu()
            )
            row = {
                "epoch": epoch,
                "loss_prediction": float(prediction.detach().cpu()),
                "loss_balance": float(balance.detach().cpu()),
                "loss_balance_weighted": float(weighted_balance.detach().cpu()),
                "loss_marginal_factual": float(marginal_factual.detach().cpu()),
                "loss_total": float(objective.detach().cpu()),
                "balance_to_prediction_ratio": ratio,
                "eta_effective": eta_effective,
                **components,
                **metrics,
            }
            rows.append(row)
            print(
                f"{'ufgw_marginal'} eta={eta:g} epoch={epoch} total={row['loss_total']:.5f} bal/pred={ratio:.4f} {cli.selection_metric}={score:.5f} best={best_score:.5f}",
                flush=True,
            )
    assert best_state is not None
    model.load_state_dict(best_state)
    metrics = evaluate(model, data, adjacency, include_test=True)
    torch.save(best_state, run_dir / "best_model.pt")
    _write_csv(run_dir / "training.csv", rows)
    summary = {
        "method": "GeoCausal",
        "backbone": "GeoCausalPredictor",
        "test_evaluated_after_model_selection": bool(True),
        "selection_metric": cli.selection_metric,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "elapsed_seconds": time.time() - started,
        "parameter_count": sum((item.numel() for item in model.parameters())),
        "hyperparameters": {
            "gcn_layers": 2,
            "hidden_dim": 100,
            "outcome_layers": 2,
            "dropout": 0.1,
            "epochs": cli.epochs,
            "learning_rate": cli.learning_rate,
            "weight_decay": cli.weight_decay,
            "balance_mode": "ufgw_marginal",
            "ufgw_eta": eta,
            "ufgw_alpha": cli.ufgw_alpha,
            "ufgw_rho": cli.ufgw_rho,
            "ufgw_eps": cli.ufgw_eps,
            "ufgw_feature_cost_normalization": "dimension",
            "support_per_group": cli.support_per_group,
            "support_mode": "fixed role_stratified",
            "geometry_mode": "local_role",
            "geometry_normalization": "shared_quantile_0.95",
            "factual_warmup_epochs": cli.factual_warmup_epochs,
            "eta_ramp_epochs": cli.eta_ramp_epochs,
            "ufgw_every": cli.ufgw_every,
            "plan_steps": cli.plan_steps,
        },
        **data.meta,
        **metrics,
    }
    save_json(summary, run_dir / "summary.json")
    return summary
