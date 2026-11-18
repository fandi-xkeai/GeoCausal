from __future__ import annotations
import torch
import torch.nn as nn
from .data import RealNetworkData
from .model import GeoCausalPredictor
from .metrics import split_metrics


def _factual_loss(
    output: dict[str, torch.Tensor],
    treatment: torch.Tensor,
    outcome: torch.Tensor,
    *,
    reweight: bool,
) -> torch.Tensor:
    factual = treatment * output["y1"] + (1.0 - treatment) * output["y0"]
    residual = (factual - outcome).pow(2)
    if not reweight:
        return residual.mean()
    probability = treatment.mean().clamp(0.0001, 1.0 - 0.0001)
    weights = treatment / (2.0 * probability) + (1.0 - treatment) / (
        2.0 * (1.0 - probability)
    )
    return (weights * residual).mean()


@torch.no_grad()
def _evaluate_output(
    output: dict[str, torch.Tensor],
    data: RealNetworkData,
    *,
    include_test: bool = False,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    splits = [("train", data.train_mask), ("val", data.val_mask)]
    if include_test:
        splits.append(("test", data.test_mask))
    for name, mask in splits:
        metrics.update(
            split_metrics(
                output["y0"],
                output["y1"],
                data.t,
                data.y_factual,
                data.tau,
                mask,
                data.outcome_mean,
                data.outcome_std,
                name,
            )
        )
    return metrics


@torch.no_grad()
def evaluate(
    model: GeoCausalPredictor,
    data: RealNetworkData,
    adjacency: torch.Tensor,
    *,
    include_test: bool = False,
) -> dict[str, float]:
    model.eval()
    return _evaluate_output(model(data.x, adjacency), data, include_test=include_test)


def _best_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for (name, tensor) in model.state_dict().items()
    }
