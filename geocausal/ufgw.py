from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import torch
import torch.nn.functional as F
from .graph import normalize_geometry_pair


@dataclass
class UFGWConfig:


    alpha: float = 0.5
    rho: float = 1.0
    eps: float = 0.001
    plan_lr: float = 0.05
    plan_steps: int = 60
    plan_tol: float = 1e-07
    geometry_normalization: str = "independent_max"
    geometry_quantile: float = 0.95
    feature_cost_normalization: str = "none"


def ufgw_feature_pull_from_plan(
    z_treated: torch.Tensor,
    z_control: torch.Tensor,
    gamma: torch.Tensor,
    feature_cost_normalization: str = "none",
) -> torch.Tensor:





    feature_cost = torch.cdist(z_treated, z_control, p=2).pow(2)
    if feature_cost_normalization == "dimension":
        feature_cost = feature_cost / max(1, z_treated.shape[1])
    elif feature_cost_normalization != "none":
        raise ValueError("feature_cost_normalization must be 'none' or 'dimension'.")
    gamma_local = gamma.to(device=z_treated.device, dtype=z_treated.dtype)
    return torch.sum(feature_cost * gamma_local)


def generalized_kl(
    p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12
) -> torch.Tensor:

    q_safe = q.clamp_min(eps)
    log_term = torch.where(
        p > 0, p * torch.log(p.clamp_min(eps) / q_safe), torch.zeros_like(p)
    )
    return torch.sum(log_term - p + q)


def ufgw_objective_from_plan(
    z_treated: torch.Tensor,
    z_control: torch.Tensor,
    c_treated: torch.Tensor,
    c_control: torch.Tensor,
    gamma: torch.Tensor,
    alpha: float,
    rho: float,
    eps: float,
    geometry_normalization: str = "independent_max",
    geometry_quantile: float = 0.95,
    source_weights: Optional[torch.Tensor] = None,
    target_weights: Optional[torch.Tensor] = None,
    feature_cost_normalization: str = "none",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

    (n_treated, n_control) = gamma.shape
    dtype = z_treated.dtype
    device = z_treated.device
    gamma_local = gamma.to(device=device, dtype=dtype)
    feature = ufgw_feature_pull_from_plan(
        z_treated, z_control, gamma_local, feature_cost_normalization
    )
    (c1, c0) = normalize_geometry_pair(
        c_treated.to(device=device, dtype=dtype),
        c_control.to(device=device, dtype=dtype),
        geometry_normalization,
        geometry_quantile,
    )
    row_mass = gamma_local.sum(dim=1)
    col_mass = gamma_local.sum(dim=0)
    structural = (
        row_mass @ (c1.pow(2) @ row_mass)
        + col_mass @ (c0.pow(2) @ col_mass)
        - 2.0 * torch.trace(c1.t() @ gamma_local @ c0 @ gamma_local.t())
    ).clamp_min(0.0)
    a = (
        torch.full((n_treated,), 1.0 / n_treated, device=device, dtype=dtype)
        if source_weights is None
        else source_weights.to(device=device, dtype=dtype)
    )
    b = (
        torch.full((n_control,), 1.0 / n_control, device=device, dtype=dtype)
        if target_weights is None
        else target_weights.to(device=device, dtype=dtype)
    )
    a = a / a.sum().clamp_min(1e-12)
    b = b / b.sum().clamp_min(1e-12)
    marginal = generalized_kl(torch.outer(row_mass, row_mass), torch.outer(a, a))
    marginal = marginal + generalized_kl(
        torch.outer(col_mass, col_mass), torch.outer(b, b)
    )
    total_mass = gamma_local.sum().clamp_min(1e-12)
    reference = torch.outer(a, b).clamp_min(1e-12)
    log_ratio_sum = torch.where(
        gamma_local > 0,
        gamma_local * torch.log(gamma_local.clamp_min(1e-12) / reference),
        torch.zeros_like(gamma_local),
    ).sum()
    entropic_kl = (
        2.0 * total_mass * log_ratio_sum - total_mass.pow(2) + 1.0
    ).clamp_min(0.0)
    total = (
        (1.0 - alpha) * feature
        + alpha * structural
        + rho * marginal
        + eps * entropic_kl
    )
    components = {
        "ufgw_feature": feature.detach(),
        "ufgw_structural": structural.detach(),
        "ufgw_marginal": marginal.detach(),
        "ufgw_entropy": entropic_kl.detach(),
        "ufgw_mass": total_mass.detach(),
        "ufgw_total": total.detach(),
    }
    return (total, components)


def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:

    return torch.log(torch.expm1(value.clamp_min(1e-12))).clamp(min=-30.0, max=20.0)


class UFGWSolver:


    def __init__(self, config: UFGWConfig):
        self.config = config
        self.last_loss: Dict[str, float] = {}

    def solve_plan(
        self,
        z_treated: torch.Tensor,
        z_control: torch.Tensor,
        c_treated: torch.Tensor,
        c_control: torch.Tensor,
        device: torch.device,
        init_plan: Optional[torch.Tensor] = None,
        source_weights: Optional[torch.Tensor] = None,
        target_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._solve_with_torch(
            z_treated,
            z_control,
            c_treated,
            c_control,
            init_plan,
            source_weights,
            target_weights,
        )

    def _solve_with_torch(
        self,
        z_treated: torch.Tensor,
        z_control: torch.Tensor,
        c_treated: torch.Tensor,
        c_control: torch.Tensor,
        init_plan: Optional[torch.Tensor],
        source_weights: Optional[torch.Tensor],
        target_weights: Optional[torch.Tensor],
    ) -> torch.Tensor:

        z1 = z_treated.detach()
        z0 = z_control.detach()
        (n1, n0) = (z1.shape[0], z0.shape[0])
        a = (
            torch.full((n1,), 1.0 / n1, device=z1.device, dtype=z1.dtype)
            if source_weights is None
            else source_weights.detach().to(device=z1.device, dtype=z1.dtype)
        )
        b = (
            torch.full((n0,), 1.0 / n0, device=z1.device, dtype=z1.dtype)
            if target_weights is None
            else target_weights.detach().to(device=z1.device, dtype=z1.dtype)
        )
        a = a / a.sum().clamp_min(1e-12)
        b = b / b.sum().clamp_min(1e-12)
        if init_plan is None or tuple(init_plan.shape) != (n1, n0):
            initial = torch.outer(a, b)
        else:
            initial = (
                init_plan.detach().to(device=z1.device, dtype=z1.dtype).clamp_min(1e-12)
            )
        initial = initial
        logits = torch.nn.Parameter(_inverse_softplus(initial))
        optimizer = torch.optim.Adam([logits], lr=self.config.plan_lr)
        previous = None
        for step in range(self.config.plan_steps):
            optimizer.zero_grad(set_to_none=True)
            gamma = F.softplus(logits) + 1e-12
            (loss, components) = ufgw_objective_from_plan(
                z1,
                z0,
                c_treated,
                c_control,
                gamma,
                self.config.alpha,
                self.config.rho,
                self.config.eps,
                self.config.geometry_normalization,
                self.config.geometry_quantile,
                a,
                b,
                self.config.feature_cost_normalization,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "The internal UFGW objective became non-finite."
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([logits], max_norm=10.0)
            optimizer.step()
            with torch.no_grad():
                logits.clamp_(-30.0, 20.0)
                feasible = F.softplus(logits) + 1e-12
                logits.copy_(_inverse_softplus(feasible))
            current = float(loss.detach().cpu())
            if previous is not None:
                relative_change = abs(current - previous) / max(1.0, abs(previous))
                if relative_change < self.config.plan_tol:
                    break
            previous = current
        result = (F.softplus(logits.detach()) + 1e-12).detach()
        (_, final_components) = ufgw_objective_from_plan(
            z1,
            z0,
            c_treated,
            c_control,
            result,
            self.config.alpha,
            self.config.rho,
            self.config.eps,
            self.config.geometry_normalization,
            self.config.geometry_quantile,
            a,
            b,
            self.config.feature_cost_normalization,
        )
        self.last_loss = {
            key: float(value.cpu()) for (key, value) in final_components.items()
        }
        self.last_loss["plan_steps_used"] = float(step + 1)
        return result
