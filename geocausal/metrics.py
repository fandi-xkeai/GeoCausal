"""Evaluate factual prediction and treatment effects on the original outcome scale."""

from __future__ import annotations

from typing import Dict

import torch


@torch.no_grad()
def split_metrics(
    y0_normalized: torch.Tensor,
    y1_normalized: torch.Tensor,
    treatment: torch.Tensor,
    factual_true: torch.Tensor,
    tau_true: torch.Tensor,
    mask: torch.Tensor,
    outcome_mean: float,
    outcome_std: float,
    prefix: str,
) -> Dict[str, float]:

    y0 = y0_normalized * outcome_std + outcome_mean
    y1 = y1_normalized * outcome_std + outcome_mean
    factual_hat = treatment * y1 + (1.0 - treatment) * y0
    tau_hat = y1 - y0

    factual_mse = torch.mean((factual_hat[mask] - factual_true[mask]).pow(2))
    
    ite_mse = torch.mean((tau_hat[mask] - tau_true[mask]).pow(2))
    pehe = torch.sqrt(ite_mse.clamp_min(0.0))
    ate_hat = torch.mean(tau_hat[mask])
    ate_true = torch.mean(tau_true[mask])
    ate_error = torch.abs(ate_hat - ate_true)
    tau_hat_std = torch.std(tau_hat[mask], unbiased=False)
    tau_true_std = torch.std(tau_true[mask], unbiased=False)
    return {
        f"{prefix}_factual_mse": float(factual_mse.cpu()),
        f"{prefix}_ite_mse": float(ite_mse.cpu()),
        f"{prefix}_pehe": float(pehe.cpu()),
        f"{prefix}_ate_hat": float(ate_hat.cpu()),
        f"{prefix}_ate_true": float(ate_true.cpu()),
        f"{prefix}_ate_err": float(ate_error.cpu()),
        f"{prefix}_tau_hat_std": float(tau_hat_std.cpu()),
        f"{prefix}_tau_true_std": float(tau_true_std.cpu()),
    }
