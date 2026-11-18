"""Load prepared network covariates and one semisynthetic repetition."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
import numpy as np
import scipy.sparse as sp
import torch


@dataclass
class RealNetworkData:
    x: torch.Tensor
    t: torch.Tensor
    y_factual: torch.Tensor
    y_factual_normalized: torch.Tensor
    mu0: torch.Tensor
    mu1: torch.Tensor
    tau: torch.Tensor
    labels: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    adjacency: sp.csr_matrix
    outcome_mean: float
    outcome_std: float
    meta: Dict[str, object]
    structure_coordinates: np.ndarray | None = None

    def to(self, device: torch.device) -> "RealNetworkData":
        for name in (
            "x",
            "t",
            "y_factual",
            "y_factual_normalized",
            "mu0",
            "mu1",
            "tau",
            "labels",
            "train_mask",
            "val_mask",
            "test_mask",
        ):
            setattr(self, name, getattr(self, name).to(device))
        return self


def _mask_from_indices(n_nodes: int, indices: np.ndarray) -> torch.Tensor:
    mask = torch.zeros(n_nodes, dtype=torch.bool)
    mask[torch.as_tensor(indices, dtype=torch.long)] = True
    return mask


def required_data_files(data_root: str | Path, dataset: str, exp_id: int, version: str):

    root = Path(data_root)
    processed = root / "processed" / dataset
    generated = root / "semisynthetic" / version / dataset
    feature_path = (
        processed / "features_model.npz"
        if (processed / "features_model.npz").exists()
        else processed / "features_model.npy"
    )
    required = [
        feature_path,
        processed / "adjacency.npz",
        processed / "structure_coordinates.npy",
        generated / "fixed_mechanism.npz",
        generated / f"replicate_{exp_id}.npz",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing generated data files: {missing}")
    return required


def load_new_network_data(
    data_root: str | Path,
    dataset: str,
    exp_id: int,
    version: str,
) -> RealNetworkData:

    condition = None
    required = required_data_files(data_root, dataset, exp_id, version)
    feature_path = required[0]
    if feature_path.suffix == ".npz":
        features = sp.load_npz(feature_path).tocsr().astype(np.float32).toarray()
    else:
        features = np.asarray(np.load(feature_path, mmap_mode="c"), dtype=np.float32)
    adjacency = sp.load_npz(required[1]).tocsr().astype(np.float32)
    structure = np.load(required[2]).astype(np.float32)
    fixed = np.load(required[3])
    replicate = np.load(required[4])
    treatment = replicate["treatment"].astype(np.float32)
    y_factual = replicate["y_factual"].astype(np.float32)
    mu0 = fixed["mu0"].astype(np.float32)
    mu1 = fixed["mu1"].astype(np.float32)
    tau = fixed["tau"].astype(np.float32)
    train_idx = replicate["train_idx"].astype(np.int64)
    val_idx = replicate["val_idx"].astype(np.int64)
    test_idx = replicate["test_idx"].astype(np.int64)
    outcome_mean = float(y_factual[train_idx].mean())
    outcome_std = float(y_factual[train_idx].std(ddof=1))
    if outcome_std < 1e-08:
        raise ValueError("Training factual outcomes have near-zero variance.")
    normalized = ((y_factual - outcome_mean) / outcome_std).astype(np.float32)
    meta = {
        "dataset": dataset,
        "condition": condition,
        "version": version,
        "exp_id": int(exp_id),
        "replicate_seed": int(replicate["seed"][0]),
        "n_nodes": int(adjacency.shape[0]),
        "n_features": int(features.shape[1]),
        "n_undirected_edges": int(adjacency.nnz // 2),
        "treated_ratio": float(treatment.mean()),
        "true_ate": float(tau.mean()),
        "true_ite_std": float(tau.std(ddof=1)),
        "outcome_mean_train": outcome_mean,
        "outcome_std_train": outcome_std,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "generator_profiles_visible_to_model": False,
        "node_labels_used": False,
    }
    return RealNetworkData(
        x=torch.from_numpy(features),
        t=torch.from_numpy(treatment),
        y_factual=torch.from_numpy(y_factual),
        y_factual_normalized=torch.from_numpy(normalized),
        mu0=torch.from_numpy(mu0),
        mu1=torch.from_numpy(mu1),
        tau=torch.from_numpy(tau),
        labels=torch.zeros(len(treatment), dtype=torch.int64),
        train_mask=_mask_from_indices(len(treatment), train_idx),
        val_mask=_mask_from_indices(len(treatment), val_idx),
        test_mask=_mask_from_indices(len(treatment), test_idx),
        adjacency=adjacency,
        outcome_mean=outcome_mean,
        outcome_std=outcome_std,
        meta=meta,
        structure_coordinates=structure,
    )
