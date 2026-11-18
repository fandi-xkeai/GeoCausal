from __future__ import annotations
from typing import Tuple
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist
import torch


def _standardize_columns(values: np.ndarray, eps: float = 1e-08) -> np.ndarray:

    values = np.asarray(values, dtype=np.float64)
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    standardized = (values - mean) / np.maximum(std, eps)
    standardized[:, std.reshape(-1) < eps] = 0.0
    return standardized.astype(np.float32)


def local_role_coordinates(adjacency: sp.csr_matrix) -> np.ndarray:





    matrix = adjacency.tocsr().astype(np.float64)
    degree = np.diff(matrix.indptr).astype(np.float64)
    inverse = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    log_degree = np.log1p(degree)
    neighbor_mean = inverse * np.asarray(matrix @ log_degree).reshape(-1)
    neighbor_second = inverse * np.asarray(matrix @ log_degree**2).reshape(-1)
    neighbor_std = np.sqrt(np.maximum(neighbor_second - neighbor_mean**2, 0.0))
    two_step_walks = np.asarray(matrix @ np.maximum(degree - 1.0, 0.0)).reshape(-1)
    signature = np.column_stack(
        [log_degree, neighbor_mean, neighbor_std, np.log1p(two_step_walks)]
    )
    return _standardize_columns(signature)


def gcn_normalized_adjacency(adjacency: sp.csr_matrix) -> sp.csr_matrix:

    matrix = adjacency.tocsr().astype(np.float32) + sp.eye(
        adjacency.shape[0], dtype=np.float32, format="csr"
    )
    degree = np.asarray(matrix.sum(axis=1)).reshape(-1)
    inv_sqrt = np.zeros_like(degree)
    nonzero = degree > 0
    inv_sqrt[nonzero] = 1.0 / np.sqrt(degree[nonzero])
    return (sp.diags(inv_sqrt) @ matrix @ sp.diags(inv_sqrt)).tocsr()


def scipy_to_torch_sparse(matrix: sp.spmatrix, device: torch.device) -> torch.Tensor:

    coo = matrix.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    values = torch.from_numpy(coo.data)
    with torch.sparse.check_sparse_tensor_invariants():
        tensor = torch.sparse_coo_tensor(
            indices, values, size=coo.shape, dtype=torch.float32
        )
    return tensor.coalesce().to(device)


def _role_strata(coordinates: np.ndarray, n_bins: int = 4) -> np.ndarray:

    values = np.asarray(coordinates, dtype=np.float64)
    binned_columns = []
    for column in range(values.shape[1]):
        edges = np.unique(
            np.quantile(values[:, column], np.linspace(0.0, 1.0, n_bins + 1))
        )
        bins = np.zeros(values.shape[0], dtype=np.int64)
        if len(edges) > 2:
            bins = np.searchsorted(edges[1:-1], values[:, column], side="right")
        binned_columns.append(bins)
    signatures = np.column_stack(binned_columns)
    (_, codes) = np.unique(signatures, axis=0, return_inverse=True)
    return codes.astype(np.int64)


def _proportional_stratified_sample(
    indices: np.ndarray, strata: np.ndarray, size: int, rng: np.random.Generator
) -> np.ndarray:

    if size >= len(indices):
        return indices
    (labels, counts) = np.unique(strata[indices], return_counts=True)
    ideal = size * counts.astype(np.float64) / counts.sum()
    allocation = np.floor(ideal).astype(np.int64)
    remaining = int(size - allocation.sum())
    if remaining:
        priority = np.lexsort((labels, -(ideal - allocation)))
        allocation[priority[:remaining]] += 1
    selected: list[int] = []
    for label, take in zip(labels, allocation):
        if take == 0:
            continue
        bucket = indices[strata[indices] == label]
        selected.extend(rng.choice(bucket, size=int(take), replace=False).tolist())
    return np.asarray(selected, dtype=np.int64)


def normalize_geometry(matrix: torch.Tensor, eps: float = 1e-08) -> torch.Tensor:

    return matrix / matrix.max().clamp_min(eps)


def normalize_geometry_pair(
    first: torch.Tensor,
    second: torch.Tensor,
    mode: str = "independent_max",
    quantile: float = 0.95,
    eps: float = 1e-08,
) -> Tuple[torch.Tensor, torch.Tensor]:

    if mode == "independent_max":
        return (normalize_geometry(first, eps), normalize_geometry(second, eps))
    if mode != "shared_quantile":
        raise ValueError(f"Unknown geometry normalization: {mode}")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("geometry quantile must be in (0, 1].")
    first_values = first[first > 0]
    second_values = second[second > 0]
    pooled = torch.cat([first_values, second_values])
    scale = (
        torch.quantile(pooled, quantile).clamp_min(eps)
        if pooled.numel()
        else first.new_tensor(1.0)
    )
    return ((first / scale).clamp(max=1.0), (second / scale).clamp(max=1.0))


def select_ufgw_support(treatment, train_mask, per_group, seed, role_coordinates):

    rng = np.random.default_rng(seed)
    treated = np.flatnonzero((treatment == 1) & train_mask)
    control = np.flatnonzero((treatment == 0) & train_mask)
    if min(len(treated), len(control)) < 2:
        raise ValueError(
            "At least two training nodes per treatment group are required."
        )
    strata = _role_strata(np.asarray(role_coordinates, dtype=np.float32))
    treated = _proportional_stratified_sample(treated, strata, per_group, rng)
    control = _proportional_stratified_sample(control, strata, per_group, rng)
    return np.sort(treated), np.sort(control)


def support_geometry_matrices(coordinates, treated, control):
    c1 = cdist(coordinates[treated], coordinates[treated], metric="euclidean").astype(
        np.float32
    )
    c0 = cdist(coordinates[control], coordinates[control], metric="euclidean").astype(
        np.float32
    )
    np.fill_diagonal(c1, 0.0)
    np.fill_diagonal(c0, 0.0)
    return c1, c0
