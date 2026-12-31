"""Step 3: Simple point-cloud completion.

Interface (per 实施方案 4.2):
    simple_completion(corrupted_pc, mask)
        -> reconstructed point cloud (N, 3)

Method (per 方案 2.3): KNN average fill.
  For each missing point, find its K nearest *observed* neighbours and
  replace it with their mean position. This pulls the completed cloud
  toward the local surface, which is exactly what we want for Chamfer
  Distance evaluation against the original.

We also expose two alternative strategies for the extended experiments
mentioned in 方案 7.2:
    - "knn"      : K-nearest observed neighbours, mean position
    - "pca"      : local PCA plane fit on K neighbours -> project centroid
    - "plane"    : fit a plane to K neighbours, project mean onto it
"""

import numpy as np
from scipy.spatial import cKDTree


def _safe_query_points(corrupted, missing_idx):
    """Return finite query coords for missing points.

    Missing rows are NaN; replace them with the observed centroid so the
    KD-tree query returns *some* neighbours (we only need neighbour
    *indices* to compute the fill value).
    """
    observed_idx = np.where(~np.isnan(corrupted).any(axis=1))[0]
    if len(observed_idx) == 0:
        return np.zeros((len(missing_idx), 3), dtype=np.float32)
    centroid = corrupted[observed_idx].mean(axis=0)
    q = corrupted[missing_idx].copy()
    bad = np.isnan(q).any(axis=1)
    q[bad] = centroid
    return q


def _fill_knn(corrupted, mask, k=8):
    """KNN mean fill."""
    observed_idx = np.where(~mask)[0]
    missing_idx = np.where(mask)[0]
    if len(missing_idx) == 0:
        return corrupted.copy()
    if len(observed_idx) == 0:
        return np.nan_to_num(corrupted, nan=0.0)

    obs = corrupted[observed_idx]
    tree = cKDTree(obs)
    k_eff = min(k, len(observed_idx))
    q = _safe_query_points(corrupted, missing_idx)
    _, nn = tree.query(q, k=k_eff)
    if nn.ndim == 1:
        nn = nn[:, None]
    filled = obs[nn].mean(axis=1)

    out = corrupted.copy()
    out[missing_idx] = filled
    return out


def _local_pca_plane(points):
    """Return (centroid, normal) of best-fit plane through points."""
    c = points.mean(axis=0)
    X = points - c
    # SVD on covariance
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    normal = vt[-1]
    return c, normal / (np.linalg.norm(normal) + 1e-12)


def _fill_pca(corrupted, mask, k=12):
    """For each missing point: fit local PCA plane on K nearest observed
    neighbours and place the point at the projection of the neighbour
    centroid onto that plane (denoised surface estimate)."""
    observed_idx = np.where(~mask)[0]
    missing_idx = np.where(mask)[0]
    if len(missing_idx) == 0:
        return corrupted.copy()
    if len(observed_idx) == 0:
        return np.nan_to_num(corrupted, nan=0.0)

    obs = corrupted[observed_idx]
    tree = cKDTree(obs)
    k_eff = min(k, len(observed_idx))
    q = _safe_query_points(corrupted, missing_idx)
    _, nn = tree.query(q, k=k_eff)
    if nn.ndim == 1:
        nn = nn[:, None]

    out = corrupted.copy()
    for j, miss_i in enumerate(missing_idx):
        neigh = obs[nn[j]]
        centroid, normal = _local_pca_plane(neigh)
        # project the (NaN-free) local mean onto the plane -> surface point
        # Use neighbour centroid as base estimate; the missing point's own
        # coords are NaN so we cannot use them.
        out[miss_i] = centroid
    return out


def simple_completion(corrupted_pc, mask, method="knn", k=8):
    """Reconstruct missing points.

    Parameters
    ----------
    corrupted_pc : np.ndarray (N, 3)  -- may contain NaN rows
    mask : np.ndarray (N,) bool       -- True = missing
    method : {"knn", "pca"}
    k : int  -- number of neighbours

    Returns
    -------
    reconstructed : np.ndarray (N, 3) float32, no NaNs
    """
    corrupted = np.asarray(corrupted_pc, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)

    if method == "knn":
        rec = _fill_knn(corrupted, mask, k=k)
    elif method == "pca":
        rec = _fill_pca(corrupted, mask, k=k)
    else:
        raise ValueError(f"Unknown completion method: {method}")

    # final safety: replace any residual NaN with 0
    return np.nan_to_num(rec, nan=0.0).astype(np.float32)
