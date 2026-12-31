"""Step 2: Simulate point-cloud damage (missing regions).

Interface (per 实施方案 4.2):
    corrupt_pointcloud(pointcloud, missing_rate)
        -> corrupted_pc, missing_mask

Damage model:
  * missing_rate fraction of points are removed.
  * Removal is spatially correlated: we pick a random "damage centre"
    and remove points within a radius chosen so the removed count
    approximates missing_rate * N. This mimics real occlusion / scan
    shadow better than uniform random deletion.
  * For very small rates we still use the spatial model but cap the
    radius so at least one point is removed.

Returns the corrupted cloud (with NaN rows marking missing positions)
plus a boolean mask of shape (N,) where True = missing.
Keeping NaN placeholders preserves indexing alignment with the original
cloud, which simplifies the completion step and the evaluation.
"""

import numpy as np


def corrupt_pointcloud(pointcloud, missing_rate, seed=0, spatial=True):
    """Corrupt a point cloud by removing a fraction of points.

    Parameters
    ----------
    pointcloud : np.ndarray, shape (N, 3)
        Original point cloud.
    missing_rate : float in [0, 1)
        Fraction of points to remove.
    seed : int
        RNG seed.
    spatial : bool
        If True use spatially-correlated removal (occlusion-like);
        if False use uniform random removal.

    Returns
    -------
    corrupted : np.ndarray, shape (N, 3)
        Copy of pointcloud with missing rows set to NaN.
    mask : np.ndarray, shape (N,), dtype bool
        True where the point is missing.
    """
    pc = np.asarray(pointcloud, dtype=np.float32)
    N = pc.shape[0]
    n_missing = int(round(N * float(missing_rate)))
    n_missing = max(0, min(n_missing, N))

    rng = np.random.default_rng(seed)
    mask = np.zeros(N, dtype=bool)

    if n_missing == 0:
        return pc.copy(), mask

    if spatial:
        # pick damage centre on the cloud's bounding sphere
        center = pc.mean(axis=0)
        # radius of cloud for normalization
        radii = np.linalg.norm(pc - center, axis=1)
        r_max = float(radii.max())
        # choose centre direction randomly on sphere of radius ~0.5*r_max
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction) + 1e-12
        center = center + direction * (0.5 * r_max)

        d = np.linalg.norm(pc - center, axis=1)
        # binary-search radius that captures ~n_missing nearest points
        order = np.argsort(d)
        # take the n_missing nearest points to the damage centre
        mask[order[:n_missing]] = True
    else:
        idx = rng.choice(N, size=n_missing, replace=False)
        mask[idx] = True

    corrupted = pc.copy()
    corrupted[mask] = np.nan
    return corrupted, mask


def corrupt_batch(pointclouds, missing_rate, base_seed=0):
    """Apply corrupt_pointcloud to a list of clouds with varied seeds."""
    out = []
    for i, pc in enumerate(pointclouds):
        c, m = corrupt_pointcloud(pc, missing_rate, seed=base_seed + i)
        out.append((c, m))
    return out
