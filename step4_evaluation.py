"""Step 4: Geometric evaluation of reconstruction quality.

Interface (per 实施方案 4.2):
    evaluate_reconstruction(original, reconstructed)
        -> {'cd': float, 'iou': float, 'accuracy': float}

Metrics implemented:
  * Chamfer Distance (squared, bidirectional mean) -- lower is better
  * IoU on occupancy grids -- higher is better
      Voxelise both clouds into a 32^3 grid over the shared bbox and
      compute intersection / union of occupied voxels.
  * Accuracy -- placeholder; the real classification accuracy comes
      from the PointNet-style classifier in run_experiment.py. Here we
      report a *geometric* proxy: fraction of reconstructed points whose
      nearest original neighbour is within a tolerance (1-NN recall).
"""

import numpy as np
from scipy.spatial import cKDTree


def chamfer_distance(pc_a, pc_b, batch=4096):
    """Mean bidirectional squared Chamfer Distance between two clouds.

    CD = mean_{a in A} min_{b in B} ||a-b||^2  +  mean_{b in B} min_{a in A} ||b-a||^2
    """
    A = np.asarray(pc_a, dtype=np.float32)
    B = np.asarray(pc_b, dtype=np.float32)
    tree_b = cKDTree(B)
    tree_a = cKDTree(A)

    # A -> B
    d_ab = 0.0
    for i in range(0, len(A), batch):
        chunk = A[i:i + batch]
        dist, _ = tree_b.query(chunk, k=1)
        d_ab += float(np.sum(dist ** 2))
    d_ab /= len(A)

    # B -> A
    d_ba = 0.0
    for i in range(0, len(B), batch):
        chunk = B[i:i + batch]
        dist, _ = tree_a.query(chunk, k=1)
        d_ba += float(np.sum(dist ** 2))
    d_ba /= len(B)

    return float(d_ab + d_ba)


def voxel_iou(pc_a, pc_b, grid_res=32):
    """IoU of occupied voxels after voxelising both clouds.

    Both clouds are voxelised on a shared bounding box so that scale
    differences don't dominate the metric.
    """
    A = np.asarray(pc_a, dtype=np.float32)
    B = np.asarray(pc_b, dtype=np.float32)
    all_pts = np.concatenate([A, B], axis=0)
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-8)

    def vox(pc):
        idx = np.floor((pc - lo) / span * grid_res).astype(np.int64)
        idx = np.clip(idx, 0, grid_res - 1)
        return set(map(tuple, idx))

    va, vb = vox(A), vox(B)
    inter = len(va & vb)
    union = len(va | vb)
    return float(inter / union) if union > 0 else 0.0


def geometric_accuracy(original, reconstructed, tol=0.05):
    """Fraction of reconstructed points within `tol` of the original cloud.

    This is a *geometric* quality proxy used in the per-sample metrics
    table. The classification accuracy reported in the final metrics.csv
    is computed by the PointNet-style classifier on reconstructed clouds.
    """
    O = np.asarray(original, dtype=np.float32)
    R = np.asarray(reconstructed, dtype=np.float32)
    tree_o = cKDTree(O)
    dist, _ = tree_o.query(R, k=1)
    return float(np.mean(dist <= tol))


def evaluate_reconstruction(original, reconstructed,
                            grid_res=32, tol=0.05):
    """Top-level evaluator matching the spec signature.

    Returns dict with keys: cd, iou, accuracy (geometric proxy).
    """
    original = np.asarray(original, dtype=np.float32)
    reconstructed = np.asarray(reconstructed, dtype=np.float32)
    return {
        "cd": chamfer_distance(original, reconstructed),
        "iou": voxel_iou(original, reconstructed, grid_res=grid_res),
        "accuracy": geometric_accuracy(original, reconstructed, tol=tol),
    }


def evaluate_corrupted_vs_completed(original, completed):
    """Convenience wrapper used by run_experiment."""
    return evaluate_reconstruction(original, completed)
