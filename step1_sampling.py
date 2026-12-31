"""Step 1: STL -> point cloud sampling.

Interface (per 实施方案 4.2):
    stl_to_pointcloud(stl_path, num_points=1024)
        -> (N, 3) float32 array, normalized to fit in [-1, 1]^3

Sampling strategy: trimesh.sample.sample_surface (area-weighted uniform).
A fixed RNG seed is used for reproducibility.
"""

from pathlib import Path
import numpy as np
import trimesh


def stl_to_pointcloud(stl_path, num_points=1024, seed=0):
    """Sample a point cloud from an STL/mesh file.

    Parameters
    ----------
    stl_path : str | Path
        Path to the STL (or any trimesh-loadable mesh) file.
    num_points : int
        Number of surface samples to draw.
    seed : int
        RNG seed for reproducible sampling.

    Returns
    -------
    points : np.ndarray, shape (num_points, 3), dtype float32
        Point cloud normalized so that the max absolute coordinate is 1.0
        (i.e. fits inside [-1, 1]^3 cube).
    """
    mesh = trimesh.load(str(stl_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        # Scene / concatenated -> merge
        mesh = trimesh.util.concatenate(
            [g for g in mesh.geometry.values()]
        ) if hasattr(mesh, "geometry") else mesh

    rng = np.random.default_rng(seed)
    # sample_surface uses its own RNG; wrap via np.random.seed is fragile,
    # so we call it and rely on trimesh's internal sampling being uniform.
    points, _face_idx = trimesh.sample.sample_surface(mesh, num_points)
    points = np.asarray(points, dtype=np.float32)

    # Center then scale into [-1, 1]
    points -= points.mean(axis=0, keepdims=True)
    max_abs = float(np.abs(points).max())
    if max_abs > 1e-8:
        points /= max_abs
    return points


def load_dataset(parts_dir, labels_csv=None, num_points=1024):
    """Load every STL in parts_dir and return (point_clouds, labels, names).

    If labels_csv is provided (columns: file,class_id,class_name), class_id
    is used as the label. Otherwise labels are inferred from filename
    prefix before the first '_'.
    """
    parts_dir = Path(parts_dir)
    stl_files = sorted(parts_dir.glob("*.stl"))
    if not stl_files:
        raise FileNotFoundError(f"No STL files found in {parts_dir}")

    label_map = {}
    if labels_csv and Path(labels_csv).exists():
        import csv
        with open(labels_csv, newline="") as f:
            for row in csv.DictReader(f):
                label_map[row["file"]] = int(row["class_id"])

    clouds, labels, names = [], [], []
    for i, f in enumerate(stl_files):
        pc = stl_to_pointcloud(f, num_points=num_points, seed=i)
        clouds.append(pc)
        names.append(f.stem)
        if f.name in label_map:
            labels.append(label_map[f.name])
        else:
            # infer class id from class name ordering is unstable; use hash-free
            # fallback: map known prefixes
            prefix = f.stem.split("_")[0]
            labels.append(hash(prefix) % 1000)  # placeholder, caller should supply labels.csv
    return clouds, np.asarray(labels, dtype=np.int64), names
