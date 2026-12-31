"""Synthetic industrial part generator.

Since no STL dataset is provided with the course pack, this script
procedurally builds a small set of typical industrial parts with
trimesh primitives / CSG, saves them as STL meshes, and assigns each
part a category label so the classification accuracy metric is meaningful.

Part categories (6 classes -> PointNet-style classifier, 6-way softmax):
    0: shaft      - stepped cylinder
    1: flange     - disc with bolt-hole ring
    2: gear       - gear-like disc with teeth (approximated by radial bumps)
    3: washer     - thin annular disc
    4: pin        - solid cylinder with chamfered ends
    5: bracket    - L-shaped plate made from boxes

Deterministic: numpy RNG seeded, so runs are reproducible.
"""

import argparse
from pathlib import Path

import numpy as np
import trimesh


# ---------------------------------------------------------------------------
# Part builders
# ---------------------------------------------------------------------------

def make_shaft(rng):
    """Stepped shaft: two coaxial cylinders of different diameter."""
    r1 = rng.uniform(0.18, 0.28)
    r2 = rng.uniform(0.30, 0.42)
    h1 = rng.uniform(0.9, 1.4)
    h2 = rng.uniform(0.5, 0.9)
    c1 = trimesh.creation.cylinder(radius=r1, height=h1, sections=48)
    c2 = trimesh.creation.cylinder(radius=r2, height=h2, sections=48)
    c2.apply_translation([0, 0, -h1 / 2 - h2 / 2])
    c1.apply_translation([0, 0, h2 / 2 + h1 / 2 - 0.05])
    return trimesh.util.concatenate([c1, c2])


def make_flange(rng):
    """Flange: disc + bolt-hole ring (holes faked by dark cylinder subtraction)."""
    r = rng.uniform(0.45, 0.60)
    h = rng.uniform(0.12, 0.20)
    disc = trimesh.creation.cylinder(radius=r, height=h, sections=64)
    # bolt holes: 6 small cylinders subtracted along Z
    n_holes = 6
    hr = r * rng.uniform(0.72, 0.82)
    hole_r = r * rng.uniform(0.06, 0.09)
    cutters = []
    for i in range(n_holes):
        a = 2 * np.pi * i / n_holes
        c = trimesh.creation.cylinder(
            radius=hole_r, height=h * 3, sections=16
        )
        c.apply_translation([hr * np.cos(a), hr * np.sin(a), 0])
        cutters.append(c)
    cutter = trimesh.util.concatenate(cutters)
    try:
        flange = trimesh.boolean.difference([disc, cutter])
    except Exception:
        # fall back to plain disc if boolean engine is unavailable
        flange = disc
    return flange


def make_gear(rng):
    """Gear: cylinder base + radial tooth boxes arranged in a ring."""
    r_base = rng.uniform(0.32, 0.42)
    h = rng.uniform(0.10, 0.18)
    base = trimesh.creation.cylinder(radius=r_base, height=h, sections=48)
    n_teeth = rng.integers(8, 14)
    tooth_len = rng.uniform(0.10, 0.18)
    tooth_w = 2 * np.pi * r_base / n_teeth * 0.45
    teeth = []
    for i in range(n_teeth):
        a = 2 * np.pi * i / n_teeth
        t = trimesh.creation.box(extents=[tooth_len, tooth_w, h * 0.9])
        # rotate so tooth points radially outward
        rot = trimesh.transformations.rotation_matrix(a, [0, 0, 1])
        t.apply_transform(rot)
        t.apply_translation(
            [(r_base + tooth_len / 2 - 0.02) * np.cos(a),
             (r_base + tooth_len / 2 - 0.02) * np.sin(a), 0]
        )
        teeth.append(t)
    gear = trimesh.util.concatenate([base] + teeth)
    return gear


def make_washer(rng):
    """Washer: thin annulus (outer cylinder minus inner cylinder)."""
    r_out = rng.uniform(0.35, 0.50)
    r_in = r_out * rng.uniform(0.35, 0.50)
    h = rng.uniform(0.04, 0.08)
    outer = trimesh.creation.cylinder(radius=r_out, height=h, sections=64)
    inner = trimesh.creation.cylinder(radius=r_in, height=h * 3, sections=48)
    try:
        washer = trimesh.boolean.difference([outer, inner])
    except Exception:
        washer = outer
    return washer


def make_pin(rng):
    """Pin: long thin cylinder with slightly larger head."""
    r_body = rng.uniform(0.06, 0.10)
    r_head = r_body * rng.uniform(1.6, 2.2)
    h_body = rng.uniform(1.0, 1.6)
    h_head = rng.uniform(0.15, 0.30)
    body = trimesh.creation.cylinder(radius=r_body, height=h_body, sections=32)
    head = trimesh.creation.cylinder(radius=r_head, height=h_head, sections=32)
    body.apply_translation([0, 0, h_head / 2 + h_body / 2])
    head.apply_translation([0, 0, -h_body / 2 - h_head / 2 + 0.02])
    pin = trimesh.util.concatenate([body, head])
    return pin


def make_bracket(rng):
    """Bracket: L-shaped plate from two perpendicular boxes."""
    w = rng.uniform(0.5, 0.8)
    d = rng.uniform(0.4, 0.7)
    t = rng.uniform(0.08, 0.14)
    h = rng.uniform(0.25, 0.45)
    base = trimesh.creation.box(extents=[w, d, t])
    base.apply_translation([0, 0, t / 2])
    upright = trimesh.creation.box(extents=[w, t, h])
    upright.apply_translation([0, d / 2 - t / 2, h / 2 + t])
    return trimesh.util.concatenate([base, upright])


BUILDERS = {
    "shaft": make_shaft,
    "flange": make_flange,
    "gear": make_gear,
    "washer": make_washer,
    "pin": make_pin,
    "bracket": make_bracket,
}

CLASS_NAMES = list(BUILDERS.keys())


def normalize(mesh):
    """Center at origin and scale longest axis to ~1.6."""
    mesh = mesh.copy()
    mesh.apply_translation(-mesh.centroid)
    ext = mesh.extents
    scale = 1.6 / float(np.max(ext))
    mesh.apply_scale(scale)
    return mesh


def generate_dataset(out_dir, per_class=16, seed=42):
    """Generate per_class STL samples for each category.

    Writes:
      <out_dir>/meshes/<class>_<idx>.stl   (normalized meshes)
      <out_dir>/parts/<class>_<idx>.stl   (alias dir used by pipeline)
      <out_dir>/labels.csv                (file,class_id,class_name)
    """
    out_dir = Path(out_dir)
    meshes_dir = out_dir / "meshes"
    parts_dir = out_dir / "parts"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows = ["file,class_id,class_name"]
    count = 0
    for cls_id, (cls_name, builder) in enumerate(BUILDERS.items()):
        for i in range(per_class):
            mesh = builder(rng)
            mesh = normalize(mesh)
            fname = f"{cls_name}_{i:03d}.stl"
            mesh.export(meshes_dir / fname)
            # also copy into parts/ dir (same normalized STL)
            (parts_dir / fname).write_bytes((meshes_dir / fname).read_bytes())
            rows.append(f"{fname},{cls_id},{cls_name}")
            count += 1
    (out_dir / "labels.csv").write_text("\n".join(rows) + "\n")
    print(f"[data] generated {count} STL parts "
          f"({per_class} per class x {len(BUILDERS)} classes) -> {out_dir}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--out_dir", type=Path,
                    default=here / "data")
    ap.add_argument("--per_class", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate_dataset(args.out_dir, args.per_class, args.seed)


if __name__ == "__main__":
    main()
