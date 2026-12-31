"""prepare_real_parts.py —— 从工作区其他实验的真实三维数据中准备真实样本点云。

G4 原数据集由 0_generate_dataset.py 程序化生成（6 类 x 12 件 = 72 件）。
本脚本从工作区已有真实模型（1 个真实 3D 扫描件 + 1 个真实机械零件网格 + 2 个真实车身设计模型）
按与 G4 流程完全一致的口径采样点云（1024 点，均值居中，最大绝对坐标归一化到 1），
写入 data/real_parts/，供 validate_real_parts.py 做"真实样本附加验证"使用。
源文件只读，不做任何修改。

输出：
  data/real_parts/real_clouds.npz
      每件 part 采样 N_SEEDS 份 1024 点云，key 形如 <part>__seed<k>，shape (1024, 3), float32
  data/real_parts/manifest.csv
      真实样本清单：来源文件、类型、顶点/面数、尺寸、采样参数、说明

用法：
  python prepare_real_parts.py
  python prepare_real_parts.py --n_seeds 5 --num_points 1024
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
LAB = HERE.parent

# 真实三维数据源（均来自工作区其他实验，只读）
REAL_SOURCES = [
    {
        "part_id": "bolt",
        "class_hint": "bolt（非原 6 类）",
        "source_type": "真实 3D 扫描件（Artec 扫描仪导出）",
        "rel_path": "case_lab/assets/3d/micro plastic bolt.obj",
        "note": "含真实螺纹与内腔；扫描三角面密度不均；水密。案例4 样例库原文件",
    },
    {
        "part_id": "simple_part",
        "class_hint": "part（非原 6 类）",
        "source_type": "真实机械零件网格（案例6 原始件）",
        "rel_path": "code_lab_simple/data/原始/simple.obj",
        "note": "单件机械零件；案例6 据此表面采样 20 万点模拟扫描。非水密",
    },
    {
        "part_id": "car_body",
        "class_hint": "car_body（非原 6 类）",
        "source_type": "真实设计模型（ZBrush 车身壳）",
        "rel_path": "case_lab/assets/3d/Car body.OBJ",
        "note": "开放壳体，不水密；自由曲面车身造型。案例4 样例库原文件",
    },
    {
        "part_id": "car_glb",
        "class_hint": "car（非原 6 类）",
        "source_type": "真实设计模型（整车 GLB）",
        "rel_path": "case_lab/assets/3d/car.glb",
        "note": "约 1 m 长的整车网格，不水密。案例4 样例库原文件",
    },
]


def count_obj_lines(path):
    """快速统计 OBJ 文件的顶点行 / 面行数（不依赖 trimesh 顶点去重合并）。"""
    nv = nf = 0
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                nv += 1
            elif line.startswith("f "):
                nf += 1
    return nv, nf


def load_mesh(path):
    """加载为单个 Trimesh（GLB 的 Scene 会拼接所有几何体）。"""
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.util.concatenate([g for g in mesh.geometry.values()])
    return mesh


def sample_cloud(mesh, num_points, seed):
    """与 step1_sampling.stl_to_pointcloud 同口径：面积加权均匀采样 + 均值居中 + 最大绝对坐标归一化。"""
    pts, _face_idx = trimesh.sample.sample_surface(mesh, num_points, seed=seed)
    pts = np.asarray(pts, dtype=np.float32)
    pts = pts - pts.mean(axis=0, keepdims=True)
    max_abs = float(np.abs(pts).max())
    if max_abs > 1e-8:
        pts = pts / max_abs
    return pts.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_seeds", type=int, default=5,
                    help="每个真实件独立采样的点云份数（默认 5）")
    ap.add_argument("--num_points", type=int, default=1024,
                    help="每份点云点数（默认 1024，与 G4 主实验一致）")
    ap.add_argument("--out_dir", type=Path, default=HERE / "data" / "real_parts")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "real_clouds.npz"
    manifest_path = out_dir / "manifest.csv"

    clouds = {}
    manifest_rows = []
    t_all = time.time()

    print(f"[real] 准备真实样本点云：{len(REAL_SOURCES)} 个真实件 x "
          f"{args.n_seeds} 份采样 x {args.num_points} 点")
    for pidx, src in enumerate(REAL_SOURCES):
        path = LAB / src["rel_path"]
        if not path.exists():
            raise FileNotFoundError(f"真实数据源不存在: {path}")
        t0 = time.time()
        print(f"[real] 加载 {src['part_id']}: {path.relative_to(LAB)} ...", flush=True)
        mesh = load_mesh(path)

        # 顶点/面数：OBJ 用原始行计数；GLB 用 trimesh 计数
        if path.suffix.lower() == ".obj":
            nv, nf = count_obj_lines(path)
        else:
            nv, nf = int(len(mesh.vertices)), int(len(mesh.faces))
        extents = np.round(np.asarray(mesh.extents, dtype=float), 4)
        try:
            watertight = bool(mesh.is_watertight)
        except Exception:
            watertight = None

        for k in range(args.n_seeds):
            seed = pidx * 1000 + k + 1
            pc = sample_cloud(mesh, args.num_points, seed=seed)
            clouds[f"{src['part_id']}__seed{k}"] = pc

        manifest_rows.append({
            "part_id": src["part_id"],
            "class_hint": src["class_hint"],
            "source_type": src["source_type"],
            "source_file": src["rel_path"],
            "vertices": nv,
            "faces": nf,
            "extents": "x".join(f"{v:g}" for v in extents),
            "watertight": watertight,
            "n_clouds": args.n_seeds,
            "num_points": args.num_points,
            "note": src["note"],
        })
        print(f"          done in {time.time() - t0:.1f}s  "
              f"V={nv:,} F={nf:,} ext={extents.tolist()} watertight={watertight}",
              flush=True)
        del mesh

    np.savez_compressed(npz_path, **clouds)
    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    print(f"[real] 写出 {npz_path.relative_to(HERE)}  "
          f"({len(clouds)} 份点云, {npz_path.stat().st_size / 1024:.1f} KB)")
    print(f"[real] 写出 {manifest_path.relative_to(HERE)}")
    for r in manifest_rows:
        print(f"  - {r['part_id']:<12s} {r['source_type']}  "
              f"{r['vertices']:,}v/{r['faces']:,}f  {r['extents']}  watertight={r['watertight']}")
    print(f"[real] 全部完成，用时 {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
