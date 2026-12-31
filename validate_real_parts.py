"""validate_real_parts.py —— G4 真实样本附加验证。

读取 prepare_real_parts.py 生成的 data/real_parts/real_clouds.npz（4 个真实件 x 5 份采样），
与 G4 原 72 个合成样本在同一套流程（同缺失率、同破损种子规则、同 KNN 补全 k=8、同 CD/IoU 评估）下对比：
  - 真实样本 vs 合成样本的 CD / IoU / geometric_acc 随缺失率变化
  - 按真实件拆分的汇总
  - 用已训练的 6 类合成分类器（results/pointnet_model.npz）对真实样本做域外(OOD)推理

输出（默认 results_real/）：
  metrics_real.csv               真实样本逐样本指标（20 样本 x 6 缺失率）
  summary_real_by_part.csv       按真实件聚合的指标
  summary_real_vs_synth.csv      真实 vs 合成逐缺失率对比
  classifier_ood.csv             分类器对真实样本的预测与置信度（另含合成集对照行）
  screenshots/real_vs_synth_curves.png
  screenshots/triplet_real_<part>_mr0.30.png / mr0.50.png
  screenshots/grid_rate_0.30.png

用法：
  python validate_real_parts.py
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from step2_corruption import corrupt_pointcloud  # noqa: E402
from step3_completion import simple_completion  # noqa: E402
from step4_evaluation import evaluate_reconstruction  # noqa: E402
from step5_visualization import plot_triplet, plot_rate_grid  # noqa: E402
from pointnet_numpy import PointNetLike, subsample_cloud  # noqa: E402
from run_experiment import load_dataset, load_labels  # noqa: E402


def load_real_clouds(real_dir):
    """读取真实样本清单与点云，返回 [(part_id, seed_k, class_hint, cloud), ...]。"""
    manifest_path = real_dir / "manifest.csv"
    npz_path = real_dir / "real_clouds.npz"
    if not manifest_path.exists() or not npz_path.exists():
        raise FileNotFoundError(
            "未找到 data/real_parts/，请先运行 prepare_real_parts.py")
    with open(manifest_path, newline="", encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    data = np.load(npz_path)
    items = []
    for row in manifest:
        part = row["part_id"]
        n = int(row["n_clouds"])
        for k in range(n):
            key = f"{part}__seed{k}"
            if key not in data:
                raise KeyError(f"real_clouds.npz 缺少 {key}")
            items.append({
                "part_id": part,
                "seed_k": k,
                "class_hint": row["class_hint"],
                "source_type": row["source_type"],
                "cloud": np.asarray(data[key], dtype=np.float32),
            })
    return manifest, items


def evaluate_clouds(clouds, meta, missing_rates, seed, method, knn_k,
                    dataset_name, base_seed=None):
    """通用评估循环：clouds[i] 对应 meta[i] 的附加信息（class_name 等）。"""
    if base_seed is None:
        base_seed = seed * 100
    rows = []
    for mr in missing_rates:
        for i, pc in enumerate(clouds):
            corrupted, mask = corrupt_pointcloud(pc, mr, seed=base_seed + i)
            completed = simple_completion(
                corrupted, mask, method=method, k=knn_k)
            met = evaluate_reconstruction(pc, completed)
            row = {
                "dataset": dataset_name,
                "sample": meta[i]["sample"],
                "class_name": meta[i].get("class_name", ""),
                "missing_rate": f"{mr:.4f}",
                "n_points": int(len(pc)),
                "n_missing": int(mask.sum()),
                "cd": f"{met['cd']:.6f}",
                "iou": f"{met['iou']:.6f}",
                "geometric_acc": f"{met['accuracy']:.6f}",
            }
            if "part_id" in meta[i]:
                row["part_id"] = meta[i]["part_id"]
                row["seed_k"] = meta[i]["seed_k"]
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real_dir", type=Path, default=HERE / "data" / "real_parts")
    ap.add_argument("--out_dir", type=Path, default=HERE / "results_real")
    ap.add_argument("--missing_rates", type=float, nargs="+",
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--num_points", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--completion_method", type=str, default="knn",
                    choices=["knn", "pca"])
    ap.add_argument("--knn_k", type=int, default=8)
    ap.add_argument("--skip_classifier", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    out_dir = args.out_dir
    shot_dir = out_dir / "screenshots"
    shot_dir.mkdir(parents=True, exist_ok=True)
    rates = sorted(set(args.missing_rates))

    # ---------------- load data ----------------
    print("[val] 读取真实样本点云 ...")
    manifest, real_items = load_real_clouds(args.real_dir)
    part_ids = [r["part_id"] for r in manifest]
    clouds_real = [it["cloud"] for it in real_items]
    meta_real = [{
        "sample": f"{it['part_id']}__s{it['seed_k']}",
        "part_id": it["part_id"],
        "seed_k": it["seed_k"],
        "class_name": it["class_hint"],
    } for it in real_items]
    print(f"[val] 真实样本: {len(part_ids)} 个件 x "
          f"{len(real_items) // len(part_ids)} 份采样 = {len(real_items)} 个点云")

    print("[val] 加载合成样本（72 个）并重新采样 1024 点 ...")
    synth_clouds, synth_labels, synth_names, id2name = load_dataset(
        HERE / "data" / "parts", HERE / "data" / "labels.csv",
        num_points=args.num_points)
    meta_synth = [{
        "sample": n,
        "class_name": id2name[int(y)],
    } for n, y in zip(synth_names, synth_labels)]
    print(f"[val] 合成样本: {len(synth_clouds)} 个，类别 {list(id2name.values())}")

    # ---------------- evaluate ----------------
    print("[val] 评估合成样本（同 run_experiment 口径） ...")
    rows_synth = evaluate_clouds(
        synth_clouds, meta_synth, rates, args.seed,
        args.completion_method, args.knn_k, "synth")

    # 真实样本用相同种子规则（42*100 + i），i = 0..19（part 优先、seed_k 次之）
    print("[val] 评估真实样本 ...")
    rows_real = evaluate_clouds(
        clouds_real, meta_real, rates, args.seed,
        args.completion_method, args.knn_k, "real")

    # ---------------- write metrics_real.csv ----------------
    real_fields = ["sample", "part_id", "seed_k", "class_name", "missing_rate",
                   "n_points", "n_missing", "cd", "iou", "geometric_acc"]
    metrics_path = out_dir / "metrics_real.csv"
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=real_fields)
        w.writeheader()
        for r in rows_real:
            w.writerow({k: r[k] for k in real_fields})
    print(f"[val] 写出 {metrics_path.relative_to(HERE)} ({len(rows_real)} 行)")

    # ---------------- summary_real_by_part.csv ----------------
    part_path = out_dir / "summary_real_by_part.csv"
    with open(part_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["part_id", "missing_rate", "mean_cd", "mean_iou",
                    "mean_geometric_acc", "n_samples"])
        for part in part_ids:
            for mr in rates:
                sel = [r for r in rows_real
                       if r["part_id"] == part
                       and abs(float(r["missing_rate"]) - mr) < 1e-6]
                cds = np.array([float(r["cd"]) for r in sel])
                ious = np.array([float(r["iou"]) for r in sel])
                gas = np.array([float(r["geometric_acc"]) for r in sel])
                w.writerow([part, f"{mr:.4f}", f"{cds.mean():.6f}",
                            f"{ious.mean():.6f}", f"{gas.mean():.6f}",
                            len(sel)])
    print(f"[val] 写出 {part_path.relative_to(HERE)}")

    # ---------------- summary_real_vs_synth.csv ----------------
    vs_path = out_dir / "summary_real_vs_synth.csv"
    vs_rows = []
    for mr in rates:
        s_sel = [r for r in rows_synth
                 if abs(float(r["missing_rate"]) - mr) < 1e-6]
        r_sel = [r for r in rows_real
                 if abs(float(r["missing_rate"]) - mr) < 1e-6]
        s_cd = np.array([float(r["cd"]) for r in s_sel])
        s_iou = np.array([float(r["iou"]) for r in s_sel])
        s_ga = np.array([float(r["geometric_acc"]) for r in s_sel])
        r_cd = np.array([float(r["cd"]) for r in r_sel])
        r_iou = np.array([float(r["iou"]) for r in r_sel])
        r_ga = np.array([float(r["geometric_acc"]) for r in r_sel])
        vs_rows.append({
            "missing_rate": f"{mr:.4f}",
            "synth_cd_mean": s_cd.mean(), "synth_cd_std": s_cd.std(ddof=1),
            "synth_iou_mean": s_iou.mean(), "synth_iou_std": s_iou.std(ddof=1),
            "synth_geomacc_mean": s_ga.mean(), "synth_geomacc_std": s_ga.std(ddof=1),
            "real_cd_mean": r_cd.mean(), "real_cd_std": r_cd.std(ddof=1),
            "real_iou_mean": r_iou.mean(), "real_iou_std": r_iou.std(ddof=1),
            "real_geomacc_mean": r_ga.mean(), "real_geomacc_std": r_ga.std(ddof=1),
            "cd_ratio_real_over_synth": r_cd.mean() / max(s_cd.mean(), 1e-12),
            "iou_delta_real_minus_synth": r_iou.mean() - s_iou.mean(),
            "geomacc_delta_real_minus_synth": r_ga.mean() - s_ga.mean(),
            "n_synth": len(s_sel), "n_real": len(r_sel),
        })
    with open(vs_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(vs_rows[0].keys()))
        w.writeheader()
        for row in vs_rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                        for k, v in row.items()})
    print(f"[val] 写出 {vs_path.relative_to(HERE)}")

    # ---------------- console table ----------------
    print("\n[val] ===== 真实 vs 合成（均值）=====")
    print(f"{'mr':>5s} | {'synth CD':>10s} {'real CD':>10s} {'ratio':>7s} | "
          f"{'synth IoU':>9s} {'real IoU':>9s} {'Δ':>7s} | "
          f"{'synth gAcc':>10s} {'real gAcc':>10s} {'Δ':>7s}")
    for r in vs_rows:
        print(f"{float(r['missing_rate']):5.1%} | "
              f"{r['synth_cd_mean']:10.5f} {r['real_cd_mean']:10.5f} "
              f"{r['cd_ratio_real_over_synth']:7.2f} | "
              f"{r['synth_iou_mean']:9.4f} {r['real_iou_mean']:9.4f} "
              f"{r['iou_delta_real_minus_synth']:+7.4f} | "
              f"{r['synth_geomacc_mean']:10.4f} {r['real_geomacc_mean']:10.4f} "
              f"{r['geomacc_delta_real_minus_synth']:+7.4f}")

    print("\n[val] ===== 真实件按缺失率（CD / IoU / gAcc）=====")
    header = "part".ljust(12) + "".join(f"{mr:>8.0%}" for mr in rates)
    print(header)
    for part in part_ids:
        cds, ious, gas = [], [], []
        for mr in rates:
            sel = [r for r in rows_real if r["part_id"] == part
                   and abs(float(r["missing_rate"]) - mr) < 1e-6]
            cds.append(np.mean([float(r["cd"]) for r in sel]))
            ious.append(np.mean([float(r["iou"]) for r in sel]))
            gas.append(np.mean([float(r["geometric_acc"]) for r in sel]))
        print(part.ljust(12) + "CD " + "".join(f"{v:8.4f}" for v in cds))
        print("".ljust(12) + "IoU" + "".join(f"{v:8.3f}" for v in ious))
        print("".ljust(12) + "gA " + "".join(f"{v:8.3f}" for v in gas))

    # ---------------- plots ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [float(r["missing_rate"]) for r in vs_rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = [
        ("synth_cd_mean", "synth_cd_std", "real_cd_mean", "real_cd_std",
         "Chamfer Distance (lower better)", "CD vs missing rate"),
        ("synth_iou_mean", "synth_iou_std", "real_iou_mean", "real_iou_std",
         "IoU (higher better)", "IoU vs missing rate"),
        ("synth_geomacc_mean", "synth_geomacc_std", "real_geomacc_mean",
         "real_geomacc_std", "Geometric accuracy (higher better)",
         "Geometric accuracy vs missing rate"),
    ]
    for ax, (sm, ss, rm, rs, ylab, title) in zip(axes, panels):
        s_m = np.array([r[sm] for r in vs_rows])
        s_s = np.array([r[ss] for r in vs_rows])
        r_m = np.array([r[rm] for r in vs_rows])
        r_s = np.array([r[rs] for r in vs_rows])
        ax.plot(xs, s_m, "o-", color="steelblue", label=f"synthetic (n={vs_rows[0]['n_synth']})")
        ax.fill_between(xs, s_m - s_s, s_m + s_s, color="steelblue", alpha=0.15)
        ax.plot(xs, r_m, "s-", color="darkorange", label=f"real (n={vs_rows[0]['n_real']})")
        ax.fill_between(xs, r_m - r_s, r_m + r_s, color="darkorange", alpha=0.15)
        ax.set_xlabel("Missing rate")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    curves_path = shot_dir / "real_vs_synth_curves.png"
    fig.savefig(curves_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[val] 写出 {curves_path.relative_to(HERE)}")

    # 三联图：每个真实件的第 0 份采样，在 30% / 50% 缺失率
    idx_by_part_seed0 = {}
    for i, it in enumerate(real_items):
        if it["seed_k"] == 0:
            idx_by_part_seed0[it["part_id"]] = i
    for mr in [0.3, 0.5]:
        for part in part_ids:
            i = idx_by_part_seed0[part]
            pc = clouds_real[i]
            corrupted, mask = corrupt_pointcloud(pc, mr, seed=args.seed * 100 + i)
            completed = simple_completion(
                corrupted, mask, method=args.completion_method, k=args.knn_k)
            fname = shot_dir / f"triplet_real_{part}_mr{mr:.2f}.png"
            plot_triplet(pc, corrupted, completed, fname,
                         title=f"real: {part} (seed0)  missing={mr:.0%}")
    # 网格图：4 个真实件在 30% 缺失率
    grid_samples = []
    for part in part_ids:
        i = idx_by_part_seed0[part]
        pc = clouds_real[i]
        corrupted, mask = corrupt_pointcloud(pc, 0.3, seed=args.seed * 100 + i)
        completed = simple_completion(
            corrupted, mask, method=args.completion_method, k=args.knn_k)
        grid_samples.append({
            "name": {"bolt": "bolt", "simple_part": "simple",
                     "car_body": "body", "car_glb": "car"}.get(part, part),
            "original": pc,
            "corrupted": corrupted, "reconstructed": completed,
        })
    plot_rate_grid(grid_samples, 0.3, shot_dir, max_cols=2)
    print(f"[val] 写出三联图与网格图 -> {shot_dir.relative_to(HERE)}")

    # ---------------- classifier OOD ----------------
    if not args.skip_classifier:
        model_path = HERE / "results" / "pointnet_model.npz"
        if model_path.exists():
            print("[val] 用已训练的 6 类合成分类器做域外(OOD)推理 ...")
            clf = PointNetLike.load(str(model_path))
            name2id, id2name = load_labels(HERE / "data" / "labels.csv")

            def predict_conf(pc):
                sub = subsample_cloud(pc, 512, seed=args.seed).reshape(1, -1, 3)
                logits = clf.forward(sub.astype(np.float32))
                probs = PointNetLike._softmax(logits)[0]
                pred = int(np.argmax(probs))
                return pred, float(probs[pred])

            ood_rows = []
            # 合成集对照
            synth_correct, synth_conf = [], []
            for pc, y, name in zip(synth_clouds, synth_labels, synth_names):
                pred, conf = predict_conf(pc)
                synth_correct.append(int(pred == int(y)))
                synth_conf.append(conf)
                ood_rows.append({
                    "dataset": "synth", "sample": name,
                    "label_or_hint": id2name[int(y)],
                    "pred_class": id2name[pred], "pred_id": pred,
                    "confidence": f"{conf:.4f}",
                    "correct": int(pred == int(y)),
                })
            # 真实样本：每件 seed0
            real_conf = []
            pred_counts = {}
            for part in part_ids:
                i = idx_by_part_seed0[part]
                pred, conf = predict_conf(clouds_real[i])
                real_conf.append(conf)
                pred_counts[id2name[pred]] = pred_counts.get(id2name[pred], 0) + 1
                ood_rows.append({
                    "dataset": "real", "sample": f"{part}__s0",
                    "label_or_hint": real_items[i]["class_hint"],
                    "pred_class": id2name[pred], "pred_id": pred,
                    "confidence": f"{conf:.4f}", "correct": "",
                })
            ood_path = out_dir / "classifier_ood.csv"
            with open(ood_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(ood_rows[0].keys()))
                w.writeheader()
                w.writerows(ood_rows)
            print(f"[val] 写出 {ood_path.relative_to(HERE)}")
            print(f"[val] 合成集：分类准确率={np.mean(synth_correct):.3f}  "
                  f"平均置信度={np.mean(synth_conf):.3f}")
            print(f"[val] 真实集(n={len(real_conf)})：平均置信度={np.mean(real_conf):.3f}  "
                  f"预测类别分布={pred_counts}")
        else:
            print(f"[val] 未找到 {model_path.relative_to(HERE)}，跳过分类器 OOD 检查")

    print(f"[val] 全部完成，用时 {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
