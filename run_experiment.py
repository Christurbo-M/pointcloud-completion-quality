"""G4 主流程：破损零件点云补全与三维重建质量评估

Usage:
    python run_experiment.py \
        --parts_dir ./data/parts \
        --labels_csv ./data/labels.csv \
        --missing_rates 0.0 0.1 0.2 0.3 0.4 0.5 \
        --num_points 1024 \
        --output ./results

Pipeline per 实施方案 2.2:
    STL -> 点云采样 -> 人为缺失 -> KNN重建 -> 几何评估 -> 分类准确率
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

# local modules
sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_sampling import stl_to_pointcloud  # noqa: E402
from step2_corruption import corrupt_pointcloud  # noqa: E402
from step3_completion import simple_completion  # noqa: E402
from step4_evaluation import evaluate_reconstruction  # noqa: E402
from step5_visualization import (  # noqa: E402
    plot_triplet, plot_rate_grid, plot_metric_curves,
)
from pointnet_numpy import subsample_cloud  # noqa: E402


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_labels(labels_csv):
    """Return dict filename -> class_id and class_id -> class_name."""
    name2id, id2name = {}, {}
    with open(labels_csv, newline="") as f:
        for row in csv.DictReader(f):
            name2id[row["file"]] = int(row["class_id"])
            id2name[int(row["class_id"])] = row["class_name"]
    return name2id, id2name


def load_dataset(parts_dir, labels_csv, num_points=1024):
    """Load all STLs, return clouds (list of (N,3)), labels, names."""
    parts_dir = Path(parts_dir)
    name2id, id2name = load_labels(labels_csv)
    stl_files = sorted(parts_dir.glob("*.stl"))
    clouds, labels, names = [], [], []
    for i, f in enumerate(stl_files):
        pc = stl_to_pointcloud(f, num_points=num_points, seed=1000 + i)
        clouds.append(pc)
        names.append(f.stem)
        labels.append(name2id[f.name])
    return clouds, np.asarray(labels), names, id2name


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment(args):
    t0 = time.time()
    out_dir = Path(args.output)
    (out_dir / "screenshots").mkdir(parents=True, exist_ok=True)

    print(f"[exp] loading dataset from {args.parts_dir} ...")
    clouds, labels, names, id2name = load_dataset(
        args.parts_dir, args.labels_csv, num_points=args.num_points)
    print(f"[exp] {len(clouds)} samples, {len(set(labels))} classes")

    # ---- train classifier on COMPLETE clouds ----
    print(f"[exp] training PointNet-like classifier ({args.backend} backend) "
          f"on complete clouds ...")
    cls_n_points = min(args.num_points, 512)
    X_train = np.stack([
        subsample_cloud(pc, cls_n_points, seed=i)
        for i, pc in enumerate(clouds)
    ]).astype(np.float32)
    num_classes = len(set(labels.tolist()))

    if args.backend == "torch":
        from pointnet_torch import train_pointnet, accuracy_pointnet, save_model
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[exp] device: {device}")
        history, clf = train_pointnet(
            X_train, labels, num_classes=num_classes,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            val_split=0.15, seed=args.seed, use_tnet=True, device=device,
            verbose=True)
        base_acc = accuracy_pointnet(clf, X_train, labels, device=device)
        save_model(clf, out_dir / "pointnet_model.pth")
    else:
        from pointnet_numpy import PointNetLike
        clf = PointNetLike(num_classes=num_classes,
                           feat_dim=args.feat_dim, hidden=args.hidden,
                           seed=args.seed)
        clf.train(X_train, labels, epochs=args.epochs,
                  batch_size=args.batch_size, lr=args.lr,
                  val_split=0.15, seed=args.seed, verbose=True)
        base_acc = clf.accuracy(X_train, labels)
        clf.save(out_dir / "pointnet_model.npz")

    # baseline accuracy on complete clouds
    if args.backend == "torch":
        base_acc = accuracy_pointnet(clf, X_train, labels, device=device)
    else:
        base_acc = clf.accuracy(X_train, labels)
    print(f"[exp] classifier train-set accuracy on complete clouds: "
          f"{base_acc:.3f}")

    # ---- per missing-rate evaluation ----
    missing_rates = sorted(set(args.missing_rates))
    metrics_path = out_dir / "metrics.csv"
    metrics_fields = [
        "sample", "class_id", "class_name", "missing_rate",
        "n_points", "n_missing",
        "cd", "iou", "geometric_acc",
        "clf_pred", "clf_correct",
    ]

    all_rows = []
    # keep a few samples per rate for grid visualization
    grid_samples = {mr: [] for mr in missing_rates}

    for mr in missing_rates:
        print(f"[exp] === missing_rate = {mr:.0%} ===")
        rate_rows = []
        for i, (pc, y, name) in enumerate(zip(clouds, labels, names)):
            corrupted, mask = corrupt_pointcloud(
                pc, mr, seed=args.seed * 100 + i)
            completed = simple_completion(
                corrupted, mask, method=args.completion_method,
                k=args.knn_k)

            metrics = evaluate_reconstruction(pc, completed)

            # classifier prediction on completed cloud
            sub = subsample_cloud(completed, cls_n_points,
                                  seed=args.seed + i).reshape(1, -1, 3)
            if args.backend == "torch":
                import torch
                sub_t = torch.from_numpy(sub).float()
                device = next(clf.parameters()).device  # get model device
                pred = int(clf.predict(sub_t.to(device))[0].cpu().numpy())
            else:
                pred = int(clf.predict(sub)[0])
            correct = int(pred == int(y))

            row = {
                "sample": name,
                "class_id": int(y),
                "class_name": id2name.get(int(y), str(y)),
                "missing_rate": f"{mr:.4f}",
                "n_points": int(len(pc)),
                "n_missing": int(mask.sum()),
                "cd": f"{metrics['cd']:.6f}",
                "iou": f"{metrics['iou']:.6f}",
                "geometric_acc": f"{metrics['accuracy']:.6f}",
                "clf_pred": pred,
                "clf_correct": correct,
            }
            rate_rows.append(row)
            all_rows.append(row)

            # save triplet for first few samples per rate
            if i < args.n_triplets:
                fname = (out_dir / "screenshots" /
                         f"triplet_mr{mr:.2f}_{name}.png")
                plot_triplet(pc, corrupted, completed, fname,
                             title=f"{name}  missing={mr:.0%}")

            # collect for grid (cap at 8 per rate)
            if len(grid_samples[mr]) < 8:
                grid_samples[mr].append({
                    "name": name,
                    "original": pc,
                    "corrupted": corrupted,
                    "reconstructed": completed,
                })

        # per-rate summary
        cds = [float(r["cd"]) for r in rate_rows]
        ious = [float(r["iou"]) for r in rate_rows]
        accs = [float(r["clf_correct"]) for r in rate_rows]
        print(f"    CD mean={np.mean(cds):.5f}  "
              f"IoU mean={np.mean(ious):.4f}  "
              f"clf_acc={np.mean(accs):.3f}")

        # grid figure for this rate
        plot_rate_grid(grid_samples[mr], mr,
                       out_dir / "screenshots", max_cols=4)

    # ---- write metrics.csv ----
    with open(metrics_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=metrics_fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"[exp] wrote {metrics_path}  ({len(all_rows)} rows)")

    # ---- summary table ----
    summary_path = out_dir / "summary_by_rate.csv"
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["missing_rate", "mean_cd", "mean_iou",
                    "mean_geometric_acc", "clf_accuracy", "n_samples"])
        for mr in missing_rates:
            rows = [r for r in all_rows
                    if abs(float(r["missing_rate"]) - mr) < 1e-6]
            w.writerow([
                f"{mr:.4f}",
                f"{np.mean([float(r['cd']) for r in rows]):.6f}",
                f"{np.mean([float(r['iou']) for r in rows]):.6f}",
                f"{np.mean([float(r['geometric_acc']) for r in rows]):.6f}",
                f"{np.mean([float(r['clf_correct']) for r in rows]):.6f}",
                len(rows),
            ])
    print(f"[exp] wrote {summary_path}")

    # ---- metric curves ----
    curves_path = out_dir / "screenshots" / "metric_curves.png"
    plot_metric_curves(metrics_path, curves_path)
    print(f"[exp] wrote {curves_path}")

    print(f"[exp] done in {time.time() - t0:.1f}s")
    return metrics_path, summary_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts_dir", type=Path,
                    default=here / "data" / "parts")
    ap.add_argument("--labels_csv", type=Path,
                    default=here / "data" / "labels.csv")
    ap.add_argument("--missing_rates", type=float, nargs="+",
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--num_points", type=int, default=1024)
    ap.add_argument("--output", type=Path, default=here / "results")
    ap.add_argument("--completion_method", type=str, default="knn",
                    choices=["knn", "pca"])
    ap.add_argument("--knn_k", type=int, default=8)
    # classifier
    ap.add_argument("--feat_dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_triplets", type=int, default=4,
                    help="number of per-sample triplet figures per rate")
    ap.add_argument("--backend", type=str, default="numpy",
                    choices=["numpy", "torch"],
                    help="classifier backend: numpy (pure numpy PointNet-like) "
                         "or torch (full PointNet with T-Net and GPU support)")
    args = ap.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
