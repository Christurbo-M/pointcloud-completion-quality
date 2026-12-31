"""Step 5: Visualization.

Renders three panels per sample:
    [original]  [corrupted]  [reconstructed]

Saves PNGs under results/screenshots/. Also provides a helper to render
a *grid* of samples for a fixed missing rate (used in the report).
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _scatter3d(ax, points, title, color="steelblue", ms=2):
    pts = np.asarray(points, dtype=np.float32)
    # drop NaN rows for display
    valid = ~np.isnan(pts).any(axis=1)
    pts = pts[valid]
    if len(pts) == 0:
        ax.text(0.5, 0.5, "empty", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title(title)
        return
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=ms, c=color,
               alpha=0.6, depthshade=False)
    ax.set_title(title)
    ax.set_axis_off()
    # equal aspect
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def plot_triplet(original, corrupted, reconstructed, out_path,
                 title=""):
    """Save a 1x3 scatter figure comparing original / corrupted / completed."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12, 4))
    for i, (pts, ttl, c) in enumerate([
        (original, "Original", "steelblue"),
        (corrupted, "Corrupted", "tomato"),
        (reconstructed, "Reconstructed", "seagreen"),
    ]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        _scatter3d(ax, pts, ttl, color=c, ms=3)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_rate_grid(samples, missing_rate, out_dir, max_cols=4):
    """Render a grid of triplets for a list of samples at one missing rate.

    samples: list of dicts with keys original, corrupted, reconstructed,
             name.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    if n == 0:
        return []
    rows = int(np.ceil(n / max_cols))
    fig = plt.figure(figsize=(4 * max_cols, 4 * rows))
    paths = []
    for i, s in enumerate(samples):
        for j, (pts, ttl, c) in enumerate([
            (s["original"], "orig", "steelblue"),
            (s["corrupted"], "corrupt", "tomato"),
            (s["reconstructed"], "recon", "seagreen"),
        ]):
            ax = fig.add_subplot(rows, max_cols * 3, i * 3 + j + 1,
                                 projection="3d")
            _scatter3d(ax, pts, f"{s['name']} {ttl}", color=c, ms=2)
    fig.suptitle(f"Missing rate = {missing_rate:.0%}", fontsize=14)
    fig.tight_layout()
    fname = out_dir / f"grid_rate_{missing_rate:.2f}.png"
    fig.savefig(fname, dpi=100, bbox_inches="tight")
    plt.close(fig)
    paths.append(fname)
    return paths


def plot_metric_curves(metrics_csv_path, out_path):
    """Plot CD / IoU / accuracy vs missing rate from metrics.csv rows."""
    import csv
    with open(metrics_csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    # aggregate by missing_rate -> mean over samples
    agg = {}
    for r in rows:
        mr = float(r["missing_rate"])
        agg.setdefault(mr, []).append(r)
    rates = sorted(agg)
    cd = [np.mean([float(x["cd"]) for x in agg[r]]) for r in rates]
    iou = [np.mean([float(x["iou"]) for x in agg[r]]) for r in rates]
    # prefer classifier accuracy; fall back to geometric accuracy
    acc = []
    for r in rates:
        rows = agg[r]
        if "clf_correct" in rows[0]:
            acc.append(np.mean([float(x["clf_correct"]) for x in rows]))
        else:
            acc.append(np.mean([float(x.get("geometric_acc",
                                             x.get("accuracy", 0)))
                                for x in rows]))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(rates, cd, "o-")
    axes[0].set_xlabel("Missing rate")
    axes[0].set_ylabel("Chamfer Distance")
    axes[0].set_title("CD vs missing rate")
    axes[1].plot(rates, iou, "o-")
    axes[1].set_xlabel("Missing rate")
    axes[1].set_ylabel("IoU")
    axes[1].set_title("IoU vs missing rate")
    axes[2].plot(rates, acc, "o-")
    axes[2].set_xlabel("Missing rate")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_title("Accuracy vs missing rate")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
