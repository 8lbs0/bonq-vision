"""Standard detection-evaluation plots (PNG), from bonq_vision.evaluate results.

    bonq-vision eval -m red --data data/synth_eval --plots docs/eval

pr_curve.png        precision vs recall at IoU 0.5 (area = AP50)
f1_confidence.png   F1 vs score threshold (where to set a confidence cut)
ap_vs_iou.png       AP at IoU 0.50..0.95 (its mean is mAP50-95: how tight the boxes are)
iou_hist.png        IoU of every true positive
confusion.png       target / background confusion matrix at IoU 0.5
recall_by_size.png  recall per object-size bin (small objects are the hard part)

Needs matplotlib (laptop: pip install matplotlib; Pi: sudo apt install python3-matplotlib).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Reference chart palette (light): categorical slots 1-2, ink, recessive chrome, blue sequential ramp.
SERIES = ["#2a78d6", "#eb6834"]
DASHES = ["-", "--"]  # second encoding so series identity is never colour alone
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SEQ = ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"]


def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "lines.linewidth": 2,
    })


def plot_all(curves_by_row: dict[str, dict], by_size: dict | None, out: str | Path, title: str = "") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    _style(plt)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(curves_by_row)
    k0 = rows[0]  # first row = the detections the drone acts on (confirmed only, for -m red)
    sub = f"  ({title})" if title else ""
    written = []

    def save(fig, name):
        fig.tight_layout()
        p = out / name
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

    # Precision-recall at IoU 0.5
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for i, k in enumerate(rows):
        r, p = curves_by_row[k]["pr"]
        ap = curves_by_row[k]["ap_by_iou"][0.5]
        ax.plot(np.r_[0, r], np.r_[p[0] if len(p) else 1, p], DASHES[i], color=SERIES[i],
                label=f"{k}  (AP50 {ap:.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    ax.set_title("Precision-recall, IoU 0.5" + sub)
    ax.legend(loc="lower left")
    save(fig, "pr_curve.png")

    # F1 vs confidence threshold
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for i, k in enumerate(rows):
        conf, f1 = curves_by_row[k]["f1_conf"]
        if len(conf):
            j = int(np.argmax(f1))
            ax.plot(conf, f1, DASHES[i], color=SERIES[i], label=f"{k}  (best F1 {f1[j]:.2f} at {conf[j]:.2f})")
            ax.plot(conf[j], f1[j], "o", ms=8, color=SERIES[i], mec=SURFACE, mew=2)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Score threshold (keep detections scoring at least x)", ylabel="F1")
    ax.set_title("F1 vs confidence" + sub)
    ax.legend(loc="lower left")
    save(fig, "f1_confidence.png")

    # AP vs IoU threshold
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for i, k in enumerate(rows):
        d = curves_by_row[k]["ap_by_iou"]
        t = np.array(sorted(d))
        ap = np.array([d[x] for x in t])
        ax.plot(t, ap, DASHES[i], marker="o", ms=7, color=SERIES[i], mec=SURFACE, mew=2,
                label=f"{k}  (mAP50-95 {np.nanmean(ap):.3f})")
    ax.set(xlim=(0.48, 0.97), ylim=(0, 1.02), xlabel="IoU threshold", ylabel="AP")
    ax.set_title("AP vs IoU threshold" + sub)
    ax.legend(loc="lower left")
    save(fig, "ap_vs_iou.png")

    # IoU of true positives
    ious = curves_by_row[k0]["tp_iou"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(ious, bins=np.linspace(0.5, 1, 26), color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    if len(ious):
        ax.axvline(ious.mean(), color=INK2, lw=1.5, ls=":")
        ax.annotate(f"mean {ious.mean():.3f}", (ious.mean(), ax.get_ylim()[1] * 0.93), xytext=(-6, 0),
                    textcoords="offset points", ha="right", color=INK2)
    ax.set(xlim=(0.5, 1), xlabel="IoU with ground truth", ylabel="True positives")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"IoU of true positives ({k0})" + sub)
    save(fig, "iou_hist.png")

    # Confusion matrix: rows = actual, cols = predicted
    c = curves_by_row[k0]["confusion"]
    m = np.array([[c["tp"], c["fn"]], [c["fp"], 0]])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(m, cmap=LinearSegmentedColormap.from_list("seq", SEQ), vmin=0, vmax=max(m.max(), 1))
    for (y, x), v in np.ndenumerate(m):
        ax.text(x, y, "n/a" if (y, x) == (1, 1) else str(v), ha="center", va="center", fontsize=14,
                fontweight="bold", color=SURFACE if v > m.max() * 0.55 else INK)
    for y in range(2):  # cell outlines so near-zero cells don't vanish into the surface
        for x in range(2):
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, ec=GRID, lw=1.5))
    ax.set_xticks([0, 1], ["red_circle", "background"])
    ax.set_yticks([0, 1], ["red_circle", "background"])
    ax.set(xlabel="Predicted", ylabel="Actual")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Confusion matrix, IoU 0.5\n{k0}" + sub, fontsize=11)
    save(fig, "confusion.png")

    # Recall by object size
    if by_size:
        bins = list(by_size)
        x = np.arange(len(bins))
        wbar = 0.38
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for i, k in enumerate(rows):
            rec = [by_size[b][k]["recall"] for b in bins]
            bars = ax.bar(x + (i - 0.5) * wbar, rec, wbar - 0.04, color=SERIES[i], label=k,
                          hatch=None if i == 0 else "//", edgecolor=SURFACE, linewidth=0)
            for b, v in zip(bars, rec):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v * 100:.0f}%", ha="center",
                        fontsize=8, color=INK2)
        ax.set_xticks(x, [f"{b}\n(n={by_size[b][k0]['targets']})" for b in bins])
        ax.set(ylim=(0, 1.08), ylabel="Recall at IoU 0.5", xlabel="Target diameter in image")
        ax.grid(axis="x", visible=False)
        ax.set_title("Recall by object size" + sub, pad=28)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
        save(fig, "recall_by_size.png")
    return written
