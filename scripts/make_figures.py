#!/usr/bin/env python
"""Create the report figures (charts + pipeline diagram) from the experiment data."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXP = os.path.join(ROOT, "results", "experiments")
OUT = os.path.join(ROOT, "results", "figures")

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})


def load(name="experiments.json"):
    with open(os.path.join(EXP, name), "r", encoding="utf-8") as f:
        return json.load(f)


def chart_ratio(d):
    rows = d["ratio_sweep"]
    r = [x["ratio"] for x in rows]
    m = [x["n_matches"] for x in rows]
    i = [x["n_inliers"] for x in rows]
    ratio = [x["inlier_ratio"] * 100 for x in rows]

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(r))
    ax.bar(x - 0.2, m, width=0.4, label="matches", color="#8fb8de")
    ax.bar(x + 0.2, i, width=0.4, label="RANSAC inliers", color="#3b6ea5")
    ax.set_xticks(x)
    ax.set_xticklabels(["%.2f" % v for v in r])
    ax.set_xlabel("Lowe ratio threshold")
    ax.set_ylabel("number of matches")
    ax2 = ax.twinx()
    ax2.plot(x, ratio, "o-", color="#d95f02", lw=1.8, label="inlier ratio (%)")
    ax2.set_ylabel("inlier ratio (%)")
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_chart_ratio.png"))
    plt.close(fig)


def chart_noise(d):
    rows = d["noise"]
    s = [x["noise_sigma"] for x in rows]
    i = [x["n_inliers"] for x in rows]
    rr = [x["inlier_ratio"] * 100 for x in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(s, i, "o-", color="#3b6ea5", label="RANSAC inliers")
    ax.set_xlabel("Gaussian noise sigma added to image 2")
    ax.set_ylabel("inliers")
    ax2 = ax.twinx()
    ax2.plot(s, rr, "s--", color="#d95f02", label="inlier ratio (%)")
    ax2.set_ylabel("inlier ratio (%)")
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_chart_noise.png"))
    plt.close(fig)


def chart_ransac(d):
    rows = d["ransac_threshold"]
    t = [x["threshold_px"] for x in rows]
    i = [x["n_inliers"] for x in rows]
    e = [x["reproj_mean_px"] for x in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(t, i, "o-", color="#3b6ea5", label="inliers")
    ax.set_xlabel("RANSAC threshold (px, bidirectional error)")
    ax.set_ylabel("inliers")
    ax2 = ax.twinx()
    ax2.plot(t, e, "s--", color="#d95f02", label="mean reprojection error (px)")
    ax2.set_ylabel("mean reprojection error (px)")
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_chart_ransac.png"))
    plt.close(fig)


def diagram_pipeline():
    """Block diagram of the implemented pipeline (matches steps 1-5 of the brief)."""
    steps = [
        ("Input\nimages", "#dfe6ee"),
        ("SIFT keypoint\ndetection\n(DoG extrema)", "#cfe0f5"),
        ("SIFT descriptors\n(128-D gradient\nhistogram)", "#cfe0f5"),
        ("Match\ndescriptors\n(ratio + mutual)", "#cfe0f5"),
        ("RANSAC\nhomography\n(bidir. error)", "#cfe0f5"),
        ("Warp to\nreference\nframe", "#d6ecd2"),
        ("Gain\ncompensation", "#d6ecd2"),
        ("Multi-band\nblending", "#d6ecd2"),
        ("Panorama", "#f2dfc4"),
    ]
    fig, ax = plt.subplots(figsize=(15.5, 3.0))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0.1, 2.9)
    ax.axis("off")
    n = len(steps)
    w, h = 1.50, 1.00
    gap = (15.5 - n * w) / (n - 1)
    y = 1.05
    for k, (text, color) in enumerate(steps):
        x = k * (w + gap)
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                             linewidth=1.2, edgecolor="#4a5568", facecolor=color)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.0)
        if k < n - 1:
            arrow = FancyArrowPatch((x + w + 0.02, y + h / 2),
                                    (x + w + gap - 0.02, y + h / 2),
                                    arrowstyle="-|>", mutation_scale=14,
                                    color="#4a5568", lw=1.4)
            ax.add_patch(arrow)
    # step labels under the boxes
    groups = [("Step 1", 1, 1), ("Step 2", 2, 2), ("Step 3", 3, 3),
              ("Step 4", 4, 4), ("Step 5", 5, 7)]
    for label, a, b in groups:
        x0 = a * (w + gap)
        x1 = b * (w + gap) + w
        ax.plot([x0, x1], [y - 0.22, y - 0.22], color="#4a5568", lw=1)
        ax.text((x0 + x1) / 2, y - 0.42, label, ha="center", va="center", fontsize=9.5)
    ax.text(7.75, 0.35,
            "detect interest points  ->  local descriptors  ->  correspondences  ->  "
            "geometric transformation  ->  alignment and blending",
            ha="center", va="center", fontsize=9.5, style="italic")
    fig.tight_layout(pad=0.25)
    fig.savefig(os.path.join(OUT, "fig_pipeline_diagram.png"))
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    chart_ratio(d)
    chart_noise(d)
    chart_ransac(d)
    diagram_pipeline()
    print("figures saved to", OUT)


if __name__ == "__main__":
    main()
