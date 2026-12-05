#!/usr/bin/env python3
"""Simple strong/weak scaling for the slides: ideal, ours, (OpenCV), images/s vs cores.
    python scripts/plot_scaling_simple.py  ->  results/final/fig_scaling_simple.png
Strong: 10 images, each divided over P cores (strong_n10.csv). Weak: 10 images per core (weak_k10.csv)."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 13,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
OURS, OCV, INK = "#257de0", "#8a8f98", "#1f2328"
D = "results/final/"
rd = lambda f: sorted(csv.DictReader(open(D + f)), key=lambda r: int(r["threads"]))
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True)
for ax, f, col, title in ((a, "strong_n10.csv", "layer_parallel_ms", "Strong scaling: same work, more cores"),
                          (b, "weak_k10.csv", "image_parallel_ms", "Weak scaling: 10 images per core")):
    r = rd(f)
    P = [int(x["threads"]) for x in r]
    v = [int(x["images"]) * 1e3 / float(x[col]) for x in r]
    ax.plot(P, [p * v[0] for p in P], "-", color=INK, lw=2, label="perfect")
    ax.plot(P, v, "o-", color=OURS, lw=3, ms=7, label="ours")
    if ax is a:
        o = sorted((int(x["threads"]), 1e3 / float(x["forward_median_ms"])) for x in csv.DictReader(open(D + "opencv_strong.csv")))
        ax.plot([p for p, _ in o], [y for _, y in o], "s-", color=OCV, lw=2.5, ms=6, label="OpenCV DNN")
    ax.annotate(f"{v[-1]:.0f} img/s\n{v[-1] / (P[-1] * v[0]) * 100:.0f}% of perfect", xy=(P[-1], v[-1]),
                xytext=(P[-1] - 0.5, v[-1] + (22 if ax is a else -50)), ha="right", fontsize=14, fontweight="bold",
                arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.set_title(title, loc="left"); ax.set_xlabel("cores"); ax.set_xticks(P); ax.set_ylim(0, None)
    ax.legend(loc="upper left")
a.set_ylabel("images per second")
fig.tight_layout()
fig.savefig(D + "fig_scaling_simple.png", dpi=200)
print("wrote", D + "fig_scaling_simple.png")
