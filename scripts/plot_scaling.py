#!/usr/bin/env python3
"""Strong and weak scaling as throughput (images/s) vs cores, ideal vs measured.

    python scripts/plot_scaling.py   ->  results/final/fig_scaling_imgs.png

Strong: one image, every layer split over P cores (strong.csv; OpenCV: opencv_strong.csv).
        ideal = P x the 1-core rate. The arrow marks the gap at the largest P.
Weak:   K images per core (weak_k10.csv from scripts/weak_sweep.sh), image-parallel, so the work grows
        with P. ideal = P x the 1-core rate on K images. 1 image per core (weak.csv) is shown too.
"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
OURS, OURS2, OCV, INK = "#257de0", "#00b894", "#8a8f98", "#1f2328"
D = "results/final/"
rd = lambda f: list(csv.DictReader(open(D + f)))

fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.8))

# strong
o = {int(r["threads"]): 1e3 / float(r["forward_median_ms"]) for r in rd("opencv_strong.csv")}
if os.path.exists(D + "strong_n10.csv"):  # fixed workload of 10 images
    s10 = sorted(rd("strong_n10.csv"), key=lambda r: int(r["threads"]))
    P = [int(r["threads"]) for r in s10]
    ipi = [int(r["images"]) * 1e3 / float(r["image_parallel_ms"]) for r in s10]
    ipl = [int(r["images"]) * 1e3 / float(r["layer_parallel_ms"]) for r in s10]
    base = max(ipi[0], ipl[0])
    a.plot(P, [p * base for p in P], "-", color=INK, lw=2, label="ideal (P x 1-core rate)")
    a.plot(P, ipi, "o-.", color=OURS, lw=2.2, ms=6, label="ours, image-parallel")
    a.plot(P, ipl, "D--", color=OURS2, lw=2, ms=5, label="ours, layer-parallel")
    ips = ipi if ipi[-1] >= ipl[-1] else ipl
    if int(s10[0]["images"]) in P:  # one image per core: a single round
        k = P.index(int(s10[0]["images"]))
        a.annotate(f"{P[k]} cores: 1 round\n({ipi[k] / (P[k] * base) * 100:.0f}% of ideal)", xy=(P[k], ipi[k]),
                   xytext=(P[k] + 0.6, ipi[k] + 14), fontsize=12, arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    title = "Strong scaling: 10 images"
else:  # 1 image (strong.csv)
    s = sorted(rd("strong.csv"), key=lambda r: int(r["threads"]))
    P = [int(r["threads"]) for r in s]
    ips = [1e3 / float(r["total_ms"]) for r in s]
    base = ips[0]
    a.plot(P, [p * base for p in P], "-", color=INK, lw=2, label="ideal (P x 1-core rate)")
    a.plot(P, ips, "o-.", color=OURS, lw=2.2, ms=6, label="ours, measured")
    title = "Strong scaling: 1 image, layers split over P cores"
a.plot(sorted(o), [o[p] for p in sorted(o)], "s:", color=OCV, lw=2, ms=5, label="OpenCV DNN (P threads)")
pm = P[-1]
a.annotate("", xy=(pm, ips[-1]), xytext=(pm, pm * base), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.5))
a.text(pm - 0.4, (ips[-1] + pm * base) / 2, f"{ips[-1] / (pm * base) * 100:.0f}% of ideal\n"
       f"({ips[-1]:.0f} vs {pm * base:.0f} img/s)", ha="right", va="center", fontsize=12)
a.set_title(title, loc="left")
a.set_xlabel("cores P"); a.set_ylabel("images per second")
a.set_xlim(0, pm + 1); a.set_ylim(0, None); a.legend(loc="upper left")

# weak
if os.path.exists(D + "weak_k10.csv"):
    w = sorted(rd("weak_k10.csv"), key=lambda r: int(r["threads"]))
    Pw = [int(r["threads"]) for r in w]
    ipw = [int(r["images"]) * 1e3 / float(r["image_parallel_ms"]) for r in w]
    b.plot(Pw, [p * ipw[0] for p in Pw], "-", color=INK, lw=2, label="ideal (P x 1-core rate)")
    b.plot(Pw, ipw, "o-.", color=OURS, lw=2.2, ms=6, label="ours, 10 images per core")
    b.annotate("", xy=(Pw[-1], ipw[-1]), xytext=(Pw[-1], Pw[-1] * ipw[0]),
               arrowprops=dict(arrowstyle="<->", color=INK, lw=1.5))
    b.text(Pw[-1], 45, f"{ipw[-1] / (Pw[-1] * ipw[0]) * 100:.0f}% of ideal\n"
           f"({ipw[-1]:.0f} vs {Pw[-1] * ipw[0]:.0f} img/s at {Pw[-1]} cores)", ha="right", va="center", fontsize=12)
w1 = sorted(rd("weak.csv"), key=lambda r: int(r["images"]))
b.plot([int(r["images"]) for r in w1], [int(r["images"]) * 1e3 / float(r["round_ms"]) for r in w1], "^:",
       color=OURS2, lw=2, ms=6, label="ours, 1 image per core")
b.set_title("Weak scaling: 10 images per core", loc="left")
b.set_xlabel("cores P (work = 10 x P images)"); b.set_ylabel("images per second")
b.set_xlim(0, 21); b.set_ylim(0, None); b.legend(loc="upper left")
for ax in (a, b): ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 16, 20])
fig.tight_layout()
fig.savefig(D + "fig_scaling_imgs.png", dpi=200)
print("wrote", D + "fig_scaling_imgs.png")
