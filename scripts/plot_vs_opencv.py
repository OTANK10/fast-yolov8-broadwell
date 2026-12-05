#!/usr/bin/env python3
"""Ours vs OpenCV DNN, throughput vs problem size, 20 cores, strong-scaling scheme only
(results/final/vs_opencv_*.csv from vs_opencv_sweep.sh).

    python scripts/plot_vs_opencv.py   ->  results/final/fig_vs_opencv.png, and a table on stdout

x: number of images N.  y: images/s (N / wall time for all N images, setup excluded).
Ours: every image divided over all 20 cores, one image after another (the generic scheme: it needs no
batch and works the same for any number of images). OpenCV: the same, one image at a time on 20 threads,
and, for reference, its best case, one forward on a batched N-image blob.
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
OURS, OCV = "#257de0", "#8a8f98"
D = "results/final/"
ours = sorted(csv.DictReader(open(D + "vs_opencv_ours.csv")), key=lambda r: int(r["images"]))
ocv = {int(r["images"]): r for r in csv.DictReader(open(D + "vs_opencv_opencv.csv"))}
N = [int(r["images"]) for r in ours]
T = int(ours[0]["threads"])
us = [n * 1e3 / float(r["layer_parallel_ms"]) for n, r in zip(N, ours)]
cs = [n * 1e3 / float(ocv[n]["sequential_ms"]) for n in N]
cb = [n * 1e3 / float(ocv[n]["batched_ms"]) for n in N]

fig, ax = plt.subplots(figsize=(10, 5.6))
ax.plot(N, us, "o-", color=OURS, lw=3, ms=7, label="ours")
ax.plot(N, cs, "s-", color=OCV, lw=3, ms=6, label="OpenCV DNN")
k = len(N) - 1
ax.annotate("", xy=(N[k], us[k]), xytext=(N[k], cs[k]), arrowprops=dict(arrowstyle="<->", lw=1.4))
ax.text(N[k] + 0.6, (us[k] + cs[k]) / 2, f"{us[k] / cs[k]:.1f}\u00d7", va="center", fontsize=15, fontweight="bold")
ax.set_xticks(N); ax.set_xlim(0, N[-1] + 4); ax.set_ylim(0, max(us) * 1.25)
ax.set_xlabel(f"problem size: images N ({T} cores)"); ax.set_ylabel("images per second")
ax.set_title(f"One image at a time on {T} cores", loc="left")
ax.legend(loc="lower right", fontsize=11)
fig.tight_layout()
fig.savefig(D + "fig_vs_opencv.png", dpi=200)
print("wrote", D + "fig_vs_opencv.png\n")
print(f"{'N':>3} {'ours':>6} {'ocv 1-by-1':>10} {'ocv batch':>9} {'vs 1-by-1':>9} {'vs batch':>8}")
for i, n in enumerate(N):
    print(f"{n:>3} {us[i]:>6.1f} {cs[i]:>10.1f} {cb[i]:>9.1f} {us[i] / cs[i]:>9.2f} {us[i] / cb[i]:>8.2f}")
