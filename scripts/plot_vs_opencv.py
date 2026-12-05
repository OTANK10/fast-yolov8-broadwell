#!/usr/bin/env python3
"""Ours vs OpenCV DNN, throughput vs problem size, 20 cores (results/final/vs_opencv_*.csv).

    python scripts/plot_vs_opencv.py   ->  results/final/fig_vs_opencv.png, and a table on stdout

x: number of images N.  y: images/s (N / wall time for all N images, setup excluded).
Ours: best of the two schemes at each N (solid), and each scheme (thin). OpenCV: best of batched blob
and one image at a time (solid), and each way (thin).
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
ip = [n * 1e3 / float(r["image_parallel_ms"]) for n, r in zip(N, ours)]
lp = [n * 1e3 / float(r["layer_parallel_ms"]) for n, r in zip(N, ours)]
ob = [n * 1e3 / float(ocv[n]["batched_ms"]) for n in N]
os_ = [n * 1e3 / float(ocv[n]["sequential_ms"]) for n in N]
best_o = [max(a, b) for a, b in zip(ip, lp)]
best_c = [max(a, b) for a, b in zip(ob, os_)]

fig, ax = plt.subplots(figsize=(10, 5.8))
ax.plot(N, ip, "o:", color=OURS, lw=1.3, ms=4, alpha=0.55, label="ours: whole images per core")
ax.plot(N, lp, "s:", color=OURS, lw=1.3, ms=4, alpha=0.55, label="ours: each image divided over all cores")
ax.plot(N, ob, "o:", color=OCV, lw=1.3, ms=4, alpha=0.7, label="OpenCV: one batched forward")
ax.plot(N, os_, "s:", color=OCV, lw=1.3, ms=4, alpha=0.7, label="OpenCV: one image at a time")
ax.plot(N, best_o, "-", color=OURS, lw=3, label="ours, best")
ax.plot(N, best_c, "-", color=OCV, lw=3, label="OpenCV DNN, best")
for k in sorted({len(N) - 1, max(range(len(N)), key=lambda i: best_o[i] / best_c[i])}):
    ax.annotate("", xy=(N[k], best_o[k]), xytext=(N[k], best_c[k]), arrowprops=dict(arrowstyle="<->", lw=1.4))
    ax.annotate(f"{best_o[k] / best_c[k]:.1f}\u00d7", xy=(N[k], (best_o[k] + best_c[k]) / 2), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=14, fontweight="bold")
dips = [i for i in range(1, len(N) - 1) if N[i] % T and N[i] > T and best_o[i] < best_o[i - 1]]
for i in dips[:1]:
    ax.annotate(f"N = {N[i]}: {N[i] % T} images\nleft for a 2nd round", xy=(N[i], best_o[i]), xytext=(N[i] + 0.8, best_o[i] + 22),
                fontsize=11, arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xticks(N); ax.set_xlim(0, N[-1] + 3); ax.set_ylim(0, None)
ax.set_xlabel(f"problem size: images N ({T} cores)"); ax.set_ylabel("images per second")
ax.set_title(f"YOLOv8n on {T} cores: ours vs OpenCV DNN", loc="left")
ax.legend(loc="best", fontsize=11)
fig.tight_layout()
fig.savefig(D + "fig_vs_opencv.png", dpi=200)
print("wrote", D + "fig_vs_opencv.png\n")
print(f"{'N':>3} {'ours img':>9} {'ours div':>9} {'ocv batch':>9} {'ocv seq':>8} {'best/best':>9}")
for i, n in enumerate(N):
    print(f"{n:>3} {ip[i]:>9.1f} {lp[i]:>9.1f} {ob[i]:>9.1f} {os_[i]:>8.1f} {best_o[i] / best_c[i]:>9.2f}")
