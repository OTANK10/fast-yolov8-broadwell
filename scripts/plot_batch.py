#!/usr/bin/env python3
"""Economies of scale: N images on 20 cores (results/final/batch.csv from scripts/batch_sweep.sh).

    python scripts/plot_batch.py   ->  results/final/fig_batch.png, and a summary table on stdout

Left:  cost per image (ms of wall time per image) vs N, for image-parallel and layer-parallel, and
       image-parallel with the one-time costs (weights, buffers) spread over the N images.
Right: throughput (images/s) vs N, with the ideal 20 x (1 core, 1 image) rate.
One core, one image (strong.csv, T=1) and OpenCV DNN at 20 threads (opencv_strong.csv) are reference lines.
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
IP, LP, AM, OCV, INK = "#257de0", "#f47230", "#00b894", "#8a8f98", "#1f2328"
D = "results/final/"
rows = sorted(csv.DictReader(open(D + "batch.csv")), key=lambda r: int(r["images"]))
N = [int(r["images"]) for r in rows]
T = int(rows[0]["threads"])
ip = [float(r["image_parallel_ms"]) for r in rows]
lp = [float(r["layer_parallel_ms"]) for r in rows]
fixed = [float(r["load_ms"]) + float(r["first_fwd_ms"]) + float(r["warm_other_ms"]) for r in rows]
one = next(float(r["total_ms"]) for r in csv.DictReader(open(D + "strong.csv")) if int(r["threads"]) == 1)
ocv = next((float(r["forward_median_ms"]) for r in csv.DictReader(open(D + "opencv_strong.csv"))
            if int(r["threads"]) == T), None)

fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.6))
a.plot(N, [t / n for t, n in zip(ip, N)], "o-", color=IP, lw=2, label="image-parallel (1 image per core)")
a.plot(N, [t / n for t, n in zip(lp, N)], "s-", color=LP, lw=2, label=f"layer-parallel (each layer over {T} cores)")
a.plot(N, [(t + f) / n for t, f, n in zip(ip, fixed, N)], "^--", color=AM, lw=2,
       label="image-parallel + one-time costs")
a.axhline(one / T, color=INK, ls=":", lw=1.5, label=f"ideal: 1-core time / {T} = {one / T:.1f} ms")
if ocv:
    a.axhline(ocv, color=OCV, ls="-.", lw=1.5, label=f"OpenCV DNN, {T} threads ({ocv:.1f} ms)")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel(f"images N (on {T} cores)"); a.set_ylabel("wall ms per image (log)")
a.set_title("Cost per image", loc="left"); a.legend(loc="upper right")
b.plot(N, [n * 1e3 / t for t, n in zip(ip, N)], "o-", color=IP, lw=2, label="image-parallel")
b.plot(N, [n * 1e3 / t for t, n in zip(lp, N)], "s-", color=LP, lw=2, label="layer-parallel")
b.axhline(T * 1e3 / one, color=INK, ls=":", lw=1.5, label=f"ideal: {T} x 1-core rate ({T * 1e3 / one:.0f}/s)")
b.set_xscale("log"); b.set_ylim(0, T * 1e3 / one * 1.1)
b.set_xlabel(f"images N (on {T} cores)"); b.set_ylabel("images per second")
b.set_title("Throughput", loc="left"); b.legend(loc="lower right")
ticks = [n for n in (1, 2, 5, 10, 20, 50, 100, 200) if N[0] <= n <= N[-1]]
for ax in (a, b):
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
ys = [y for y in (5, 10, 20, 50, 100, 200, 500, 1000, 2000) if a.get_ylim()[0] <= y <= a.get_ylim()[1]]
a.set_yticks(ys); a.set_yticklabels([str(y) for y in ys])
fig.tight_layout()
fig.savefig(D + "fig_batch.png", dpi=200)
print(f"wrote {D}fig_batch.png\n")
print(f"{'N':>4} {'img-par ms':>10} {'ms/img':>7} {'img/s':>6} {'eff%':>5} {'+fixed ms/img':>13} {'lay-par ms/img':>14}")
for n, t, l, f in zip(N, ip, lp, fixed):
    print(f"{n:>4} {t:>10.1f} {t / n:>7.2f} {n * 1e3 / t:>6.1f} {100 * one * n / (T * t):>5.0f} {(t + f) / n:>13.2f} {l / n:>14.2f}")
