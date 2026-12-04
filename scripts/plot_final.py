#!/usr/bin/env python3
"""Figures for the final report from results/final/ (written by scripts/final_sweep.sh on ece028).

    python scripts/plot_final.py [results/final]   ->  results/final/fig_*.png

  fig_t1.png       one core, whole network: OpenCV vs the mid-project team kernels vs conv_2x6, split by kernel
  fig_layers.png   one core, per layer: FLOPs/cycle of conv_2x6 for every 3x3 s1, 3x3 s2 and 1x1 layer
  fig_strong.png   strong scaling, 1 image: speedup and efficiency vs threads (whole network, per kernel, OpenCV)
  fig_weak.png     weak scaling, P images on P threads: time per round and efficiency
  fig_omp.png      fork/join + barrier vs threads, and reducing 1M floats with linear / MST / bucket
Large labels on purpose (feedback on the mid-project report).
"""
import csv
import glob
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else "results/final"
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2.2, "lines.markersize": 7})
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed categorical order
GREY, INK = "#8a8f98", "#1f2328"
PEAK = 32.0


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(D, name), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(D, name))


def team_t1():
    """by-kernel split of the 1-core team run, from its csv line"""
    for line in open(os.path.join(D, "pipeline_t1_team.txt")):
        if line.startswith("csv,strong"):
            v = line.strip().split(",")
            return {"total": float(v[4]), "3x3 s1": float(v[5]), "3x3 s2": float(v[6]), "1x1": float(v[7]),
                    "other": float(v[8]) + float(v[9]) + float(v[10])}


strong = rows(os.path.join(D, "strong.csv"))
s1 = {int(r["threads"]): r for r in strong}
T = sorted(s1)
t1 = s1[1]
ocv = {int(r["threads"]): float(r["forward_median_ms"]) for r in rows(os.path.join(D, "opencv_strong.csv")) if r["forward_median_ms"]}

# ---------------------------------------------------------------- one core, whole network
team = team_t1()
ours = {"total": float(t1["total_ms"]), "3x3 s1": float(t1["s1_ms"]), "3x3 s2": float(t1["s2_ms"]), "1x1": float(t1["c1x1_ms"]),
        "other": float(t1["sppf_ms"]) + float(t1["softmax_ms"]) + float(t1["glue_ms"])}
fig, ax = plt.subplots(figsize=(9, 4.6))
parts = ["3x3 s1", "3x3 s2", "1x1", "other"]
labels = ["OpenCV DNN", "mid-project kernels\n(one per owner)", "conv_2x6\n(final)"]
for i, src in enumerate([None, team, ours]):
    if src is None:
        ax.barh(i, ocv[1], color=GREY, height=0.6)
        ax.text(ocv[1] + 1, i, f"{ocv[1]:.1f} ms", va="center")
        continue
    left = 0
    for j, p in enumerate(parts):
        ax.barh(i, src[p], left=left, color=C[j] if p != "other" else "#c8ccd2", height=0.6,
                edgecolor="white", linewidth=2, label=p if i == 2 else None)
        left += src[p]
    ax.text(left + 1, i, f"{src['total']:.1f} ms  ({ocv[1] / src['total']:.2f}x OpenCV)", va="center")
ax.set_yticks(range(3)); ax.set_yticklabels(labels); ax.invert_yaxis()
ax.set_xlabel("ms per image, 1 core (lower is better)")
ax.set_xlim(0, max(ocv[1], team["total"]) * 1.35)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
fig.suptitle("YOLOv8n, batch 1, 640x640, one core of ece028", x=0.01, ha="left", fontsize=15)
ax.grid(axis="y", visible=False)
save(fig, "fig_t1.png")

# ---------------------------------------------------------------- per layer, one core
fig, axs = plt.subplots(1, 3, figsize=(16, 5.0), sharey=True, gridspec_kw={"width_ratios": [32, 12, 24]})
for ax, kind, name in zip(axs, ["3x3s1", "3x3s2", "1x1"], ["3x3 s1 (32)", "3x3 s2 (7)", "1x1 (24)"]):
    p = os.path.join(D, f"layers_{kind}_t1.csv")
    if not os.path.exists(p):
        continue
    rr = rows(p)
    fpc = [float(r["flops"]) / (float(r["time_us"]) * 3.4e3) for r in rr]
    tot = sum(float(r["flops"]) for r in rr) / (sum(float(r["time_us"]) for r in rr) * 3.4e3)
    ax.bar(range(len(fpc)), fpc, color=C[["3x3s1", "3x3s2", "1x1"].index(kind)], width=0.8)
    ax.axhline(PEAK, color=INK, ls=":", lw=1.5)
    ax.axhline(tot, color=INK, ls="--", lw=1.2)
    ax.text(-0.4, 34.0, f"all: {tot:.1f} = {100 * tot / PEAK:.0f}% of peak", ha="left", fontsize=12)
    ax.set_title(name, loc="left")
    ax.set_xlabel("layer (network order)")
    ax.set_xticks([])
axs[0].set_ylabel("FLOPs/cycle, 1 core")
axs[0].set_ylim(0, 36)
fig.suptitle("conv_2x6 on every real layer, one core (dotted = peak 32, dashed = all layers; cycles = time x 3.4 GHz)",
             x=0.01, ha="left", fontsize=15)
save(fig, "fig_layers.png")

# ---------------------------------------------------------------- strong scaling
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2))
series = [("whole network", "total_ms", C[0]), ("3x3 s1 layers", "s1_ms", C[1]), ("3x3 s2 layers", "s2_ms", C[2]),
          ("1x1 layers", "c1x1_ms", C[3]), ("glue (layout, concat, ...)", "glue_ms", C[4])]
for name, col, c in series:
    base = float(s1[1][col])
    sp = [base / float(s1[t][col]) for t in T]
    a1.plot(T, sp, "-o", color=c, label=name)
    a2.plot(T, [100 * s / t for s, t in zip(sp, T)], "-o", color=c, label=name)
if ocv:
    To = sorted(ocv)
    a1.plot(To, [ocv[1] / ocv[t] for t in To], "--s", color=GREY, label="OpenCV DNN (whole network)")
    a2.plot(To, [100 * ocv[1] / ocv[t] / t for t in To], "--s", color=GREY, label="OpenCV DNN (whole network)")
a1.plot(T, T, ":", color=INK, lw=1.5, label="ideal")
a1.set_xlabel("threads (one per core)"); a1.set_ylabel("speedup over 1 thread")
a1.set_title("Strong scaling: one image", loc="left")
a2.axhline(100, color=INK, ls=":", lw=1.5)
a2.set_xlabel("threads (one per core)"); a2.set_ylabel("parallel efficiency (%)"); a2.set_ylim(0, 110)
a2.set_title("Efficiency = speedup / threads", loc="left")
a1.legend(loc="upper left", frameon=False)
save(fig, "fig_strong.png")

# ---------------------------------------------------------------- weak scaling
wk = rows(os.path.join(D, "weak.csv"))
P = [int(r["images"]) for r in wk]
rnd = [float(r["round_ms"]) for r in wk]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.0))
a1.plot(P, rnd, "-o", color=C[0], label="P images on P threads")
a1.axhline(rnd[0], color=INK, ls=":", lw=1.5, label="ideal (flat)")
st = [float(s1[p]["total_ms"]) * p for p in P if p in s1]
a1.plot([p for p in P if p in s1], st, "-s", color=C[1], label="same P images, one at a time\non P threads (strong)")
a1.set_xlabel("images = threads"); a1.set_ylabel("ms for all P images"); a1.set_ylim(0, None)
a1.set_title("Weak scaling: work grows with threads", loc="left")
a1.legend(frameon=False, loc="upper left")
a2.plot(P, [100 * rnd[0] / r for r in rnd], "-o", color=C[0])
a2.axhline(100, color=INK, ls=":", lw=1.5)
a2.set_ylim(0, 110); a2.set_xlabel("images = threads"); a2.set_ylabel("weak-scaling efficiency (%)")
a2.set_title("Efficiency = time(1) / time(P)", loc="left")
save(fig, "fig_weak.png")

# ---------------------------------------------------------------- OpenMP costs
om = rows(os.path.join(D, "omp_costs.csv"))
def get(what, n=None):
    rr = [r for r in om if r["what"] == what and (n is None or int(r["n_floats"]) == n)]
    return [int(r["threads"]) for r in rr], [float(r["us"]) for r in rr]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.0))
for (what, c, name) in [("fork_join", C[0], "fork/join of an empty parallel for"), ("barrier", C[1], "one barrier")]:
    x, y = get(what)
    a1.plot(x, y, "-o", color=c, label=name)
x, y = get("barrier")
alpha = y[-1] / math.log2(x[-1]) if x[-1] > 1 else 0
a1.plot(x, [alpha * math.log2(p) for p in x], ":", color=INK, lw=1.5, label=r"tree model $\alpha\log_2 p$")
a1.set_xlabel("threads p"); a1.set_ylabel("microseconds"); a1.set_ylim(0, None)
a1.set_title("Synchronization: paid once per layer", loc="left")
a1.legend(frameon=False, loc="upper left")
nbig = max(int(r["n_floats"]) for r in om if r["what"].startswith("reduce"))
for (what, c, name) in [("reduce_linear", C[2], "linear: thread 0 adds all"), ("reduce_mst", C[3], "MST (binomial tree)"),
                        ("reduce_bucket", C[4], "bucket (reduce-scatter)")]:
    x, y = get(what, nbig)
    a2.plot(x, y, "-o", color=c, label=name)
a2.set_xlabel("threads p"); a2.set_ylabel("microseconds"); a2.set_ylim(0, None)
a2.set_title(f"Reducing p partial sums of {nbig // 1024}K floats ({nbig * 4 // 2**20} MB)", loc="left")
a2.legend(frameon=False, loc="upper left")
save(fig, "fig_omp.png")
