#!/usr/bin/env python3
"""Strips vs a 2D processor grid for dividing one image (results/final/grid_*.csv from grid_sweep.sh).

    python scripts/plot_grid.py   ->  results/final/fig_grid.png, and a table on stdout

Left:   strong scaling, 1 image, images/s vs cores: strips (conv_2x6) vs grid (conv_2x6_grid), ideal.
Middle: 20 cores, whole network by grid shape (rows x columns of cores), ms split by conv kind.
Right:  every conv layer at 20 cores, grid time / strips time (above 1 = grid slower), by input size.
"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
STRIP, GRID, INK, OCV = "#257de0", "#f47230", "#1f2328", "#8a8f98"
KIND = {"s1_ms": ("3x3 s1", "#257de0"), "s2_ms": ("3x3 s2", "#00b894"), "c1x1_ms": ("1x1", "#f2a600")}
D = "results/final/"
rd = lambda f: list(csv.DictReader(open(D + f)))
fig, (a, b, c) = plt.subplots(1, 3, figsize=(19, 5.8), gridspec_kw={"width_ratios": [1, 1, 1.15]})

# left: strong scaling
g = rd("grid_strong.csv")
ser = {k: sorted(((int(r["threads"]), 1e3 / float(r["total_ms"])) for r in g if r["kernels"] == k)) for k in ("2x6", "grid")}
P = [p for p, _ in ser["2x6"]]
base = ser["2x6"][0][1]
a.plot(P, [p * base for p in P], "-", color=INK, lw=2, label="ideal")
a.plot(P, [v for _, v in ser["2x6"]], "o-.", color=STRIP, lw=2.2, ms=6, label="strips (16 channels x full rows)")
a.plot([p for p, _ in ser["grid"]], [v for _, v in ser["grid"]], "s--", color=GRID, lw=2.2, ms=6,
       label="2D grid of cores (most square shape)")
import math
def shape(T):
    r = int(math.sqrt(T))
    while T % r: r -= 1
    return f"{r}\u00d7{T // r}"
for p, v in ser["grid"]:
    if p > 1:
        a.annotate(shape(p), (p, v), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=10, color=GRID)
if os.path.exists(D + "opencv_strong.csv"):
    o = sorted((int(r["threads"]), 1e3 / float(r["forward_median_ms"])) for r in rd("opencv_strong.csv"))
    a.plot([p for p, _ in o], [v for _, v in o], ":", color=OCV, lw=2, label="OpenCV DNN")
a.set_xticks(P); a.set_xlabel("cores P"); a.set_ylabel("images per second (1 image)")
a.set_title("Strong scaling: one image divided", loc="left"); a.set_ylim(0, None); a.legend(loc="upper left")

# middle: grid shapes at 20 cores
sh = rd("grid_shapes.csv")
names = [r["shape"] for r in sh]
x = range(len(sh))
bottom = [0.0] * len(sh)
for key, (lab, col) in KIND.items():
    v = [float(r[key]) for r in sh]
    b.bar(x, v, 0.65, bottom=bottom, color=col, label=lab)
    bottom = [u + w for u, w in zip(bottom, v)]
rest = [float(r["total_ms"]) - bt for r, bt in zip(sh, bottom)]
b.bar(x, rest, 0.65, bottom=bottom, color="#c9ccd1", label="glue, SPPF, softmax")
for i, r in enumerate(sh):
    b.text(i, float(r["total_ms"]) + 0.3, f'{float(r["total_ms"]):.1f}', ha="center", fontsize=11)
b.set_xticks(list(x)); b.set_xticklabels([n if n == "strips" else n.replace("x", "×") for n in names])
b.set_xlabel("how 20 cores share a layer (rows × columns of cores)"); b.set_ylabel("ms per image, 20 cores")
b.set_title("20 cores: strips vs grid shapes", loc="left"); b.legend(loc="upper left", fontsize=10)

# right: per layer
if all(os.path.exists(D + f"layers_{k}_grid_t20.csv") for k in ("3x3s1", "3x3s2", "1x1")):
    cols = {"3x3s1": "#257de0", "3x3s2": "#00b894", "1x1": "#f2a600"}
    i = 0
    for k in ("3x3s1", "3x3s2", "1x1"):
        st = {r["layer"]: r for r in rd(f"layers_{k}_t20.csv")}
        gr = sorted(rd(f"layers_{k}_grid_t20.csv"), key=lambda r: (-int(r["H"]), int(r["C"])))
        xs, ys = [], []
        for r in gr:
            xs.append(i); ys.append(float(r["time_us"]) / float(st[r["layer"]]["time_us"])); i += 1
        c.bar(xs, ys, 0.8, color=cols[k], label=k.replace("3x3s", "3x3 s"))
        if gr:
            c.text(xs[0], max(ys) * 1.02 if max(ys) < 3 else 3.0, "", fontsize=1)
    c.axhline(1, color=INK, lw=1.4)
    c.set_ylabel("grid time / strips time (>1: grid slower)")
    c.set_xlabel("conv layers at 20 cores, large to small feature maps per kind")
    c.set_title("Per layer: where the grid loses", loc="left"); c.legend(loc="upper left")
    c.set_xticks([])
else:
    c.text(0.5, 0.5, "per-layer files missing\n(run grid_sweep.sh step 3)", ha="center", va="center", transform=c.transAxes)
fig.tight_layout()
fig.savefig(D + "fig_grid.png", dpi=200)
print("wrote", D + "fig_grid.png\n")
print(f"{'shape':>7} {'total':>7} {'3x3s1':>6} {'3x3s2':>6} {'1x1':>6} {'other':>6}")
for r in sh:
    t = float(r["total_ms"]); k = [float(r[x]) for x in KIND]
    print(f"{r['shape']:>7} {t:>7.2f} {k[0]:>6.2f} {k[1]:>6.2f} {k[2]:>6.2f} {t - sum(k):>6.2f}")
