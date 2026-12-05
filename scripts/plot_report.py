#!/usr/bin/env python3
"""Per-layer performance vs the baseline for the final report.

    python scripts/plot_report.py   ->  results/final/fig_layers_vs_opencv.png

One core. Ours: conv_2x6 on every real layer (results/final/layers_<kind>_t1.csv, bench_layer,
bias + SiLU fused). Baseline: OpenCV DNN per-layer times inside the full network, 1 thread,
Winograd off (baseline/layers_1t_direct.csv, same image). FLOPs/cycle = FLOPs / (time x 3.4 GHz).
Layers sorted by output size within each kind, so the x axis runs from large to small feature maps.
"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 12,
                     "xtick.labelsize": 10, "ytick.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
OURS, OCV, INK = "#257de0", "#8a8f98", "#1f2328"
oc = {}
for r in csv.DictReader(open("baseline/layers_1t_direct.csv")):
    if r["kind"].startswith("Conv"):
        oc[".".join(p for p in r["layer"].strip("/").split("/") if p not in ("conv", "Conv"))] = float(r["ms"]) * 1e3
fig, axs = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True, gridspec_kw={"width_ratios": [32, 11, 24]})
for ax, kind, title in zip(axs, ["3x3s1", "3x3s2", "1x1"], ["3x3 stride 1", "3x3 stride 2", "1x1"]):
    rows = [r for r in csv.DictReader(open(f"results/final/layers_{kind}_t1.csv")) if r["layer"] in oc]
    rows.sort(key=lambda r: (-int(r["H"]), int(r["C"]), int(r["K"])))
    x = range(len(rows))
    ours = [float(r["flops"]) / (float(r["time_us"]) * 3.4e3) for r in rows]
    base = [float(r["flops"]) / (oc[r["layer"]] * 3.4e3) for r in rows]
    w = 0.4
    ax.bar([i - w / 2 for i in x], base, w, color=OCV, label="OpenCV DNN")
    ax.bar([i + w / 2 for i in x], ours, w, color=OURS, label="ours (conv_2x6)")
    ax.axhline(32, color=INK, ls=":", lw=1.4)
    fl = sum(float(r["flops"]) for r in rows)
    to = fl / (sum(float(r["time_us"]) for r in rows) * 3.4e3)
    tb = fl / (sum(oc[r["layer"]] for r in rows) * 3.4e3)
    ax.set_title(f"{title}, {len(rows)} layers\nours {to:.1f} vs OpenCV {tb:.1f}", loc="left")
    # tick label = feature-map size, shown where it changes
    labs, last = [], None
    for r in rows:
        s = f'{r["H"]}'
        labs.append(s if s != last else "")
        last = s
    ax.set_xticks(list(x)); ax.set_xticklabels(labs, rotation=90)
    ax.set_xlabel("layers (input H = W)")
axs[0].set_ylabel("FLOPs/cycle, 1 core (peak 32, dotted)")
axs[0].set_ylim(0, 34)
axs[0].legend(loc="lower left", frameon=True)
fig.tight_layout()
out = "results/final/fig_layers_vs_opencv.png"
fig.savefig(out, dpi=200)
print("wrote", out)
