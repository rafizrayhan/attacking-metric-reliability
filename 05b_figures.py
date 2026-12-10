"""
Step 5b: Figures 1 and 2 for the paper.
Input : results/split_half_summary.csv, results/k_estimates.csv
Output: figures/fig1_reliability_curves.png, figures/fig2_minutes_to_07.png
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
Path("figures").mkdir(exist_ok=True)
S = pd.read_csv("results/split_half_summary.csv")
K = pd.read_csv("results/k_estimates.csv")
GROUPS = ["FW", "AM/W", "CM", "FB", "CB"]
GNAME = {"FW": "Forwards", "AM/W": "Attacking mids and wingers", "CM": "Central midfielders",
         "FB": "Full-backs", "CB": "Centre-backs"}
MNAME = {"np_shots": "NP shots", "npxg": "npxG", "npxg_per_shot": "npxG per shot",
         "np_goals": "NP goals", "finishing": "NPG minus npxG", "key_passes": "Key passes",
         "xa": "xA", "assists": "Assists", "xg_chain": "xGChain", "xg_buildup": "xGBuildup"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#eeeeee", "#cccccc"
HI = {"npxg": "#257de0", "key_passes": "#f47230", "np_goals": "#00b894"}  # 3 highlighted series
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

def style(ax):
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(AXIS)

# ---------------- Figure 1 ----------------
fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), dpi=200, sharey=True)
Tgrid = np.linspace(200, 1450, 200)
for ax, grp in zip(axes.flat, GROUPS):
    for met in MNAME:
        d = S[(S.group == grp) & (S.metric == met)].sort_values("T")
        k = K[(K.group == grp) & (K.metric == met)]["k"].iloc[0]
        col = HI.get(met, "#c4c4c4"); lw = 2 if met in HI else 1; z = 3 if met in HI else 1
        if np.isfinite(k):
            ax.plot(Tgrid, Tgrid / (Tgrid + k), color=col, lw=lw, zorder=z)
        ax.scatter(d["T"], d["r_mean"], s=22 if met in HI else 10, color=col, zorder=z + 1,
                   edgecolor="white", linewidth=1 if met in HI else 0.5)
        if met in HI:
            ax.vlines(d["T"], d["r_lo"], d["r_hi"], color=col, lw=1, alpha=0.6, zorder=z)
    ax.axhline(0.7, color="#999999", lw=0.9, ls=(0, (4, 3)))
    ax.set_title(GNAME[grp], loc="left", fontsize=10.5, color=INK)
    ax.set_xticks([270, 450, 630, 900, 1350]); ax.set_ylim(-0.08, 0.9); ax.set_xlim(200, 1450)
    style(ax)
for ax in axes[1]: ax.set_xlabel("Minutes in each half (T)")
for ax in axes[:, 0]: ax.set_ylabel("Split-half r")
leg = axes.flat[5]; leg.axis("off")
for i, (met, col) in enumerate(list(HI.items()) + [("other", "#c4c4c4")]):
    y = 0.92 - i * 0.12
    leg.plot([0.05, 0.2], [y, y], color=col, lw=2 if met in HI else 1, transform=leg.transAxes)
    leg.text(0.25, y, MNAME.get(met, "Other 7 metrics"), va="center", transform=leg.transAxes, fontsize=10)
leg.plot([0.05, 0.2], [0.92 - 4 * 0.12] * 2, color="#999999", lw=0.9, ls=(0, (4, 3)), transform=leg.transAxes)
leg.text(0.25, 0.92 - 4 * 0.12, "r = 0.7", va="center", transform=leg.transAxes, fontsize=10)
leg.text(0.05, 0.02, "Points: mean of 500 random splits\nWhiskers: 2.5th to 97.5th percentile\nLines: fitted r = T / (T + k)",
         transform=leg.transAxes, fontsize=8.5, color=INK2, va="bottom")
fig.suptitle("Figure 1. Reliability grows with minutes, but at very different rates by metric and position",
             x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig("figures/fig1_reliability_curves.png", facecolor="white")

# ---------------- Figure 2 ----------------
order = ["np_shots", "xg_chain", "key_passes", "npxg", "xg_buildup", "xa",
         "npxg_per_shot", "np_goals", "assists", "finishing"]
CAP, SEASON, BLUE = 20000, 3420, "#1b64be"
fig, axes = plt.subplots(1, 5, figsize=(12, 4.8), dpi=200, sharey=True)
for ax, grp in zip(axes, GROUPS):
    d = K[K.group == grp].set_index("metric").loc[order]
    y = np.arange(len(order))[::-1]
    for yi, (met, r) in zip(y, d.iterrows()):
        t70 = r["T70"] if np.isfinite(r["T70"]) else np.inf
        lo, hi = r["T70_lo"], min(r["T70_hi"], CAP)
        if t70 > CAP:
            ax.text(CAP * 0.95, yi, "not reached →", ha="right", va="center", fontsize=7.5, color=INK2)
            continue
        ax.hlines(yi, lo, hi, color="#9dc8f7", lw=2.2)
        if r["T70_hi"] > CAP:
            ax.annotate("", xy=(CAP, yi), xytext=(CAP * 0.7, yi), arrowprops=dict(arrowstyle="->", color="#9dc8f7", lw=1.5))
        ax.scatter([t70], [yi], s=30, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
    ax.axvline(SEASON, color="#999999", lw=0.9, ls=(0, (4, 3)))
    ax.set_xscale("log"); ax.set_xlim(400, CAP * 1.15); ax.set_ylim(-0.7, len(order) - 0.4)
    ax.set_xticks([500, 1000, 3420, 10000]); ax.set_xticklabels(["500", "1,000", "3,420", "10,000"])
    ax.set_title(GNAME[grp], loc="left", fontsize=10, color=INK)
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS); ax.tick_params(axis="y", length=0)
axes[0].set_yticks(np.arange(len(order))[::-1]); axes[0].set_yticklabels([MNAME[m] for m in order])
axes[2].set_xlabel("Minutes of data needed for r = 0.7 (log scale; dashed line = one full season, 3,420 min)")
fig.suptitle("Figure 2. Minutes needed before a per-90 metric reaches r = 0.7 (point and 95% bootstrap CI)",
             x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("figures/fig2_minutes_to_07.png", facecolor="white")
print("saved")
