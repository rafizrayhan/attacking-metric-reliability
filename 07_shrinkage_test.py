"""
Step 7: Out-of-sample test of reliability-based shrinkage.

  For every consecutive season pair (s-1 -> s), s = 2015/16 ... 2023/24:
  1. Estimate k per position and metric from all seasons EXCEPT the target season s
     (split-half, 200 splits), so the outcome season never informs k.
  2. For players in season s-1, compute raw per-90 and the shrunk value
         shrunk = position mean + T / (T + k) * (raw - position mean),  T = minutes in s-1,
     where the position mean is the minutes-weighted mean in season s-1.
  3. Predict each player's season-s per-90 (players with >= 900 min in season s).
  4. Compare absolute errors: raw vs shrunk vs position mean, by minutes in s-1.
     Cluster bootstrap over players (a player can appear in several pairs) gives a 95% CI
     for the % change in MAE.

Input : data/clean/player_match.csv
Output: results/k_train.csv, results/shrinkage_predictions.csv, tables/table3_shrinkage.csv,
        figures/fig3_shrinkage.png

Run:  python 07_shrinkage_test.py   (about 1 to 2 minutes)
"""

import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

spec = importlib.util.spec_from_file_location("fitk", "05_fit_k.py")
fitk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fitk)
GROUPS, METRICS, THRESHOLDS = fitk.GROUPS, fitk.METRICS, fitk.THRESHOLDS

SEED = 20261202
N_SPLITS = 200
N_BOOT = 2000
SEASONS = range(2014, 2024)
TARGETS = range(2015, 2024)      # target seasons 2015/16 to 2023/24
N_SPLITS_TRAIN = 100
MIN_TARGET_MINUTES = 900
MIN_SOURCE_MINUTES = 90
BUCKETS = [(90, 450, "90-449"), (450, 900, "450-899"), (900, 1800, "900-1,799"), (1800, 4000, "1,800+")]
MNAME = {"np_shots": "NP shots", "npxg": "npxG", "npxg_per_shot": "npxG per shot",
         "np_goals": "NP goals", "finishing": "NPG minus npxG", "key_passes": "Key passes",
         "xa": "xA", "assists": "Assists", "xg_chain": "xGChain", "xg_buildup": "xGBuildup"}
RESULTS, TABLES, FIGS = Path("results"), Path("tables"), Path("figures")


for _d in (RESULTS, TABLES, FIGS):
    _d.mkdir(exist_ok=True)


def season_rates(pm: pd.DataFrame, season: int) -> pd.DataFrame:
    """One row per player for a season (club spells summed), with the 10 metrics."""
    d = pm[pm["season"] == season]
    cols = ["np_shots", "npxg", "np_goals", "key_passes", "xa", "assists", "xg_chain",
            "xg_buildup", "minutes"]
    s = d.groupby("player_id")[cols].sum()
    main_pos = (d.groupby(["player_id", "pos_group"])["minutes"].sum()
                .reset_index().sort_values("minutes").groupby("player_id").tail(1)
                .set_index("player_id")["pos_group"])
    out = pd.DataFrame(index=s.index)
    out["minutes"] = s["minutes"]
    out["pos_group"] = main_pos
    for c in cols[:-1]:
        out[c] = s[c] / s["minutes"] * 90
    out["npxg_per_shot"] = np.where(s["np_shots"] > 0, s["npxg"] / s["np_shots"].replace(0, 1), np.nan)
    out["finishing"] = (s["np_goals"] - s["npxg"]) / s["minutes"] * 90
    return out


def train_k(pm, rng, exclude):
    tr = pm[pm["season"] != exclude].copy()
    ps_min = tr.groupby("ps_id")["minutes"].sum()
    ps_grp = tr.groupby("ps_id")["pos_group"].first()
    acc = {}
    for T in THRESHOLDS:
        prep = fitk.prepare(tr, ps_min.index[ps_min >= 2 * T + 90])
        grp = ps_grp.loc[prep["codes"]].to_numpy()
        for _ in range(N_SPLITS_TRAIN):
            h = fitk.split_metrics(prep, T, rng)
            for g in GROUPS:
                sel = grp == g
                if sel.sum() < 30:
                    continue
                for met in METRICS:
                    acc.setdefault((g, met, T), []).append(fitk.corr(h["a"][met][sel], h["b"][met][sel]))
    rows = []
    for g in GROUPS:
        for met in METRICS:
            Ts = [T for T in THRESHOLDS if (g, met, T) in acc]
            rows.append((g, met, fitk.fit_k(Ts, [np.nanmean(acc[(g, met, T)]) for T in Ts])))
    return pd.DataFrame(rows, columns=["group", "metric", "k_train"])


def main():
    rng = np.random.default_rng(SEED)
    pm = pd.read_csv(fitk.CLEAN / "player_match.csv")
    pm["ps_id"] = pm.groupby(["season", "player_id", "team_id"]).ngroup()

    preds, ks = [], []
    for tgt_season in TARGETS:
        kt = train_k(pm, rng, exclude=tgt_season)
        ks.append(kt.assign(target_season=tgt_season))
        src = season_rates(pm, tgt_season - 1)
        tgt = season_rates(pm, tgt_season)
        src = src[src["minutes"] >= MIN_SOURCE_MINUTES]
        tgt = tgt[tgt["minutes"] >= MIN_TARGET_MINUTES]
        both = src.join(tgt, lsuffix="_src", rsuffix="_tgt", how="inner")
        print(f"  target {tgt_season}/{str(tgt_season + 1)[-2:]}: {len(both)} players")
        for met in METRICS:
            for g in GROUPS:
                d = both[both["pos_group_src"] == g]
                s_g = src[src["pos_group"] == g]
                ok = s_g[met].notna()
                mean_g = np.average(s_g.loc[ok, met], weights=s_g.loc[ok, "minutes"])
                k = kt[(kt.group == g) & (kt.metric == met)]["k_train"].iloc[0]
                rel = d["minutes_src"] / (d["minutes_src"] + k) if np.isfinite(k) else 0 * d["minutes_src"]
                raw = d[f"{met}_src"]
                preds.append(pd.DataFrame({
                    "target_season": tgt_season, "player_id": d.index, "group": g, "metric": met,
                    "minutes_src": d["minutes_src"], "actual": d[f"{met}_tgt"], "raw": raw,
                    "shrunk": mean_g + rel * (raw - mean_g), "pos_mean": mean_g, "weight": rel}))
    pd.concat(ks).to_csv(RESULTS / "k_train.csv", index=False)
    P = pd.concat(preds, ignore_index=True).dropna(subset=["actual", "raw", "shrunk"])
    P["bucket"] = pd.cut(P["minutes_src"], [b[0] for b in BUCKETS] + [BUCKETS[-1][1]],
                         right=False, labels=[b[2] for b in BUCKETS])
    for m in ("raw", "shrunk", "pos_mean"):
        P[f"ae_{m}"] = (P[m] - P["actual"]).abs()
    P.to_csv(RESULTS / "shrinkage_predictions.csv", index=False)

    # Table 3: MAE raw vs shrunk, % change with paired bootstrap CI, by metric and bucket
    rows = []
    for met in METRICS:
        for b in [b[2] for b in BUCKETS] + ["All"]:
            d = P[P.metric == met] if b == "All" else P[(P.metric == met) & (P.bucket == b)]
            if len(d) < 20:
                continue
            ar, as_, am = d["ae_raw"].to_numpy(), d["ae_shrunk"].to_numpy(), d["ae_pos_mean"].to_numpy()
            cl = d.groupby("player_id")[["ae_raw", "ae_shrunk"]].sum().to_numpy()
            idx = rng.integers(0, len(cl), (N_BOOT, len(cl)))
            pct = 100 * (cl[idx, 1].sum(1) / cl[idx, 0].sum(1) - 1)
            rows.append((MNAME[met], b, len(d), ar.mean(), as_.mean(), am.mean(),
                         100 * (as_.mean() / ar.mean() - 1), *np.percentile(pct, [2.5, 97.5]),
                         (as_ < ar).mean()))
    t3 = pd.DataFrame(rows, columns=["metric", "minutes_prev", "n", "MAE_raw", "MAE_shrunk",
                                     "MAE_position_mean", "pct_chg", "ci_lo", "ci_hi",
                                     "share_players_improved"])
    t3.to_csv(TABLES / "table3_shrinkage.csv", index=False)

    pd.set_option("display.width", 200)
    show = t3.copy()
    show["% change in MAE (95% CI)"] = [f"{p:+.0f}% ({l:+.0f} to {h:+.0f})"
                                        for p, l, h in zip(show.pct_chg, show.ci_lo, show.ci_hi)]
    print("\nTABLE 3. Shrunk vs raw season s-1 per-90 as predictors of season s per-90 (negative = better)")
    print(show.pivot(index="metric", columns="minutes_prev", values="% change in MAE (95% CI)")
          [[b[2] for b in BUCKETS] + ["All"]].reindex([MNAME[m] for m in METRICS]).to_string())
    print("\nPlayers per bucket (npxG):", P[P.metric == "npxg"]["bucket"].value_counts().sort_index().to_dict())
    allrow = t3[t3.minutes_prev == "All"].set_index("metric")
    print("\nAll players: MAE raw / shrunk / position mean only")
    print(allrow[["n", "MAE_raw", "MAE_shrunk", "MAE_position_mean", "share_players_improved"]].round(3).to_string())

    # Figure 3
    INK, INK2, BLUE = "#191919", "#666666", "#1b64be"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    order = ["np_shots", "xg_chain", "key_passes", "npxg", "xg_buildup", "xa",
             "npxg_per_shot", "np_goals", "assists", "finishing"]
    fig, axes = plt.subplots(1, len(BUCKETS), figsize=(12, 4.6), dpi=200, sharey=True, sharex=True)
    for ax, (_, _, lab) in zip(axes, BUCKETS):
        d = t3[t3.minutes_prev == lab].set_index("metric").reindex([MNAME[m] for m in order])
        y = np.arange(len(order))[::-1]
        ax.axvline(0, color="#999999", lw=0.9)
        ax.hlines(y, d.ci_lo, d.ci_hi, color="#9dc8f7", lw=2.2)
        ax.scatter(d.pct_chg, y, s=30, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
        n = int(d["n"].median()) if d["n"].notna().any() else 0
        ax.set_title(f"{lab} min in previous season\n(n = {n:,} player-pairs)", loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(order))[::-1]); axes[0].set_yticklabels([MNAME[m] for m in order])
    fig.supxlabel("% change in mean absolute error, shrunk v raw (left of 0 = shrinkage predicts better)",
                  fontsize=9.5, color=INK2)
    fig.suptitle("Figure 3. Shrinking last season's per-90 values by their reliability improves next-season prediction, "
                 "most for low-minute players", x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(FIGS / "fig3_shrinkage.png", facecolor="white")


if __name__ == "__main__":
    main()
