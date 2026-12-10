"""
Step 4: Repeated random split-half reliability at fixed minute thresholds.

For each threshold T and each eligible player-season (season minutes >= 2T + 90):
  1. shuffle the player's matches,
  2. half A = matches taken in order until A reaches T minutes,
     half B = the next matches until B reaches T minutes (both halves are T to T+89 min),
  3. compute each metric in each half,
  4. correlate half A with half B across players within a position group.
Repeat 500 times; report the mean r and the 2.5th and 97.5th percentiles.

Input : data/clean/player_match.csv (Step 2)
Output: results/split_half_iterations.csv  (every iteration)
        results/split_half_summary.csv     (mean r and percentile band)

Run:  python 04_split_half.py   (about 1 to 3 minutes)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEED = 20261129
N_ITER = 500
THRESHOLDS = [270, 450, 630, 900, 1350]
MIN_PLAYERS = 30
GROUPS = ["FW", "AM/W", "CM", "FB", "CB"]

COUNTS = ["np_shots", "npxg", "np_goals", "key_passes", "xa", "assists", "xg_chain", "xg_buildup"]
METRICS = ["np_shots", "npxg", "npxg_per_shot", "np_goals", "finishing",
           "key_passes", "xa", "assists", "xg_chain", "xg_buildup"]

CLEAN = Path("data/clean")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)


def metric_values(sums: dict, minutes: np.ndarray) -> dict:
    """Turn summed counts in one half into the 10 metrics."""
    out = {c: sums[c] / minutes * 90 for c in COUNTS}
    shots = sums["np_shots"]
    out["npxg_per_shot"] = np.where(shots > 0, sums["npxg"] / np.where(shots > 0, shots, 1), np.nan)
    out["finishing"] = (sums["np_goals"] - sums["npxg"]) / minutes * 90
    return out


def corr(a: np.ndarray, b: np.ndarray, spearman: bool = False) -> tuple[float, int]:
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < MIN_PLAYERS or a.std() == 0 or b.std() == 0:
        return np.nan, len(a)
    if spearman:
        a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]), len(a)


def main():
    pm = pd.read_csv(CLEAN / "player_match.csv")
    pm["ps_id"] = pm.groupby(["season", "player_id", "team_id"]).ngroup()
    ps_min = pm.groupby("ps_id")["minutes"].sum()
    ps_group = pm.groupby("ps_id")["pos_group"].first()

    rng = np.random.default_rng(SEED)
    records = []

    for T in THRESHOLDS:
        eligible = ps_min.index[ps_min >= 2 * T + 90]
        d = pm[pm["ps_id"].isin(eligible)].reset_index(drop=True)
        ps_codes, ps_idx = np.unique(d["ps_id"].to_numpy(), return_inverse=True)
        n_ps = len(ps_codes)
        groups_of_ps = ps_group.loc[ps_codes].to_numpy()
        mins = d["minutes"].to_numpy(dtype=float)
        vals = {c: d[c].to_numpy(dtype=float) for c in COUNTS}
        print(f"T = {T:>4} min: {n_ps} eligible player-seasons "
              + ", ".join(f"{g} {int((groups_of_ps == g).sum())}" for g in GROUPS))

        for it in range(N_ITER):
            order = np.lexsort((rng.random(len(d)), ps_idx))  # shuffle within player-season
            g = ps_idx[order]
            m = mins[order]
            starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
            cum = np.cumsum(m)
            cum_in = cum - np.repeat(cum[starts] - m[starts], np.diff(np.r_[starts, len(g)]))
            c_start = cum_in - m

            in_a = c_start < T
            a_tot = np.bincount(g, weights=m * in_a, minlength=n_ps)
            in_b = (c_start >= a_tot[g]) & (c_start < a_tot[g] + T)
            b_tot = np.bincount(g, weights=m * in_b, minlength=n_ps)

            sums_a = {c: np.bincount(g, weights=vals[c][order] * in_a, minlength=n_ps) for c in COUNTS}
            sums_b = {c: np.bincount(g, weights=vals[c][order] * in_b, minlength=n_ps) for c in COUNTS}
            met_a, met_b = metric_values(sums_a, a_tot), metric_values(sums_b, b_tot)

            for grp in GROUPS + ["All outfield"]:
                sel = np.ones(n_ps, bool) if grp == "All outfield" else groups_of_ps == grp
                for met in METRICS:
                    r, n = corr(met_a[met][sel], met_b[met][sel])
                    rs, _ = corr(met_a[met][sel], met_b[met][sel], spearman=True)
                    records.append((T, it, grp, met, r, rs, n))

    it_df = pd.DataFrame(records, columns=["T", "iter", "group", "metric", "r", "r_spearman", "n"])
    it_df.to_csv(RESULTS / "split_half_iterations.csv", index=False)

    summary = (it_df.groupby(["group", "metric", "T"])
               .agg(r_mean=("r", "mean"), r_lo=("r", lambda x: x.quantile(0.025)),
                    r_hi=("r", lambda x: x.quantile(0.975)),
                    rs_mean=("r_spearman", "mean"), n=("n", "median"))
               .reset_index())
    summary.to_csv(RESULTS / "split_half_summary.csv", index=False)

    show = summary.pivot_table(index=["group", "metric"], columns="T", values="r_mean").round(2)
    show = show.reindex(pd.MultiIndex.from_product([GROUPS + ["All outfield"], METRICS]))
    pd.set_option("display.width", 160)
    print("\nMean split-half r by group, metric and minutes per half (T):")
    print(show.to_string())


if __name__ == "__main__":
    main()
