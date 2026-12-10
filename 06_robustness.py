"""
Step 6: Robustness checks on the stabilisation constant k.

  A. Model-based cross-check: one-way random-effects variance decomposition
     (DerSimonian-Laird method of moments with exposure weighting). No splitting at all.
       within-player variance per 90:  sigma2_w  (match-level, variance proportional to minutes)
       between-player true variance:   tau2
       k = 90 * sigma2_w / tau2   (minutes at which reliability = 0.5)
  B. Spearman instead of Pearson (refit k on Step 4's Spearman means).
  C. Cameos under 15 minutes removed.
  D. Chronological split: first T minutes of the season vs the next T minutes (date order).
  E. Era: 2014/15 to 2018/19 vs 2019/20 to 2023/24.

Input : data/clean/player_match.csv, results/split_half_summary.csv, results/k_estimates.csv
Output: results/robustness_k.csv, tables/tableS2_robustness.csv

Run:  python 06_robustness.py   (about 2 to 4 minutes)
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("fitk", "05_fit_k.py")
fitk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fitk)
fit_k, prepare, split_metrics, corr = fitk.fit_k, fitk.prepare, fitk.split_metrics, fitk.corr
GROUPS, METRICS, THRESHOLDS, COUNTS = fitk.GROUPS, fitk.METRICS, fitk.THRESHOLDS, fitk.COUNTS

SEED = 20261201
N_SPLITS = 200
N_BOOT_ICC = 500
CAP = 20000
RESULTS, TABLES = Path("results"), Path("tables")


# ---------------------------------------------------------------------------
# A. Random-effects (method of moments) estimate of k
# ---------------------------------------------------------------------------
def icc_player_stats(d: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per player-season sufficient statistics for the random-effects estimate."""
    n = d["minutes"].to_numpy(float) / 90.0
    x = ((d["np_goals"] - d["npxg"]) if metric == "finishing" else d[metric]).to_numpy(float)
    codes, idx = np.unique(d["ps_id"].to_numpy(), return_inverse=True)
    n_i = np.bincount(idx, weights=n)
    x_i = np.bincount(idx, weights=x)
    y_i = x_i / n_i
    s_i = np.bincount(idx, weights=(x - y_i[idx] * n) ** 2 / n)  # exposure-scaled residual SS
    j_i = np.bincount(idx)
    return pd.DataFrame({"n": n_i, "y": y_i, "s": s_i, "df": j_i - 1})


def icc_k(st: pd.DataFrame) -> float:
    sigma2_w = st["s"].sum() / st["df"].sum()
    w = st["n"].to_numpy() / sigma2_w
    y = st["y"].to_numpy()
    ybar = np.sum(w * y) / w.sum()
    q = np.sum(w * (y - ybar) ** 2)
    tau2 = max(0.0, (q - (len(y) - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    return np.inf if tau2 == 0 else 90 * sigma2_w / tau2


def split_half_k(pm, ps_min, ps_group, rng, n_splits=N_SPLITS, chronological=False):
    """Repeat the Step 4/5 split-half estimate of k on a given player-match table."""
    r = {}
    for T in THRESHOLDS:
        eligible = ps_min.index[ps_min >= 2 * T + 90]
        prep = prepare(pm, eligible)
        grp = ps_group.loc[prep["codes"]].to_numpy()
        reps = 1 if chronological else n_splits
        for _ in range(reps):
            if chronological:
                order_rng = _ChronoRNG(pm, prep)
                h = split_metrics(prep, T, order_rng)
            else:
                h = split_metrics(prep, T, rng)
            for g in GROUPS:
                sel = grp == g
                if sel.sum() < 30:
                    continue
                for met in METRICS:
                    r.setdefault((g, met, T), []).append(corr(h["a"][met][sel], h["b"][met][sel]))
    out = {}
    for g in GROUPS:
        for met in METRICS:
            Ts = [T for T in THRESHOLDS if (g, met, T) in r]
            rs = [np.nanmean(r[(g, met, T)]) for T in Ts]
            out[(g, met)] = fit_k(Ts, rs)
    return out


class _ChronoRNG:
    """Stand-in for rng.random() so split_metrics orders matches by date instead of at random."""
    def __init__(self, pm, prep):
        d = pm[pm["ps_id"].isin(prep["codes"])].reset_index(drop=True)
        self.keys = pd.to_datetime(d["date"]).rank(method="first").to_numpy()

    def random(self, n):
        return self.keys


def main():
    rng = np.random.default_rng(SEED)
    pm = pd.read_csv(fitk.CLEAN / "player_match.csv")
    pm["ps_id"] = pm.groupby(["season", "player_id", "team_id"]).ngroup()

    def frame(d):
        return d.groupby("ps_id")["minutes"].sum(), d.groupby("ps_id")["pos_group"].first()

    ps_min, ps_group = frame(pm)
    base = pd.read_csv(RESULTS / "k_estimates.csv")[["group", "metric", "k"]]
    rows = []

    # A. ICC (players eligible at the lowest threshold, i.e. >= 630 min), with bootstrap CI
    # A1 uses every appearance; A2 drops appearances under 45 minutes, because the model assumes
    # variance proportional to minutes, which short substitute appearances violate.
    for label, min_app in (("A1. Random-effects ICC, all appearances", 1),
                           ("A2. Random-effects ICC, appearances >= 45 min", 45)):
        d_a = pm[pm["minutes"] >= min_app]
        m_a = d_a.groupby("ps_id")["minutes"].sum()
        d_el = d_a[d_a["ps_id"].isin(m_a.index[m_a >= 2 * THRESHOLDS[0] + 90])]
        for g in GROUPS:
            dg = d_el[d_el["pos_group"] == g]
            for met in [m for m in METRICS if m != "npxg_per_shot"]:
                st = icc_player_stats(dg, met)
                k_hat = icc_k(st)
                bk = [icc_k(st.iloc[rng.integers(0, len(st), len(st))]) for _ in range(N_BOOT_ICC)]
                lo, hi = np.nanpercentile(np.where(np.isfinite(bk), bk, 1e7), [2.5, 97.5])
                rows.append((label, g, met, k_hat, lo, hi))
        print(f"  ICC done: {g}")

    # B. Spearman
    s = pd.read_csv(RESULTS / "split_half_summary.csv")
    for g in GROUPS:
        for met in METRICS:
            d = s[(s.group == g) & (s.metric == met)].sort_values("T")
            rows.append(("B. Spearman correlation", g, met, fit_k(d["T"], d["rs_mean"]), np.nan, np.nan))

    # C. Cameos removed
    pm_c = pm[pm["minutes"] >= 15].copy()
    mc, gc = frame(pm_c)
    for (g, met), k in split_half_k(pm_c, mc, gc, rng).items():
        rows.append(("C. Cameos < 15 min removed", g, met, k, np.nan, np.nan))
    print("  cameo check done")

    # D. Chronological split
    for (g, met), k in split_half_k(pm, ps_min, ps_group, rng, chronological=True).items():
        rows.append(("D. Chronological split", g, met, k, np.nan, np.nan))
    print("  chronological check done")

    # E. Eras
    for label, seasons in (("E1. 2014/15 to 2018/19", range(2014, 2019)),
                           ("E2. 2019/20 to 2023/24", range(2019, 2024))):
        pe = pm[pm["season"].isin(seasons)].copy()
        me, ge = frame(pe)
        for (g, met), k in split_half_k(pe, me, ge, rng).items():
            rows.append((label, g, met, k, np.nan, np.nan))
        print(f"  {label} done")

    rob = pd.DataFrame(rows, columns=["check", "group", "metric", "k_check", "lo", "hi"])
    rob = rob.merge(base, on=["group", "metric"])
    rob["ratio"] = rob["k_check"] / rob["k"]
    rob.to_csv(RESULTS / "robustness_k.csv", index=False)

    # Summary: ratio of check k to main k, for metrics where main k <= 20,000
    ok = rob[(rob["k"] <= CAP) & np.isfinite(rob["k_check"])]
    summ = ok.groupby("check")["ratio"].describe(percentiles=[0.25, 0.5, 0.75])[
        ["count", "25%", "50%", "75%", "min", "max"]].round(2)
    agree = (ok.assign(both_fast=(ok["k"] <= 1500) == (ok["k_check"] <= 1500))
             .groupby("check")["both_fast"].mean().round(2).rename("same side of 1,500 min"))
    summ = summ.join(agree)
    summ.to_csv(TABLES / "tableS2_robustness.csv")

    pd.set_option("display.width", 200)
    print("\nRatio of k under each check to the main k (metrics with main k <= 20,000)")
    print(summ.to_string())

    icc = rob[rob["check"].str.startswith("A2")].copy()
    icc["T70_main"] = icc["k"] * 7 / 3
    icc["T70_icc"] = icc["k_check"] * 7 / 3
    show = icc.pivot(index="metric", columns="group", values="ratio").reindex(columns=GROUPS).round(2)
    print("\nA2. ICC k (appearances >= 45 min) / split-half k, by metric and position")
    print(show.to_string())


if __name__ == "__main__":
    main()
