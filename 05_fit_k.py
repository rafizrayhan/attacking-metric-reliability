"""
Step 5: Stabilisation constants (k), minutes needed for r = 0.5 and r = 0.7, bootstrap CIs,
and a fixed-cohort sensitivity check.

Model:  r(T) = T / (T + k)          (Spearman-Brown form; k = minutes at which r = 0.5)
        T_r* = k * r* / (1 - r*)    (T_0.7 = 2.33 k)

Point estimate: k fitted to the 500-split mean r from Step 4.
95% CI: 1,000 bootstrap replicates; each resamples player-seasons (with replacement)
within position group, draws a fresh random split, recomputes r at every T and refits k.

Input : data/clean/player_match.csv, results/split_half_summary.csv
Output: results/k_estimates.csv, results/k_bootstrap.csv, results/k_fixed_cohort.csv,
        tables/table2_stabilisation.csv

Run:  python 05_fit_k.py   (about 3 to 6 minutes)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

SEED = 20261130
N_BOOT = 1000
N_COHORT_SPLITS = 300
THRESHOLDS = [270, 450, 630, 900, 1350]
COHORT_THRESHOLDS = [270, 450, 630, 900]
COHORT_MIN_MINUTES = 2 * 900 + 90
SEASON_MINUTES = 3420  # 38 x 90: anything above this needs more than one full season per half
GROUPS = ["FW", "AM/W", "CM", "FB", "CB"]
COUNTS = ["np_shots", "npxg", "np_goals", "key_passes", "xa", "assists", "xg_chain", "xg_buildup"]
METRICS = ["np_shots", "npxg", "npxg_per_shot", "np_goals", "finishing",
           "key_passes", "xa", "assists", "xg_chain", "xg_buildup"]

CLEAN, RESULTS, TABLES = Path("data/clean"), Path("results"), Path("tables")
TABLES.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def fit_k(T, r):
    """Least-squares fit of r = T/(T+k) for k > 0. Returns k (np.inf if r never rises above 0)."""
    T, r = np.asarray(T, float), np.asarray(r, float)
    ok = ~np.isnan(r)
    T, r = T[ok], r[ok]
    if len(T) < 2 or np.nanmax(r) <= 0.02:
        return np.inf
    loss = lambda logk: np.sum((r - T / (T + np.exp(logk))) ** 2)
    res = minimize_scalar(loss, bounds=(np.log(10), np.log(1e7)), method="bounded")
    return float(np.exp(res.x))


def t_at(k, target):
    return k * target / (1 - target)


# ---------------------------------------------------------------------------
# One random split for all eligible player-seasons at threshold T
# ---------------------------------------------------------------------------
def prepare(pm, eligible):
    d = pm[pm["ps_id"].isin(eligible)].reset_index(drop=True)
    codes, idx = np.unique(d["ps_id"].to_numpy(), return_inverse=True)
    return {"codes": codes, "idx": idx, "mins": d["minutes"].to_numpy(float),
            "vals": {c: d[c].to_numpy(float) for c in COUNTS}}


def split_metrics(prep, T, rng):
    idx, mins, n = prep["idx"], prep["mins"], len(prep["codes"])
    order = np.lexsort((rng.random(len(idx)), idx))
    g, m = idx[order], mins[order]
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    cum = np.cumsum(m)
    c_start = cum - np.repeat(cum[starts] - m[starts], np.diff(np.r_[starts, len(g)])) - m
    in_a = c_start < T
    a_tot = np.bincount(g, weights=m * in_a, minlength=n)
    in_b = (c_start >= a_tot[g]) & (c_start < a_tot[g] + T)
    b_tot = np.bincount(g, weights=m * in_b, minlength=n)
    out = {}
    for half, mask, tot in (("a", in_a, a_tot), ("b", in_b, b_tot)):
        s = {c: np.bincount(g, weights=prep["vals"][c][order] * mask, minlength=n) for c in COUNTS}
        met = {c: s[c] / tot * 90 for c in COUNTS}
        sh = s["np_shots"]
        met["npxg_per_shot"] = np.where(sh > 0, s["npxg"] / np.where(sh > 0, sh, 1), np.nan)
        met["finishing"] = (s["np_goals"] - s["npxg"]) / tot * 90
        out[half] = met
    return out


def corr(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 10 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def main():
    rng = np.random.default_rng(SEED)
    pm = pd.read_csv(CLEAN / "player_match.csv")
    pm["ps_id"] = pm.groupby(["season", "player_id", "team_id"]).ngroup()
    ps_min = pm.groupby("ps_id")["minutes"].sum()
    ps_group = pm.groupby("ps_id")["pos_group"].first()

    # ---------------- point estimates from Step 4 ----------------
    summ = pd.read_csv(RESULTS / "split_half_summary.csv")
    rows = []
    for grp in GROUPS:
        for met in METRICS:
            d = summ[(summ.group == grp) & (summ.metric == met)].sort_values("T")
            k = fit_k(d["T"], d["r_mean"])
            pred = d["T"] / (d["T"] + k) if np.isfinite(k) else 0 * d["T"]
            rmse = float(np.sqrt(np.mean((d["r_mean"] - pred) ** 2)))
            rows.append((grp, met, k, t_at(k, 0.5), t_at(k, 0.7), rmse))
    est = pd.DataFrame(rows, columns=["group", "metric", "k", "T50", "T70", "fit_rmse"])

    # ---------------- bootstrap ----------------
    preps = {T: prepare(pm, ps_min.index[ps_min >= 2 * T + 90]) for T in THRESHOLDS}
    base = ps_min.index[ps_min >= 2 * THRESHOLDS[0] + 90]  # resampling frame
    boot = []
    for b in range(N_BOOT):
        draw = {grp: rng.choice(base[ps_group.loc[base].to_numpy() == grp],
                                size=int((ps_group.loc[base] == grp).sum()), replace=True)
                for grp in GROUPS}
        r_tab = {}
        for T, prep in preps.items():
            halves = split_metrics(prep, T, rng)
            pos = pd.Series(np.arange(len(prep["codes"])), index=prep["codes"])
            for grp in GROUPS:
                sel = pos.reindex(draw[grp]).dropna().astype(int).to_numpy()
                for met in METRICS:
                    r_tab[(grp, met, T)] = corr(halves["a"][met][sel], halves["b"][met][sel])
        for grp in GROUPS:
            for met in METRICS:
                rs = [r_tab[(grp, met, T)] for T in THRESHOLDS]
                boot.append((b, grp, met, fit_k(THRESHOLDS, rs)))
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT}")
    boot = pd.DataFrame(boot, columns=["boot", "group", "metric", "k"])
    boot.to_csv(RESULTS / "k_bootstrap.csv", index=False)

    ci = (boot.replace(np.inf, 1e7).groupby(["group", "metric"])["k"]
          .quantile([0.025, 0.975]).unstack().rename(columns={0.025: "k_lo", 0.975: "k_hi"})
          .reset_index())
    est = est.merge(ci, on=["group", "metric"])
    for lab, tgt in (("T50", 0.5), ("T70", 0.7)):
        est[f"{lab}_lo"] = t_at(est["k_lo"], tgt)
        est[f"{lab}_hi"] = t_at(est["k_hi"], tgt)
    est.to_csv(RESULTS / "k_estimates.csv", index=False)

    # ---------------- fixed-cohort sensitivity ----------------
    cohort = ps_min.index[ps_min >= COHORT_MIN_MINUTES]
    prep_c = prepare(pm, cohort)
    grp_c = ps_group.loc[prep_c["codes"]].to_numpy()
    acc = {}
    for _ in range(N_COHORT_SPLITS):
        for T in COHORT_THRESHOLDS:
            h = split_metrics(prep_c, T, rng)
            for grp in GROUPS:
                sel = grp_c == grp
                for met in METRICS:
                    acc.setdefault((grp, met, T), []).append(corr(h["a"][met][sel], h["b"][met][sel]))
    coh = []
    for grp in GROUPS:
        for met in METRICS:
            rs = [np.nanmean(acc[(grp, met, T)]) for T in COHORT_THRESHOLDS]
            coh.append((grp, met, int((grp_c == grp).sum()), *np.round(rs, 3),
                        fit_k(COHORT_THRESHOLDS, rs)))
    coh = pd.DataFrame(coh, columns=["group", "metric", "n_cohort"]
                       + [f"r_{T}" for T in COHORT_THRESHOLDS] + ["k_cohort"])
    coh.to_csv(RESULTS / "k_fixed_cohort.csv", index=False)

    # ---------------- Table 2 ----------------
    CAP = 20000  # beyond this the metric is effectively unreliable at any realistic sample

    def fmt(v, lo, hi):
        if not np.isfinite(v) or v > CAP:
            return "> 20,000 (not reached)"
        hi_txt = f"{hi:,.0f}" if hi <= CAP else "> 20,000"
        return f"{v:,.0f} ({lo:,.0f} to {hi_txt})" + (" *" if v > SEASON_MINUTES else "")

    t2 = est.copy()
    t2["k (95% CI)"] = [fmt(v, lo, hi) for v, lo, hi in zip(t2.k, t2.k_lo, t2.k_hi)]
    t2["Minutes for r = 0.7 (95% CI)"] = [fmt(v, lo, hi) for v, lo, hi in zip(t2.T70, t2.T70_lo, t2.T70_hi)]
    t2 = t2[["group", "metric", "k (95% CI)", "Minutes for r = 0.7 (95% CI)", "fit_rmse"]]
    t2.to_csv(TABLES / "table2_stabilisation.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nTABLE 2  (* = more than one full season, 3,420 min)")
    print(t2.round(3).to_string(index=False))
    cmp = est[["group", "metric", "k"]].merge(coh[["group", "metric", "n_cohort", "k_cohort"]])
    cmp["ratio"] = cmp["k_cohort"] / cmp["k"]
    cmp.to_csv(RESULTS / "k_fixed_cohort_comparison.csv", index=False)
    show = cmp.copy()
    show[["k", "k_cohort"]] = show[["k", "k_cohort"]].round(0)
    show["ratio"] = show["ratio"].round(2)
    print("\nFIXED-COHORT CHECK (same players at every T up to 900; ratio near 1 = robust)")
    print(show.to_string(index=False))
    fin = show[np.isfinite(show["k"]) & (show["k"] <= CAP)]
    print(f"\nRatio across metrics with k <= 20,000: median {fin['ratio'].median():.2f}, "
          f"range {fin['ratio'].min():.2f} to {fin['ratio'].max():.2f}")


if __name__ == "__main__":
    main()
