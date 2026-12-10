"""
Step 8: How much of the reliability comes from team context?

Both halves of a player-season are played for the same team, so a stable team effect
(attacking strength, style) can make a metric look reliable even if it says little about
the player. This step repeats the split-half analysis using the PARTIAL correlation between
half A and half B, controlling for the team's own level of the same metric:

    team context = team-season total of the metric MINUS the player's own contribution,
                   per match (leave-one-out, so the player's output never enters it)

    r_AB.C = (r_AB - r_AC * r_BC) / sqrt((1 - r_AC^2) * (1 - r_BC^2))

The team-adjusted k is a conservative bound: it also removes real differences between
players that are correlated with team strength (good players tend to join good teams).
The player-skill component lies between the adjusted and unadjusted estimates.

Input : data/clean/player_match.csv, results/k_estimates.csv
Output: results/team_adjusted_k.csv, tables/tableS3_team_adjustment.csv

Run:  python 08_team_adjustment.py   (about 1 to 2 minutes)
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("fitk", "05_fit_k.py")
fitk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fitk)
GROUPS, METRICS, THRESHOLDS, COUNTS = fitk.GROUPS, fitk.METRICS, fitk.THRESHOLDS, fitk.COUNTS

SEED = 20261203
N_SPLITS = 200
CAP, SEASON = 20000, 3420
RESULTS, TABLES = Path("results"), Path("tables")
MNAME = {"np_shots": "NP shots", "npxg": "npxG", "npxg_per_shot": "npxG per shot",
         "np_goals": "NP goals", "finishing": "NPG minus npxG", "key_passes": "Key passes",
         "xa": "xA", "assists": "Assists", "xg_chain": "xGChain", "xg_buildup": "xGBuildup"}


def team_context(pm: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-out team level of every metric, per player-season (indexed by ps_id)."""
    team = pm.groupby(["season", "team_id"])[COUNTS].sum()
    n_matches = pm.groupby(["season", "team_id"])["match_id"].nunique()
    own = pm.groupby("ps_id")[COUNTS].sum()
    keys = pm.groupby("ps_id")[["season", "team_id"]].first()
    t = team.loc[list(zip(keys["season"], keys["team_id"]))].to_numpy() - own.to_numpy()
    t = pd.DataFrame(t, index=own.index, columns=COUNTS)
    n = n_matches.loc[list(zip(keys["season"], keys["team_id"]))].to_numpy()
    ctx = t.div(n, axis=0)
    ctx["npxg_per_shot"] = t["npxg"] / t["np_shots"]
    ctx["finishing"] = (t["np_goals"] - t["npxg"]) / n
    return ctx[METRICS]


def partial_r(a, b, c):
    ok = ~(np.isnan(a) | np.isnan(b) | np.isnan(c))
    a, b, c = a[ok], b[ok], c[ok]
    if len(a) < 30 or min(a.std(), b.std(), c.std()) == 0:
        return np.nan, np.nan
    r = np.corrcoef(np.vstack([a, b, c]))
    rab, rac, rbc = r[0, 1], r[0, 2], r[1, 2]
    denom = np.sqrt((1 - rac ** 2) * (1 - rbc ** 2))
    return rab, (rab - rac * rbc) / denom


def main():
    rng = np.random.default_rng(SEED)
    pm = pd.read_csv(fitk.CLEAN / "player_match.csv")
    pm["ps_id"] = pm.groupby(["season", "player_id", "team_id"]).ngroup()
    ps_min = pm.groupby("ps_id")["minutes"].sum()
    ps_grp = pm.groupby("ps_id")["pos_group"].first()
    ctx = team_context(pm)

    acc_raw, acc_adj, team_r2 = {}, {}, {}
    for T in THRESHOLDS:
        prep = fitk.prepare(pm, ps_min.index[ps_min >= 2 * T + 90])
        grp = ps_grp.loc[prep["codes"]].to_numpy()
        c_all = ctx.loc[prep["codes"]]
        for _ in range(N_SPLITS):
            h = fitk.split_metrics(prep, T, rng)
            for g in GROUPS:
                sel = grp == g
                for met in METRICS:
                    a, b, c = h["a"][met][sel], h["b"][met][sel], c_all[met].to_numpy()[sel]
                    r_raw, r_adj = partial_r(a, b, c)
                    acc_raw.setdefault((g, met, T), []).append(r_raw)
                    acc_adj.setdefault((g, met, T), []).append(r_adj)
                    if T == 900:
                        ok = ~(np.isnan(a) | np.isnan(c))
                        team_r2.setdefault((g, met), []).append(np.corrcoef(a[ok], c[ok])[0, 1] ** 2)

    base = pd.read_csv(RESULTS / "k_estimates.csv").set_index(["group", "metric"])
    rows = []
    for g in GROUPS:
        for met in METRICS:
            r_raw = [np.nanmean(acc_raw[(g, met, T)]) for T in THRESHOLDS]
            r_adj = [np.nanmean(acc_adj[(g, met, T)]) for T in THRESHOLDS]
            k_adj = fitk.fit_k(THRESHOLDS, r_adj)
            rows.append((g, met, base.loc[(g, met), "k"], k_adj, r_raw[3], r_adj[3],
                         np.nanmean(team_r2[(g, met)])))
    res = pd.DataFrame(rows, columns=["group", "metric", "k", "k_team_adj", "r900", "r900_team_adj",
                                      "team_r2_900"])
    res["T70"] = res["k"] * 7 / 3
    res["T70_team_adj"] = res["k_team_adj"] * 7 / 3
    res["k_ratio"] = res["k_team_adj"] / res["k"]
    res.to_csv(RESULTS / "team_adjusted_k.csv", index=False)

    def fmt(v):
        return "not reached" if (not np.isfinite(v) or v > CAP) else f"{v:,.0f}" + (" *" if v > SEASON else "")

    t = res.copy()
    t["metric"] = t["metric"].map(MNAME)
    t["Minutes for r = 0.7"] = t["T70"].map(fmt)
    t["Team-adjusted"] = t["T70_team_adj"].map(fmt)
    t["r at 900 (raw -> adjusted)"] = [f"{a:.2f} -> {b:.2f}" for a, b in zip(t.r900, t.r900_team_adj)]
    t["Team context R2 at 900"] = t["team_r2_900"].round(2)
    out = t[["group", "metric", "Minutes for r = 0.7", "Team-adjusted", "r at 900 (raw -> adjusted)",
             "Team context R2 at 900"]]
    out.to_csv(TABLES / "tableS3_team_adjustment.csv", index=False)

    pd.set_option("display.width", 200)
    print("TABLE S3. Team adjustment (* = more than one full season)")
    print(out.to_string(index=False))
    fin = res[(res["k"] <= CAP) & np.isfinite(res["k_team_adj"])]
    print("\nk_team_adj / k  (metrics with main k <= 20,000), by group:")
    print(fin.groupby("group")["k_ratio"].describe()[["count", "min", "50%", "max"]]
          .reindex(GROUPS).round(2).to_string())
    print("\nby metric:")
    print(fin.assign(metric=fin["metric"].map(MNAME)).groupby("metric")["k_ratio"].median()
          .round(2).sort_values().to_string())


if __name__ == "__main__":
    main()
