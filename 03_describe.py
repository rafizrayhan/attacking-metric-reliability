"""
Step 3: Descriptive statistics (Table 1 and supplementary season table).

Input : data/clean/player_match.csv, data/clean/player_season.csv  (from Step 2)
Output: tables/table1_by_position.csv, tables/table1_metrics_per90.csv,
        tables/tableS1_by_season.csv

Run:  python 03_describe.py   (or %run 03_describe.py in Jupyter)
"""

from pathlib import Path

import pandas as pd

CLEAN = Path("data/clean")
TABLES = Path("tables")
TABLES.mkdir(exist_ok=True)

GROUP_ORDER = ["FW", "AM/W", "CM", "FB", "CB"]
GROUP_NAMES = {"FW": "Forwards", "AM/W": "Attacking mids and wingers",
               "CM": "Central midfielders", "FB": "Full-backs", "CB": "Centre-backs"}
MIN_MINUTES_PER90 = 900  # player-seasons used for the per-90 summary

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)

pm = pd.read_csv(CLEAN / "player_match.csv")
ps = pd.read_csv(CLEAN / "player_season.csv")
key = ["season", "player_id", "team_id"]

# ---------------------------------------------------------------------------
# Table 1a: sample by position group
# ---------------------------------------------------------------------------
def q(x, p):
    return x.quantile(p)

t1 = ps.groupby("pos_group").agg(
    player_seasons=("player_id", "size"),
    unique_players=("player_id", "nunique"),
    total_minutes=("minutes", "sum"),
    median_minutes=("minutes", "median"),
    q1_minutes=("minutes", lambda x: q(x, 0.25)),
    q3_minutes=("minutes", lambda x: q(x, 0.75)),
)
for t in [900, 1800, 2700]:
    t1[f"n_{t}plus"] = ps[ps["minutes"] >= t].groupby("pos_group").size()
apps = pm.groupby("pos_group").size().rename("appearances")
t1 = t1.join(apps).reindex(GROUP_ORDER)
t1.loc["All"] = [
    len(ps), ps["player_id"].nunique(), ps["minutes"].sum(), ps["minutes"].median(),
    ps["minutes"].quantile(0.25), ps["minutes"].quantile(0.75),
    (ps["minutes"] >= 900).sum(), (ps["minutes"] >= 1800).sum(), (ps["minutes"] >= 2700).sum(),
    len(pm),
]
t1 = t1.round(0).astype(int)
t1.index = [GROUP_NAMES.get(i, i) for i in t1.index]
t1.to_csv(TABLES / "table1_by_position.csv")

# ---------------------------------------------------------------------------
# Table 1b: per-90 metrics, mean (SD), player-seasons with >= 900 minutes
# ---------------------------------------------------------------------------
counts = ["np_goals", "assists", "np_shots", "npxg", "xa", "key_passes", "xg_chain", "xg_buildup"]
tot = pm.groupby(key + ["pos_group"])[counts + ["minutes"]].sum().reset_index()
tot = tot[tot["minutes"] >= MIN_MINUTES_PER90].copy()
for c in counts:
    tot[c + "_p90"] = tot[c] / tot["minutes"] * 90
tot["npxg_per_shot"] = tot["npxg"] / tot["np_shots"].where(tot["np_shots"] > 0)
tot["finishing_p90"] = (tot["np_goals"] - tot["npxg"]) / tot["minutes"] * 90

labels = {
    "np_shots_p90": "NP shots /90", "npxg_p90": "npxG /90", "npxg_per_shot": "npxG per shot",
    "np_goals_p90": "NP goals /90", "finishing_p90": "NPG - npxG /90",
    "key_passes_p90": "Key passes /90", "xa_p90": "xA /90", "assists_p90": "Assists /90",
    "xg_chain_p90": "xGChain /90", "xg_buildup_p90": "xGBuildup /90",
}
rows = {}
for col, lab in labels.items():
    g = tot.groupby("pos_group")[col]
    m, s = g.mean().reindex(GROUP_ORDER), g.std().reindex(GROUP_ORDER)
    rows[lab] = [f"{a:.3f} ({b:.3f})" for a, b in zip(m, s)]
t1b = pd.DataFrame(rows, index=[GROUP_NAMES[g] for g in GROUP_ORDER]).T
n_row = tot.groupby("pos_group").size().reindex(GROUP_ORDER)
t1b.loc["n player-seasons"] = n_row.values
t1b.to_csv(TABLES / "table1_metrics_per90.csv")

# ---------------------------------------------------------------------------
# Table S1: sample by season
# ---------------------------------------------------------------------------
s1 = ps.groupby("season").agg(player_seasons=("player_id", "size"),
                              minutes=("minutes", "sum"),
                              moved_mid_season=("moved_mid_season", "sum"))
s1["n_900plus"] = ps[ps["minutes"] >= 900].groupby("season").size()
s1["appearances"] = pm.groupby("season").size()
s1["np_goals"] = pm.groupby("season")["np_goals"].sum()
s1["npxg"] = pm.groupby("season")["npxg"].sum().round(1)
s1.index = [f"{s}/{str(s + 1)[-2:]}" for s in s1.index]
s1.to_csv(TABLES / "tableS1_by_season.csv")

# ---------------------------------------------------------------------------
# Print
# ---------------------------------------------------------------------------
line = "-" * 100
print(line)
print("TABLE 1a. Sample by position group (outfield, 2014/15 to 2023/24)")
print(t1.to_string())
print(line)
print(f"TABLE 1b. Per-90 metrics, mean (SD), player-seasons with >= {MIN_MINUTES_PER90} minutes")
print(t1b.to_string())
print(line)
print("TABLE S1. Sample by season")
print(s1.to_string())
print(line)
