"""
Step 2: Clean Understat Premier League data (Kaggle dump, 2014/15 to 2023/24).

Paper: How many minutes until attacking metrics can be trusted?

Input  (data/raw/, from the Kaggle "Player stats per game - Understat" zip):
    general_game_stats.csv, lineup_stats.csv, game_events.csv
Output (data/clean/):
    player_match.csv   one row per outfield player per match played (minutes > 0)
    player_season.csv  one row per player x team x season, with position group

Run:  python 02_clean.py   (or %run 02_clean.py in Jupyter)
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/clean")
OUT.mkdir(parents=True, exist_ok=True)

FIRST_SEASON, LAST_SEASON = 2014, 2023  # Understat season = start year (2023 = 2023/24)

# Formation slot -> position group. Wing-backs in a back five (DMR/DML) count as full-backs;
# wide midfielders (MR/ML) count as wingers.
POSITION_GROUP = {
    "DC": "CB",
    "DR": "FB", "DL": "FB", "DMR": "FB", "DML": "FB",
    "DMC": "CM", "MC": "CM",
    "AMC": "AM/W", "AMR": "AM/W", "AML": "AM/W", "MR": "AM/W", "ML": "AM/W",
    "FWR": "AM/W", "FWL": "AM/W",
    "FW": "FW",
    "GK": "GK",
}

pd.set_option("display.width", 160)


def season_label(s: int) -> str:
    return f"{s}/{str(s + 1)[-2:]}"


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
games = pd.read_csv(RAW / "general_game_stats.csv")
games = games[(games["league"] == "EPL") & games["season"].between(FIRST_SEASON, LAST_SEASON)]
games = games.assign(date=pd.to_datetime(games["date"]))

lineups = pd.read_csv(RAW / "lineup_stats.csv")
events = pd.read_csv(RAW / "game_events.csv",
                     usecols=["match_id", "player_id", "situation", "result", "xG"])

lineups = lineups[lineups["match_id"].isin(games["id"])]
events = events[events["match_id"].isin(games["id"])]

# ---------------------------------------------------------------------------
# 2. Penalties per player per match (situation == 'Penalty')
# ---------------------------------------------------------------------------
pens = (
    events[events["situation"] == "Penalty"]
    .assign(is_goal=lambda d: d["result"].eq("Goal"))
    .groupby(["match_id", "player_id"], as_index=False)
    .agg(pen_shots=("xG", "size"), pen_xg=("xG", "sum"), pen_goals=("is_goal", "sum"))
)

# ---------------------------------------------------------------------------
# 3. Player-match table
# ---------------------------------------------------------------------------
pm = lineups.rename(columns={
    "time": "minutes", "xG": "xg", "xA": "xa",
    "xGChain": "xg_chain", "xGBuildup": "xg_buildup", "position": "slot",
})
pm = pm.merge(games[["id", "season", "date", "h_id", "a_id", "team_h", "team_a"]],
              left_on="match_id", right_on="id", how="left")
pm["team"] = np.where(pm["h_a"] == "h", pm["team_h"], pm["team_a"])
pm["started"] = pm["slot"].ne("Sub")

pm = pm.merge(pens, on=["match_id", "player_id"], how="left")
for c in ["pen_shots", "pen_xg", "pen_goals"]:
    pm[c] = pm[c].fillna(0)

pm["np_shots"] = pm["shots"] - pm["pen_shots"]
pm["np_goals"] = pm["goals"] - pm["pen_goals"]
pm["npxg"] = (pm["xg"] - pm["pen_xg"]).clip(lower=0)  # clip tiny rounding negatives

played_all = pm[pm["minutes"] > 0].copy()  # keep GKs for the validation checks below
pm = played_all.copy()

# ---------------------------------------------------------------------------
# 4. Player-season unit (player x team x season) and position group
#    Group = slot with the most minutes in matches the player STARTED.
# ---------------------------------------------------------------------------
pm["slot_group"] = pm["slot"].map(POSITION_GROUP)
key = ["season", "player_id", "team_id"]

group_minutes = (pm[pm["started"]]
                 .groupby(key + ["slot_group"], as_index=False)["minutes"].sum()
                 .sort_values("minutes"))
main_group = group_minutes.groupby(key).tail(1)[key + ["slot_group"]].rename(
    columns={"slot_group": "pos_group"})
share = (group_minutes.groupby(key)["minutes"]
         .agg(lambda m: m.max() / m.sum()).rename("pos_share").reset_index())

ps = (pm.groupby(key, as_index=False)
      .agg(player=("player", "first"), team=("team", "first"),
           matches=("match_id", "nunique"), starts=("started", "sum"),
           minutes=("minutes", "sum")))
ps = ps.merge(main_group, on=key, how="left").merge(share, on=key, how="left")
ps["pos_group"] = ps["pos_group"].fillna("No starts")

n_teams = ps.groupby(["season", "player_id"])["team_id"].transform("nunique")
ps["moved_mid_season"] = n_teams > 1

# Drop goalkeepers and players who never started (no position information)
keep = ps[~ps["pos_group"].isin(["GK", "No starts"])]
dropped = ps[ps["pos_group"].isin(["GK", "No starts"])]
pm = pm.merge(keep[key + ["pos_group"]], on=key, how="inner")

# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------
pm_cols = ["season", "match_id", "date", "team_id", "team", "player_id", "player",
           "pos_group", "slot", "started", "minutes",
           "goals", "np_goals", "assists", "shots", "np_shots", "xg", "npxg", "xa",
           "key_passes", "xg_chain", "xg_buildup", "pen_shots", "pen_goals", "pen_xg"]
pm = pm[pm_cols].sort_values(["season", "date", "match_id", "team", "player"])
pm.to_csv(OUT / "player_match.csv", index=False)
keep.to_csv(OUT / "player_season.csv", index=False)

# ---------------------------------------------------------------------------
# 6. Checks
# ---------------------------------------------------------------------------
line = "-" * 78
print(line)
print("A. VALIDATION AGAINST MATCH TOTALS (all players incl. GKs)")
match_goals = games.groupby("season").apply(lambda d: (d["h_goals"] + d["a_goals"]).sum())
match_xg = games.groupby("season").apply(lambda d: (d["h_xg"] + d["a_xg"]).sum())
chk = pd.DataFrame({
    "matches": games.groupby("season")["id"].size(),
    "goals_match": match_goals,
    "goals_players+og": played_all.groupby("season").apply(
        lambda d: d["goals"].sum() + d["own_goals"].sum()),
    "xg_match": match_xg.round(1),
    "xg_players": played_all.groupby("season")["xg"].sum().round(1),
    "penalties": played_all.groupby("season")["pen_shots"].sum().astype(int),
})
chk.index = [season_label(s) for s in chk.index]
print(chk.to_string())

print(line)
print("B. ROWS KEPT")
print(f"Player-match rows (outfield, minutes > 0): {len(pm):,}")
print(f"Player-seasons kept: {len(keep):,} | dropped GK: {(dropped['pos_group'] == 'GK').sum()} "
      f"| dropped no starts: {(dropped['pos_group'] == 'No starts').sum()} "
      f"(their minutes: {dropped.loc[dropped['pos_group'] == 'No starts', 'minutes'].sum():,})")
print(f"Player-seasons from mid-season moves: {keep['moved_mid_season'].sum()}")

print(line)
print("C. POSITION GROUPS: player-seasons by season minutes")
tab = pd.DataFrame({f">= {t}": keep[keep["minutes"] >= t]["pos_group"].value_counts()
                    for t in [540, 900, 1800, 2700]})
print(tab.to_string())
print("\nShare of starts minutes in the main position group (median by group):")
print(keep.groupby("pos_group")["pos_share"].median().round(2).to_string())

print(line)
print("D. PER-90 MEANS BY POSITION (player-seasons with >= 900 min)")
metrics = ["np_goals", "assists", "np_shots", "npxg", "xa", "key_passes",
           "xg_chain", "xg_buildup"]
tot = pm.groupby(key + ["pos_group"])[metrics + ["minutes"]].sum().reset_index()
tot = tot[tot["minutes"] >= 900]
per90 = tot[metrics].div(tot["minutes"], axis=0) * 90
per90["pos_group"] = tot["pos_group"]
print(per90.groupby("pos_group")[metrics].mean().round(3).to_string())
print(line)
