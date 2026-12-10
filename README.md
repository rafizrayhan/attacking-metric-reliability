# How many minutes until attacking metrics can be trusted?

Code and results for the paper:

> Rayhan, R. (2026). *How many minutes until attacking metrics can be trusted? Reliability, stabilisation and team dependence of per-90 attacking statistics in the English Premier League* [Preprint]. SportRxiv.

The study estimates how many minutes ten per-90 attacking metrics need before they reliably distinguish Premier League players, separately for five position groups. It also measures how much of that reliability comes from team context, and tests whether reliability-based shrinkage improves next-season prediction.

## Data

The analysis uses Understat player-match and shot data for the English Premier League, 2014/15 to 2023/24 (3,800 matches), from the Kaggle dataset:

**Tipton, C. (2024). *Player stats per game - Understat* (Version 1) [Data set]. Kaggle.**
https://www.kaggle.com/datasets/codytipton/player-stats-per-game-understat (MIT licence)

The raw data are not included in this repository. To reproduce the results:

1. Download the dataset from Kaggle (a free account is needed).
2. Unzip it and copy these three files into `data/raw/`:
   - `general_game_stats.csv`
   - `lineup_stats.csv`
   - `game_events.csv`

## Setup

The results in the paper were produced with Python 3.13 and the package versions pinned in `requirements.txt`.

```bash
conda create -n attacking-metrics python=3.13
conda activate attacking-metrics
pip install -r requirements.txt
```

With these versions, the scripts reproduce every table exactly. Other versions of NumPy may change the random draws slightly, which can move results in the second decimal place without changing any conclusion.

## Running the analysis

```bash
python run_all.py
```

This runs every step in order (about 10 minutes) and writes the package versions used to `results/versions.txt`. Each script can also be run on its own, in the order below.

| Script | What it does |
|---|---|
| `02_clean.py` | Builds one row per outfield player per match, removes penalties from shots, goals and xG, assigns position groups, and validates totals against match data |
| `03_describe.py` | Sample description (Table 1, Supplementary Tables S1 and S5) |
| `04_split_half.py` | Repeated random split-half reliability at 270, 450, 630, 900 and 1,350 minutes (500 splits) |
| `05_fit_k.py` | Fits the stabilisation constant k, minutes needed for r = 0.7, bootstrap confidence intervals (1,000 replicates) and the fixed-cohort check (Table 2) |
| `05b_figures.py` | Figures 1 and 2 |
| `06_robustness.py` | Robustness checks: random-effects model, Spearman, cameos removed, chronological split, two eras (Supplementary Table S2) |
| `07_shrinkage_test.py` | Out-of-sample test of reliability-based shrinkage across nine season pairs (Figure 3, Supplementary Table S4) |
| `08_team_adjustment.py` | Reliability after controlling for team context (Table 3, Supplementary Table S3) |

All random steps use fixed seeds.

## Outputs and where they appear in the paper

| File | Paper |
|---|---|
| `tables/table1_by_position.csv` | Table 1 |
| `tables/table1_metrics_per90.csv` | Supplementary Table S1 |
| `tables/table2_stabilisation.csv` | Table 2 |
| `tables/tableS3_team_adjustment.csv` | Table 3 (selected rows) and Supplementary Table S3 |
| `tables/tableS2_robustness.csv` | Supplementary Table S2 |
| `tables/table3_shrinkage.csv` | Supplementary Table S4 |
| `tables/tableS1_by_season.csv` | Supplementary Table S5 |
| `figures/fig1_reliability_curves.png` | Figure 1 |
| `figures/fig2_minutes_to_07.png` | Figure 2 |
| `figures/fig3_shrinkage.png` | Figure 3 |
| `results/k_estimates.csv` | Stabilisation constants with bootstrap intervals |
| `results/split_half_summary.csv` | Mean split-half correlations at each threshold |
| `results/robustness_k.csv` | Every robustness estimate |
| `results/team_adjusted_k.csv` | Team-adjusted estimates |

Larger intermediate files (every split, every bootstrap replicate and the player-level predictions) are not stored in the repository; `run_all.py` recreates them.

## Main result

| Metric | Minutes for reliability of 0.7 |
|---|---|
| Shots, key passes, npxG | About 700 to 2,000 for the positions where they matter (more for centre-backs, and for forwards on key passes) |
| Non-penalty goals | About 3,400 to 13,000 |
| Assists | About 3,100 to 13,500 |
| Goals minus npxG (finishing) | Not reached for any position |

xGChain and xGBuildup reach acceptable reliability quickly, but mostly because they reflect the player's team. Full results by position are in Table 2 of the paper.

## Licence

Code: MIT licence (see `LICENSE`). Data: see the Kaggle dataset's own licence.

## Contact

Rafiz Rayhan, rafiz.hridoy@gmail.com
