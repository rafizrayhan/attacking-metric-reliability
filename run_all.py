"""
Run the full analysis in order and record the package versions used.

Before running: put general_game_stats.csv, lineup_stats.csv and game_events.csv
from the Kaggle archive in data/raw/.

    pip install -r requirements.txt
    python run_all.py          (about 10 minutes in total)
"""
import platform
import runpy
import time
from pathlib import Path

import matplotlib
import numpy
import pandas
import scipy

STEPS = ["02_clean.py", "03_describe.py", "04_split_half.py", "05_fit_k.py", "05b_figures.py",
         "06_robustness.py", "07_shrinkage_test.py", "08_team_adjustment.py"]

versions = (f"Python {platform.python_version()} | numpy {numpy.__version__} | "
            f"pandas {pandas.__version__} | scipy {scipy.__version__} | "
            f"matplotlib {matplotlib.__version__}")
print(versions)
Path("results").mkdir(exist_ok=True)
Path("results/versions.txt").write_text(versions + "\n")

for step in STEPS:
    t0 = time.time()
    print(f"\n{'=' * 80}\nRunning {step}\n{'=' * 80}")
    runpy.run_path(step, run_name="__main__")
    print(f"{step} finished in {time.time() - t0:.0f} s")
