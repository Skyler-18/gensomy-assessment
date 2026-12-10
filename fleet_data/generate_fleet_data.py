"""
Step 2: create the new, unlabelled fleet data we have to select from (10,000 hours).

- pool.csv             : 600,000 one-minute clips WITHOUT labels -> input to selection
- pool_true_labels.csv : the real labels, kept separate. Selection never reads this;
                         only simulate.py and the tests use it, in place of a labelling team.

Run from the project root:
    python fleet_data/generate_fleet_data.py               # hours from config.yaml (10,000)
    python fleet_data/generate_fleet_data.py --hours 100   # small quick version
"""

import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
from synthetic import make_clips  # noqa: E402

with open(os.path.join(ROOT, "config.yaml")) as f:
    config = yaml.safe_load(f)

parser = argparse.ArgumentParser()
parser.add_argument("--hours", type=float, default=config["fleet_hours"])
args = parser.parse_args()

seed = config["data_seed"]
here = os.path.dirname(os.path.abspath(__file__))
n_clips = int(args.hours * 60)   # one clip = 60 seconds

pool = make_clips(n_clips, seed + 1, world_seed=seed, prefix="pool")
pool.drop(columns=["label"]).to_csv(os.path.join(here, "pool.csv"), index=False)
pool[["clip_id", "label"]].to_csv(os.path.join(here, "pool_true_labels.csv"), index=False)

print(f"pool.csv: {len(pool)} clips = {args.hours:.0f} hours of fleet data (no labels)")
