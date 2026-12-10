"""
Step 1a: create the data the current model is trained on.

- train.csv : labelled clips the model learns from. Biased on purpose (mostly daytime,
              no quarry site), like the early data of a young fleet.
- test.csv  : golden test set with the normal fleet mix, used to check the model.

Run from the project root:
    python model_training/generate_training_data.py
"""

import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
from synthetic import make_clips  # noqa: E402

with open(os.path.join(ROOT, "config.yaml")) as f:
    config = yaml.safe_load(f)

seed = config["data_seed"]
here = os.path.dirname(os.path.abspath(__file__))

train = make_clips(config["n_train_clips"], seed + 2, world_seed=seed, biased=True, prefix="train")
test = make_clips(config["n_test_clips"], seed + 3, world_seed=seed, prefix="test")

train.to_csv(os.path.join(here, "train.csv"), index=False)
test.to_csv(os.path.join(here, "test.csv"), index=False)

print(f"train.csv: {len(train)} clips  ({(train['time_of_day'] == 'day').mean():.0%} daytime, "
      f"{(train['site_type'] == 'quarry').sum()} quarry clips)")
print(f"test.csv : {len(test)} clips")
