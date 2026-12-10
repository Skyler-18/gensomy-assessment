"""
Step 1b: train the current model and save its weights to model.pkl.

The model is trained once here and then only loaded in the notebook, like a deployed
model in a real system. Re-run this when new labelled data is added to train.csv.

Run from the project root:
    python model_training/train_model.py
"""

import os
import sys

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
from selection_core import CLASSES, EnsembleModel, get_embeddings  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(ROOT, "config.yaml")) as f:
    config = yaml.safe_load(f)

train = pd.read_csv(os.path.join(here, "train.csv"), keep_default_na=False)
test = pd.read_csv(os.path.join(here, "test.csv"), keep_default_na=False)

model = EnsembleModel(n_models=5, seed=config["seed"]).fit(train)
model.save(os.path.join(here, "model.pkl"))

# quick check on the golden test set
pred = model.predict(get_embeddings(test))
true = test["label"].map(CLASSES.index).to_numpy()
correct = pred == true
print(f"saved model_training/model.pkl (trained on {len(train)} clips)")
print(f"test accuracy        : {correct.mean():.3f}")
for column, value in [("time_of_day", "night"), ("site_type", "quarry")]:
    mask = (test[column] == value).to_numpy()
    print(f"accuracy on {value:7s}  : {correct[mask].mean():.3f}   <- weak, model saw little/no data like this")
person = true == CLASSES.index("person")
print(f"person recall        : {(pred[person] == true[person]).mean():.3f}")
