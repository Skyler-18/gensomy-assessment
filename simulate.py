"""
Checks if smart selection actually gives a better model than random selection.

Each round = one turn of the flywheel:
    train model -> select 1% of pool -> "annotate" (use the true labels) -> retrain -> test

Compared strategies (same budget):
- random      : pick clips randomly
- uncertainty : only the uncertainty signal (classic active learning)
- flywheel    : my full approach (4 signals + rules + targeted + random part)

A fresh synthetic world is generated here (pool + biased training set + test set), so this
file does not depend on the data folders. The true labels act as the labelling team.

Usage:
    python simulate.py                    # 1000 h pool, 4 rounds, 3 seeds (~10 min)
    python simulate.py --hours 300 --seeds 1
"""

import argparse
import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from selection_core import CLASSES, EnsembleModel, get_embeddings, score_clips, select_clips
from synthetic import make_dataset


def evaluate(model, test):
    y = test["label"].map(CLASSES.index).to_numpy()
    pred = model.predict(get_embeddings(test))
    person = CLASSES.index("person")

    def acc(mask):
        return (pred[mask] == y[mask]).mean()

    return {
        "accuracy": acc(np.ones(len(y), dtype=bool)),
        "macro_f1": f1_score(y, pred, average="macro"),
        "person_recall": (pred[y == person] == person).mean(),
        "night_accuracy": acc(test["time_of_day"].to_numpy() == "night"),
        "quarry_accuracy": acc(test["site_type"].to_numpy() == "quarry"),
    }


def strategy_config(base, name):
    cfg = copy.deepcopy(base)
    if name == "random":
        cfg["selection"]["split"] = {"ranked": 0, "targeted": 0, "random": 1.0}
    elif name == "uncertainty":
        cfg["weights"] = {"uncertainty": 1.0, "rarity": 0, "novelty": 0, "events": 0}
        cfg["selection"]["split"] = {"ranked": 1.0, "targeted": 0, "random": 0}
        cfg["selection"].update(max_similarity=1.0, max_scenario_share=1.0, max_class_share=1.0)
    return cfg


def run(hours, rounds, seeds, base_config):
    rows = []
    for seed in range(seeds):
        pool_all, train_start, test = make_dataset(hours, seed=seed)
        for name in ["random", "uncertainty", "flywheel"]:
            cfg = strategy_config(base_config, name)
            cfg["seed"] = seed
            cfg["budget_hours"] = hours * 0.01   # 1% of the original pool every round
            train, pool = train_start.copy(), pool_all.copy()

            for r in range(rounds + 1):
                model = EnsembleModel(seed=seed).fit(train)
                rows.append({"seed": seed, "strategy": name, "round": r, **evaluate(model, test)})
                print(f"seed {seed} {name:12s} round {r}: person recall {rows[-1]['person_recall']:.3f}")
                if r == rounds:
                    break
                scored = score_clips(pool.drop(columns=["label"]), train, model, cfg)
                selected, _ = select_clips(scored, cfg)
                new = pool[pool["clip_id"].isin(selected["clip_id"])]   # labels "come back" from annotation
                train = pd.concat([train, new], ignore_index=True)
                pool = pool[~pool["clip_id"].isin(selected["clip_id"])]
    return pd.DataFrame(rows)


def plot(avg, path):
    panels = [("person_recall", "Person recall (safety)"), ("night_accuracy", "Night accuracy"),
              ("quarry_accuracy", "New site (quarry) accuracy"), ("macro_f1", "Macro F1")]
    colors = {"random": "grey", "uncertainty": "tab:blue", "flywheel": "tab:orange"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (metric, title) in zip(axes, panels):
        for name, g in avg.groupby("strategy"):
            ax.plot(g["round"], g[metric], marker="o", label=name, color=colors[name])
        ax.set_title(title)
        ax.set_xlabel("round (1% of pool labelled each)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=1000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out", default="output/simulation")
    args = parser.parse_args()

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    results = run(args.hours, args.rounds, args.seeds, config)
    avg = results.groupby(["strategy", "round"]).mean(numeric_only=True).drop(columns="seed").reset_index()

    os.makedirs(args.out, exist_ok=True)
    avg.to_csv(os.path.join(args.out, "results.csv"), index=False, float_format="%.4f")
    plot(avg, os.path.join(args.out, "learning_curves.png"))
    print(avg[avg["round"] == args.rounds].round(3).to_string(index=False))
