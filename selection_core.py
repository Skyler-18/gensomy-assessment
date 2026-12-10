"""
Core logic of the data selection component. The notebook (data_selection.ipynb),
simulate.py, model_training/train_model.py and the tests all import from here.

Sections:
  1. Model    - ensemble of 5 small models (proxy for the real perception model)
  2. Scoring  - 4 signals -> value score for every clip
  3. Selection- fill the annotation budget
  4. Helpers  - input check and summary report
"""

import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------- 1. Model
# The real system would use the deployed detector (e.g. YOLO with MC dropout).
# Here: 5 logistic regression models, each trained on a different random sample
# (bootstrap) of the training data. Where they DISAGREE, the model lacks knowledge.

CLASSES = ["none", "vehicle", "animal", "debris", "person"]


def get_embeddings(df):
    cols = [c for c in df.columns if c.startswith("emb_")]
    return df[cols].to_numpy(dtype=np.float32)


class EnsembleModel:
    def __init__(self, n_models=5, seed=0):
        self.n_models = n_models
        self.seed = seed
        self.models = []
        self.scaler = None

    def fit(self, train_df):
        X = get_embeddings(train_df)
        y = train_df["label"].map(CLASSES.index).to_numpy()
        self.scaler = StandardScaler().fit(X)
        X = self.scaler.transform(X)

        rng = np.random.default_rng(self.seed)
        self.models = []
        for _ in range(self.n_models):
            idx = rng.integers(0, len(X), size=len(X))  # sample with replacement
            # make sure every class is present (person is rare and can get left out)
            for k in range(len(CLASSES)):
                if k not in y[idx] and (y == k).any():
                    idx = np.append(idx, np.where(y == k)[0][0])
            m = LogisticRegression(max_iter=500)
            m.fit(X[idx], y[idx])
            self.models.append(m)
        return self

    def predict_all(self, X):
        """probabilities from every model -> shape (n_models, n_clips, n_classes)"""
        X = self.scaler.transform(X)
        out = np.zeros((self.n_models, len(X), len(CLASSES)))
        for i, m in enumerate(self.models):
            out[i][:, m.classes_] = m.predict_proba(X)
        return out

    def predict(self, X):
        return self.predict_all(X).mean(axis=0).argmax(axis=1)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------- 2. Scoring
# 4 signals, each turned into a 0-1 number:
#   uncertainty - do the 5 models disagree? (BALD)
#   rarity      - how rare is this scenario (e.g. night|fog|quarry) in the training data?
#   novelty     - how far is this clip from the training clips (embeddings)?
#   events      - did the vehicle trigger a safety event?
# value_score = weighted sum (weights in config.yaml)

def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(axis=-1)


def bald_uncertainty(probs):
    """
    BALD = entropy of the average prediction - average entropy of each model.
    High only when models disagree. If all 5 models are equally unsure (noisy clip),
    the score stays low, because a label wouldn't fix sensor noise.
    """
    return entropy(probs.mean(axis=0)) - entropy(probs).mean(axis=0)


def scenario(df):
    return df["time_of_day"] + "|" + df["weather"] + "|" + df["site_type"]


def rarity_score(pool, train):
    """-log(probability of the scenario in training data), +1 smoothing for unseen scenarios"""
    counts = scenario(train).value_counts()
    n_scenarios = len(set(counts.index) | set(scenario(pool)))
    c = scenario(pool).map(counts).fillna(0).to_numpy()
    return -np.log((c + 1) / (len(train) + n_scenarios))


def novelty_score(pool_emb, train_emb, k=10):
    """average distance to the 10 closest training clips"""
    pool_emb = pool_emb / np.linalg.norm(pool_emb, axis=1, keepdims=True)
    train_emb = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)
    nn = NearestNeighbors(n_neighbors=k).fit(train_emb)
    dist, _ = nn.kneighbors(pool_emb)
    return dist.mean(axis=1)


def to_rank(x):
    """convert to 0-1 by rank, so signals with different units can be added"""
    return (pd.Series(x).rank().to_numpy() - 1) / max(len(x) - 1, 1)


def score_clips(pool, train, model, config):
    pool = pool.copy()
    pool_emb = get_embeddings(pool)
    probs = model.predict_all(pool_emb)
    avg = probs.mean(axis=0)

    pool["pred_class"] = np.array(CLASSES)[avg.argmax(axis=1)]
    pool["confidence"] = avg.max(axis=1)
    pool["scenario"] = scenario(pool)

    pool["uncertainty"] = to_rank(bald_uncertainty(probs))
    pool["rarity"] = to_rank(rarity_score(pool, train))
    pool["novelty"] = to_rank(novelty_score(pool_emb, get_embeddings(train)))
    pool["events"] = pool["event_type"].fillna("").map(config["event_severity"]).fillna(0)  # already 0-1

    w = config["weights"]
    pool["value_score"] = sum(w[s] * pool[s] for s in ["uncertainty", "rarity", "novelty", "events"]) / sum(w.values())
    return pool


def reason(row):
    """short human-readable reason, so the annotation team knows why a clip was picked"""
    parts = []
    if row["uncertainty"] >= 0.9:
        parts.append(f"model unsure (conf {row['confidence']:.2f})")
    if row["rarity"] >= 0.9:
        parts.append(f"rare scenario {row['scenario']}")
    if row["novelty"] >= 0.9:
        parts.append("unlike training data")
    if row["event_type"]:
        parts.append(f"event: {row['event_type']}")
    return "; ".join(parts) if parts else "mix of signals"


# ---------------------------------------------------------------- 3. Selection
# Budget is split into 3 parts:
#   ranked   (70%): highest value_score first, but
#                   - skip clips almost identical to one already picked
#                   - one scenario can't take more than 15% of this part
#                   - one predicted class can't take more than 35% (keeps label mix balanced)
#   targeted (20%): quota for weak slices from the last evaluation (night, dust, person)
#   random   (10%): unbiased check, catches things the scores miss
# Unused budget of one part moves to the next part.

def select_clips(scored, config):
    cfg = config["selection"]
    clips = scored[scored["qc_status"].isin(["good", "warning"])].reset_index(drop=True)  # never pick broken data

    if config["budget_hours"]:
        budget = config["budget_hours"] * 3600
    else:
        budget = scored["duration_s"].sum() * config["budget_fraction"]

    emb = get_embeddings(clips)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    duration = clips["duration_s"].to_numpy()
    order = np.argsort(-clips["value_score"].to_numpy(), kind="stable")  # best first

    picked = []           # indexes of chosen clips
    picked_lane = []
    is_picked = np.zeros(len(clips), dtype=bool)

    def fill(candidates, lane_budget, lane, check_similar=True, limits=()):
        used = 0
        group_used = [{} for _ in limits]
        for i in candidates:
            if lane_budget - used < duration.min():
                break
            if is_picked[i] or duration[i] > lane_budget - used:
                continue
            # per-group limits (scenario, predicted class)
            too_much = False
            for (groups, max_seconds), g in zip(limits, group_used):
                if g.get(groups[i], 0) + duration[i] > max_seconds:
                    too_much = True
            if too_much:
                continue
            # skip near-duplicates (cosine similarity with anything already picked)
            if check_similar and picked and (emb[picked] @ emb[i]).max() > cfg["max_similarity"]:
                continue
            picked.append(i)
            picked_lane.append(lane)
            is_picked[i] = True
            used += duration[i]
            for (groups, _), g in zip(limits, group_used):
                g[groups[i]] = g.get(groups[i], 0) + duration[i]
        return used

    # 1. ranked
    ranked_budget = budget * cfg["split"]["ranked"]
    limits = [
        (clips["scenario"].to_numpy(), cfg["max_scenario_share"] * ranked_budget),
        (clips["pred_class"].to_numpy(), cfg["max_class_share"] * ranked_budget),
    ]
    leftover = ranked_budget - fill(order, ranked_budget, "ranked", limits=limits)

    # 2. targeted - budget shared equally between the weak slices
    targeted_budget = budget * cfg["split"]["targeted"] + leftover
    used = 0
    slices = cfg["weak_slices"]
    for column, value in slices:
        in_slice = clips[column].to_numpy() == value
        used += fill(order[in_slice[order]], targeted_budget / len(slices), "targeted")
    leftover = targeted_budget - used

    # 3. random
    random_budget = budget * cfg["split"]["random"] + leftover
    rng = np.random.default_rng(config["seed"])
    fill(rng.permutation(len(clips)), random_budget, "random", check_similar=False)

    result = clips.iloc[picked].copy()
    result["lane"] = picked_lane
    result["rank"] = range(1, len(result) + 1)
    return result.reset_index(drop=True), budget


# ---------------------------------------------------------------- 4. Helpers

REQUIRED = ["clip_id", "duration_s", "time_of_day", "weather", "site_type", "event_type", "qc_status"]


def check_input(pool, train):
    missing = [c for c in REQUIRED if c not in pool.columns]
    if missing:
        raise ValueError(f"pool.csv is missing columns: {missing}")
    if pool["clip_id"].duplicated().any():
        raise ValueError("pool.csv has duplicate clip_id values")
    if "label" not in train.columns:
        raise ValueError("train.csv needs a 'label' column")
    if not any(c.startswith("emb_") for c in pool.columns):
        raise ValueError("pool.csv has no embedding columns (emb_0, emb_1, ...)")


def make_summary(selected, scored, budget):
    hours = lambda df: round(float(df["duration_s"].sum()) / 3600, 2)
    return {
        "pool_clips": len(scored),
        "pool_hours": hours(scored),
        "budget_hours": round(float(budget) / 3600, 2),
        "selected_clips": len(selected),
        "selected_hours": hours(selected),
        "hours_per_lane": {k: round(float(v) / 3600, 2) for k, v in selected.groupby("lane")["duration_s"].sum().items()},
        "event_share": {"pool": round(float((scored["event_type"] != "").mean()), 3),
                        "selected": round(float((selected["event_type"] != "").mean()), 3)},
        "avg_signals_selected": {s: round(float(selected[s].mean()), 3) for s in ["uncertainty", "rarity", "novelty", "events"]},
        "top_scenarios_selected": selected["scenario"].value_counts().head(5).to_dict(),
    }
