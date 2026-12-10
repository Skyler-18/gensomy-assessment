"""Run with: pytest -q"""

import numpy as np
import pandas as pd
import pytest
import yaml

from selection_core import (EnsembleModel, bald_uncertainty, check_input, rarity_score, reason,
                            score_clips, select_clips)
from synthetic import make_dataset

with open("config.yaml") as f:
    CONFIG = yaml.safe_load(f)


def run(pool, train, config):
    model = EnsembleModel(seed=config["seed"]).fit(train)
    scored = score_clips(pool, train, model, config)
    selected, budget = select_clips(scored, config)
    selected["reason"] = selected.apply(reason, axis=1)
    return selected, scored, budget


@pytest.fixture(scope="module")
def data():
    pool, train, _ = make_dataset(pool_hours=50, n_train=1500, n_test=10, seed=0)
    selected, scored, budget = run(pool.drop(columns=["label"]), train, CONFIG)
    return pool, train, selected, scored, budget


def test_bald_is_zero_when_models_agree():
    probs = np.tile([[0.7, 0.2, 0.1]], (5, 1, 1))
    assert abs(bald_uncertainty(probs)[0]) < 1e-6


def test_bald_is_high_when_models_disagree():
    disagree = np.array([[[1, 0, 0]], [[0, 1, 0]], [[0, 0, 1]]], dtype=float)
    all_unsure = np.full((3, 1, 3), 1 / 3)   # same overall entropy, but no disagreement
    assert bald_uncertainty(disagree)[0] > 1.0
    assert bald_uncertainty(all_unsure)[0] < 1e-6


def test_unseen_scenario_is_most_rare():
    train = pd.DataFrame({"time_of_day": ["day"] * 9 + ["night"], "weather": ["clear"] * 10, "site_type": ["farm"] * 10})
    pool = pd.DataFrame({"time_of_day": ["day", "night", "night"], "weather": ["clear", "clear", "fog"],
                         "site_type": ["farm", "farm", "quarry"]})
    r = rarity_score(pool, train)
    assert r[0] < r[1] < r[2]


def test_budget_not_exceeded(data):
    _, _, selected, _, budget = data
    assert selected["duration_s"].sum() <= budget
    assert selected["duration_s"].sum() > budget - 60   # and almost fully used


def test_no_duplicates_and_no_bad_clips(data):
    _, _, selected, _, _ = data
    assert selected["clip_id"].is_unique
    assert "bad" not in set(selected["qc_status"])


def test_picks_more_hard_clips_than_random(data):
    pool, _, selected, scored, _ = data
    true = pool.set_index("clip_id")["label"]
    picked = true.loc[selected["clip_id"]]
    # people are ~3% of the pool, selection should over-sample them a lot
    assert (picked == "person").mean() > 3 * (true == "person").mean()
    # clips the current model gets wrong should be over-sampled too
    wrong = scored.set_index("clip_id")["pred_class"] != true
    assert wrong.loc[selected["clip_id"]].mean() > 2 * wrong.mean()


def test_same_input_gives_same_output(data):
    pool, train, selected, _, _ = data
    again, _, _ = run(pool.drop(columns=["label"]), train, CONFIG)
    assert list(again["clip_id"]) == list(selected["clip_id"])


def test_bad_input_raises_error(data):
    pool, train, *_ = data
    with pytest.raises(ValueError):
        check_input(pool.drop(columns=["duration_s"]), train)
    with pytest.raises(ValueError):
        check_input(pool, train.drop(columns=["label"]))
