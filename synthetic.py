"""
Shared logic for creating synthetic fleet data (we don't have real vehicle logs).
Used by model_training/generate_training_data.py, fleet_data/generate_fleet_data.py and simulate.py.

Each row is one 60-second clip with:
- metadata: time of day, weather, site, on-vehicle event, quality status
- an embedding (32 numbers) - in a real system a CNN would produce this
- a true label (what is in the clip) - kept in a separate file, the selection code never sees it

I made the data "hard" on purpose so that selection actually matters:
- most driving is day/clear/farm, night, dust, fog and quarry sites are rare
- night/dust/fog shift the embedding and weaken the class signal (domain shift)
- people are only ~3% of clips
- the starting training set is biased: mostly daytime, no quarry site at all
"""

import numpy as np
import pandas as pd

CLASSES = ["none", "vehicle", "animal", "debris", "person"]

# how often each condition appears in the fleet
TIME_OF_DAY = {"day": 0.75, "dusk": 0.15, "night": 0.10}
WEATHER = {"clear": 0.70, "rain": 0.12, "dust": 0.13, "fog": 0.05}
SITE = {"farm": 0.55, "orchard": 0.20, "construction": 0.20, "quarry": 0.05}
LABELS = {"none": 0.70, "vehicle": 0.12, "animal": 0.08, "debris": 0.07, "person": 0.03}

# early training data: collected mostly in easy conditions
TRAIN_TIME_OF_DAY = {"day": 0.93, "dusk": 0.06, "night": 0.01}
TRAIN_WEATHER = {"clear": 0.90, "rain": 0.06, "dust": 0.04, "fog": 0.0}
TRAIN_SITE = {"farm": 0.80, "orchard": 0.12, "construction": 0.08, "quarry": 0.0}

# how clearly the object is visible in each condition (1 = fully visible)
VISIBILITY = {"day": 1.0, "dusk": 0.8, "night": 0.55, "clear": 1.0, "rain": 0.85, "dust": 0.6, "fog": 0.5}

EVENTS = ["safety_stop", "hard_brake", "operator_takeover", "sensor_disagreement"]
EMB_DIM = 32


def pick(rng, probs, n):
    keys = list(probs.keys())
    p = np.array(list(probs.values()))
    return rng.choice(keys, size=n, p=p / p.sum())


def make_clips(n, seed, world_seed=0, biased=False, prefix="clip"):
    rng = np.random.default_rng(seed)

    # fixed "world": same class and condition vectors for pool, train and test
    world = np.random.default_rng(world_seed)
    class_vectors = world.normal(0, 1.0, size=(len(CLASSES), EMB_DIM))
    condition_vectors = {}
    for name in list(TIME_OF_DAY) + list(WEATHER) + list(SITE):
        scale = 0.0 if name in ("day", "clear") else 1.5
        condition_vectors[name] = world.normal(0, scale, size=EMB_DIM)

    tod = pick(rng, TRAIN_TIME_OF_DAY if biased else TIME_OF_DAY, n)
    weather = pick(rng, TRAIN_WEATHER if biased else WEATHER, n)
    site = pick(rng, TRAIN_SITE if biased else SITE, n)
    labels = pick(rng, LABELS, n)

    # embedding = object signal (weaker in bad conditions) + condition shift + noise
    label_idx = np.array([CLASSES.index(x) for x in labels])
    visibility = np.array([VISIBILITY[t] * VISIBILITY[w] for t, w in zip(tod, weather)])
    emb = class_vectors[label_idx] * visibility[:, None] * 0.7
    for column in (tod, weather, site):
        emb += np.array([condition_vectors[v] for v in column])
    emb += rng.normal(0, 1.0, size=emb.shape)

    # on-vehicle triggers: more likely near people/vehicles and in bad conditions
    hard = (tod == "night") | np.isin(weather, ["dust", "fog"])
    p_event = np.select([labels == "person", labels == "vehicle", labels == "animal"], [0.25, 0.08, 0.06], 0.01)
    p_event = p_event * np.where(hard, 2.0, 1.0)
    event = np.where(rng.random(n) < p_event, rng.choice(EVENTS, size=n, p=[0.3, 0.35, 0.2, 0.15]), "")

    # on-vehicle detector's guess of the main object (worse in bad conditions)
    hint_correct = rng.random(n) < np.where(hard, 0.6, 0.85)
    hazard_hint = np.where(hint_correct, labels, rng.choice(CLASSES, size=n))

    # quality check result from ingestion
    qc_status = rng.choice(["good", "warning", "bad"], size=n, p=[0.93, 0.05, 0.02])

    # timestamps that match time of day
    hour = np.select([tod == "day", tod == "dusk"], [rng.integers(7, 17, n), rng.integers(17, 19, n)],
                     rng.integers(20, 24, n))
    start = pd.Timestamp("2026-10-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D") \
        + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(rng.integers(0, 3600, n), unit="s")
    vehicle = ["veh" + str(v).zfill(3) for v in rng.integers(1, 9, n)]

    df = pd.DataFrame({
        "clip_id": [f"{prefix}_{i:07d}" for i in range(n)],
        "vehicle_id": vehicle,
        "start_time": start.astype(str),
        "duration_s": 60,
        "time_of_day": tod,
        "weather": weather,
        "site_type": site,
        "hazard_hint": hazard_hint,
        "event_type": event,
        "qc_status": qc_status,
    })
    df["uri"] = "s3://raw/" + df["vehicle_id"] + "/" + df["start_time"].str[:10] + "/" + df["clip_id"] + ".mcap"
    emb_df = pd.DataFrame(emb.round(4), columns=[f"emb_{i}" for i in range(EMB_DIM)])
    df = pd.concat([df, emb_df], axis=1)
    df["label"] = labels
    return df


def make_dataset(pool_hours=100, n_train=3000, n_test=20000, seed=0):
    """pool = unlabelled fleet data, train = current (biased) training set, test = golden test set"""
    n_pool = int(pool_hours * 3600 / 60)
    pool = make_clips(n_pool, seed + 1, world_seed=seed, prefix="pool")
    train = make_clips(n_train, seed + 2, world_seed=seed, biased=True, prefix="train")
    test = make_clips(n_test, seed + 3, world_seed=seed, prefix="test")
    return pool, train, test
