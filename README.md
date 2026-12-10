# Data Selection for the Data Flywheel (Task 6)

The fleet records 10,000 hours of new data, but we can only label 100 hours. This project picks **which** 100 hours to label, so the model improves the most for the money spent on labelling.

## Deliverables

| Deliverable | File |
| --- | --- |
| Technical design (architecture diagram) | [deliverables/Architectural_Diagram.jpg](deliverables/Architectural_Diagram.jpg) |
| Design document | [deliverables/Design_Document.docx](deliverables/Design_Document.docx) |
| Presentation | [deliverables/Presentation.pptx](deliverables/Presentation.pptx) |
| Practical implementation (data selection) | This repository, described below |

## Project structure

```
model_training/                 Step 1: the current model
    generate_training_data.py   creates train.csv (biased: 93% daytime, no quarry) and test.csv
    train_model.py              trains the model once and saves model.pkl
fleet_data/                     Step 2: new fleet data to select from
    generate_fleet_data.py      creates pool.csv (10,000 h, no labels) + pool_true_labels.csv
data_selection.ipynb            Step 3: load model -> score clips -> select 100 h -> save (main flow)
selection_core.py               the logic used by the notebook: model, 4 signals, selection rules
simulate.py                     proof: does it beat random selection? (active-learning loop)
test_selection.py               tests (pytest)
config.yaml                     weights, budget and rules
output/                         selected_clips.csv, summary.json, simulation results
synthetic.py                    shared code that makes the fake data
```

The model is **trained once and saved** (`model.pkl`), then only loaded in the notebook, the same way a deployed model is reused in a real pipeline. When new labelled data arrives, re-run `train_model.py`.

## Setup and run

```bash
python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements.txt

python model_training/generate_training_data.py
python model_training/train_model.py
python fleet_data/generate_fleet_data.py        # 10,000 h (~200 MB, not in git); add --hours 100 for a quick run
jupyter notebook data_selection.ipynb           # run all cells
python simulate.py                              # optional, ~10 min
pytest -q
```
**Example input:** `model_training/train.csv`, `fleet_data/pool.csv` (generated). 
**Example output:** `output/selected_clips.csv` (ranked clips with scores and a reason for each) and `output/summary.json`.

## How a clip is scored

Every clip gets 4 signals, each 0 to 1:

| Signal | Question | How |
| --- | --- | --- |
| Uncertainty | Is the model confused? | 5 models trained on bootstrap samples; BALD = how much they disagree |
| Rarity | Is this scenario rare in training data? | -log(frequency of `time\|weather\|site` in the training set) |
| Novelty | Does it look different from training data? | Average distance to the 10 nearest training clips (embeddings) |
| Events | Was it safety-relevant? | Safety stop / takeover / hard brake from the vehicle |

`value_score = 0.40*uncertainty + 0.25*rarity + 0.20*novelty + 0.15*events`

## Design decisions

**Why 5 models of the same type?** On scenes the model knows well, all 5 agree. On scenes it has rarely seen (night, quarry), each has learned something slightly different, so they disagree. That disagreement shows where labels will help.

**Why logistic regression?** It is fast and runs on a laptop, and it gives probabilities. In production this would be the real detector (e.g. YOLO), with MC dropout instead of 5 separately trained models to keep it cheap. Only the model part changes.

## How the 100-hour labelling budget is filled

| Part | Share | Rule |
| --- | --- | --- |
| Ranked | 70% | Highest score first, but: no near-duplicate clips, no scenario above 15%, no predicted class above 35% |
| Targeted | 20% | Weak slices from the last evaluation: night, dust, person |
| Random | 10% | Unbiased check; catches problems no signal sees |

The 100 hours is an upper limit: clips are added until the next one would go over it.

## Results

**Current model** (`train_model.py`):
- Test accuracy: 0.87.
- Night accuracy: 0.75.
- Quarry accuracy: 0.25 (the model has never seen a quarry site).
- Person recall: 0.73.

**Selection on 10,000 h**:

| | Whole pool | Selected 100 h |
| --- | --- | --- |
| Clips with a person | 3.0% | 19.0% |
| Clips the current model gets wrong | 12.8% | 65.3% |
| Quarry clips | 5.0% | 47.0% |
| Clips with a safety event | 3.7% | 55.7% |

The true labels are only used for this check after selection, never for selecting.

**Active-learning simulation** (`simulate.py`):
- Each round: select 1% → "label" it (the true labels stand in for the labelling team) → retrain → test.
- Results are averaged over 3 seeds on a 1,000 h pool.
- The pool stays fixed across rounds to keep it simple. In production, each round would run on newly recorded fleet data.

![learning curves](output/simulation/learning_curves.png)

| After 4 rounds | Accuracy | Macro F1 | Person recall | Night acc. | Quarry acc. |
| --- | --- | --- | --- | --- | --- |
| Random | 0.917 | 0.834 | 0.659 | 0.788 | 0.908 |
| Uncertainty only | 0.921 | 0.841 | 0.674 | 0.795 | 0.916 |
| **My approach** | 0.918 | 0.834 | **0.762** | 0.784 | **0.918** |

**About +10 points of person recall** over random, which is the most important metric for safety. The trade-off is slightly lower night accuracy (about 0.5 point below random, 1 point below uncertainty-only). The weights in `config.yaml` control this balance, and the simulation can test any change first.

## Assumptions

- **Synthetic data.** It is generated to have real fleet problems:
    - rare night, dust and fog scenes;
    - ~3% of clips contain people;
    - a mostly daytime training set;
    - a new site type missing from training.

  An embedding (32 numbers) stands in for the output of a feature extractor.
- **Clip-level labels.** Each clip has one label (main object) instead of bounding boxes.
- **Scale.** At larger scale, scoring can run in parallel (Spark / AWS Batch), since each clip is scored independently.
