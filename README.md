# SNE-GBDT

Spatial Neighborhood Enhanced Gradient Boosting Decision Tree (SNE-GBDT)
identifies grid cells with potential for creative industry activity. This
repository implements the main 500 m model, repeated holdout evaluation and
final prediction workflow. It contains no study datasets, trained weights or
study predictions.

## Try the model

Run the following commands from the repository root with Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --demo
```

The demo generates 100 artificial cells in memory. Its metrics are a software
check only. Results go to `outputs/demo/`. The tested environment used Python
3.10, NumPy 2.2.6, pandas 2.3.3 and scikit-learn 1.7.2.

## Run with your own data

See [input formats](data/README.md) for the grid and point schemas.
If you have a labeled grid table, run

```bash
python train.py --data path/to/grid.csv --output outputs
```

If you have point files in the two folders described in the input guide,
check the study extent and category mapping in `prepare_data.py` first.
Then run

```bash
python prepare_data.py
python train.py
```

## Method

1. Construct 15 predictors from each nonempty cell. Neither the label nor
   creative enterprise counts are predictors.
2. Compute the maximum and population standard deviation for each predictor
   across the 3 × 3 and 5 × 5 windows, including the central cell. Add the
   number and fraction of nonempty cells at both scales. The resulting 79
   features depend only on the built environment.
3. Repeat a stratified 80/20 split for 10 seeds. In each training partition,
   use five-fold stratified out-of-fold probabilities to maximize F1 over
   thresholds 0.05 to 0.95 in steps of 0.01. Ties favor the smaller threshold.
   Fit a class-balanced GBDT on the training partition and evaluate once on
   the held-out partition. Each fit uses 120 trees, depth 2 and learning rate 0.05.
4. Refit on all cells with seed 42. Use the mean of the 10 selected thresholds
   to flag potential cells among those with label 0. Full-data predictions
   are for mapping only.

## Local outputs

| File | Contents |
| --- | --- |
| `by_seed.csv` | Test ROC-AUC, precision, recall, F1 and training-selected threshold for each split |
| `metrics.json` | Mean metrics, mean threshold, sample size and potential cell count |
| `predictions.csv` | Cell IDs, grid coordinates, labels, full-data scores and flags |
| `feature_importance.csv` | Feature importance from the final model |
| `sne_gbdt_model.pkl` | Fitted model, ordered feature names and mapping threshold |

Keep inputs and outputs local. The repository tracks only the two scripts,
the dependency list, the two README files and the Git ignore rules.
The original study inputs and row order are needed to reproduce the reported
values. Baseline comparisons, sensitivity experiments and figure generation
are outside this implementation.
