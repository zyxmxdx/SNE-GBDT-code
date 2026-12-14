#!/usr/bin/env python3
"""Train the compact Spatial Neighborhood-Enhanced GBDT model (no plots)."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from prepare_data import BASE_CATEGORY_COUNTS, recompute_indices
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight


BASE_FEATURES = [*BASE_CATEGORY_COUNTS, "POI总量", "功能混合度", "商业密度", "服务多样性"]
SEEDS = [42, 2024, 2025, 3407, 1234, 0, 1, 2, 3, 4]
SCRIPT_DIR = Path(__file__).resolve().parent


def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"No grid table at {path}. Supply --data PATH, see data/README.md "
            "for preprocessing, or run python train.py --demo."
        )
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.replace(r"\s+", "", regex=True)
    required = ["grid_id", "lon_idx", "lat_idx", "is_cluster", "POI总量", *BASE_CATEGORY_COUNTS]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df["grid_id"].isna().any() or df["grid_id"].duplicated().any():
        raise ValueError("Every grid_id must be present and unique.")
    for column in required[1:]:
        values = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(values).all() or (values % 1 != 0).any():
            raise ValueError(f"{column} requires finite integers.")
        df[column] = values.astype(int)
    counts = df[BASE_CATEGORY_COUNTS]
    if (counts < 0).any().any() or (counts.sum(axis=1) > df["POI总量"]).any():
        raise ValueError("Category counts must be nonnegative and sum to at most POI总量.")
    if df.duplicated(["lon_idx", "lat_idx"]).any():
        raise ValueError("Grid coordinates must be unique.")
    df = df.loc[df["POI总量"] > 0].reset_index(drop=True)
    if set(df["is_cluster"]) != {0, 1} or df["is_cluster"].value_counts().min() < 7:
        raise ValueError("Use binary is_cluster labels with at least 7 nonempty cells per class.")
    df["商业密度"] = df["商业_购物"] + df["商业_餐饮"]
    return recompute_indices(df)


def demo_data() -> pd.DataFrame:
    """Generate an artificial lattice in memory to test the pipeline."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.poisson(2, (100, 11)), columns=BASE_CATEGORY_COUNTS)
    df["grid_id"] = df.index
    df["lon_idx"], df["lat_idx"] = df.index % 10, df.index // 10
    df["POI总量"] = df[BASE_CATEGORY_COUNTS].sum(axis=1)
    df["商业密度"] = df["商业_购物"] + df["商业_餐饮"]
    df["is_cluster"] = (df["商业密度"] + rng.normal(size=len(df)) > 5).astype(int)
    return recompute_indices(df)


def add_neighborhood_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add max, standard deviation, count, and coverage at radii 1 and 2."""
    values = df[BASE_FEATURES].to_numpy(dtype=np.float32)
    coords = df[["lon_idx", "lat_idx"]].to_numpy(dtype=int)
    lookup = {tuple(coord): row for coord, row in zip(coords, values)}
    new_columns: dict[str, np.ndarray] = {}

    for radius in (1, 2):
        maxima = np.zeros_like(values)
        deviations = np.zeros_like(values)
        counts = np.zeros(len(df), dtype=np.float32)
        for row_index, (lon, lat) in enumerate(coords):
            neighbors = [
                lookup[(lon + dx, lat + dy)]
                for dx in range(-radius, radius + 1)
                for dy in range(-radius, radius + 1)
                if (lon + dx, lat + dy) in lookup
            ]
            if neighbors:
                matrix = np.vstack(neighbors)
                maxima[row_index] = matrix.max(axis=0)
                deviations[row_index] = matrix.std(axis=0)
                counts[row_index] = len(neighbors)

        for feature_index, feature in enumerate(BASE_FEATURES):
            new_columns[f"{feature}_nb_max_r{radius}"] = maxima[:, feature_index]
            new_columns[f"{feature}_nb_std_r{radius}"] = deviations[:, feature_index]
        new_columns[f"neighbor_nonempty_count_r{radius}"] = counts
        new_columns[f"neighbor_coverage_r{radius}"] = counts / (2 * radius + 1) ** 2

    enriched = pd.concat([df, pd.DataFrame(new_columns, index=df.index)], axis=1)
    return enriched, [*BASE_FEATURES, *new_columns]


def make_model(seed: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=120, learning_rate=0.05, max_depth=2, random_state=seed
    )


def best_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    candidates = np.arange(0.05, 0.95 + 1e-12, 0.01)
    scores = [f1_score(labels, probabilities >= value, zero_division=0) for value in candidates]
    index = int(np.argmax(scores))
    return float(candidates[index]), float(scores[index])


def fit(x: np.ndarray, y: np.ndarray, seed: int) -> GradientBoostingClassifier:
    model = make_model(seed)
    model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    return model


def evaluate(x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.20, random_state=seed, stratify=y
    )
    x_train, y_train = x[train_idx], y[train_idx]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_train), dtype=np.float32)
    for tr, val in cv.split(x_train, y_train):
        model = fit(x_train[tr], y_train[tr], seed)
        oof[val] = model.predict_proba(x_train[val])[:, 1]
    threshold, _ = best_threshold(y_train, oof)
    final = fit(x_train, y_train, seed)
    probability = final.predict_proba(x[test_idx])[:, 1]
    predicted = probability >= threshold
    truth = y[test_idx]
    return {
        "seed": seed,
        "ROC-AUC": roc_auc_score(truth, probability),
        "Precision": precision_score(truth, predicted, zero_division=0),
        "Recall": recall_score(truth, predicted, zero_division=0),
        "F1-score": f1_score(truth, predicted, zero_division=0),
        "Threshold": threshold,
    }


def train(df: pd.DataFrame, output_dir: Path, demo: bool) -> None:
    enriched, columns = add_neighborhood_features(df)
    x = enriched[columns].to_numpy(dtype=np.float32)
    y = df["is_cluster"].to_numpy(dtype=int)
    results = pd.DataFrame([evaluate(x, y, seed) for seed in SEEDS])
    means = results.drop(columns="seed").mean().to_dict()
    threshold = means["Threshold"]

    # Full-data scores are for mapping only. Metrics above use held-out samples.
    model = fit(x, y, 42)
    probability = model.predict_proba(x)[:, 1]
    fields = ["grid_id", "lon_idx", "lat_idx", "center_lon", "center_lat", "is_cluster"]
    predictions = df[[col for col in fields if col in df]].copy()
    predictions["probability"] = probability
    predictions["is_potential"] = ((probability >= threshold) & (y == 0)).astype(int)
    summary = {
        "synthetic_demo": demo, "rows": len(df), "features": len(columns),
        "mean_test_metrics": means,
        "potential_cells": int(predictions["is_potential"].sum()),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "by_seed.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"feature": columns, "importance": model.feature_importances_}).sort_values(
        "importance", ascending=False
    ).to_csv(output_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    with (output_dir / "sne_gbdt_model.pkl").open("wb") as file:
        pickle.dump({"model": model, "feature_columns": columns, "threshold": threshold}, file)
    report = json.dumps(summary, indent=2)
    (output_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SNE-GBDT and fit the final mapping model.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data", type=Path, help="Path to a labeled grid CSV.")
    inputs.add_argument("--demo", action="store_true", help="Use a synthetic grid.")
    parser.add_argument("--output", type=Path, help="Directory for local results.")
    args = parser.parse_args()
    source = args.data or SCRIPT_DIR / "data/processed/grid_features_labeled_500m.csv"
    destination = args.output or SCRIPT_DIR / ("outputs/demo" if args.demo else "outputs")
    try:
        train(demo_data() if args.demo else load_data(source), destination, args.demo)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
