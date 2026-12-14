#!/usr/bin/env python3
"""Build the 500 m model table from the original point-level POI CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


LON_MIN, LON_MAX = 120.330, 120.850
LAT_MIN, LAT_MAX = 31.060, 31.430
LON_STEP, LAT_STEP = 0.00554, 0.00450
CATEGORY_MAPPING = {
    "购物服务": "商业_购物", "餐饮服务": "商业_餐饮", "商务住宅": "商务办公",
    "科教文化服务": "科教文化", "政府机构及社会团体": "公共服务_政府",
    "体育休闲服务": "休闲娱乐", "交通设施服务": "交通设施",
    "风景名胜": "风景名胜", "生活服务": "生活服务",
    "医疗保健服务": "医疗服务", "住宿服务": "住宿服务",
    "金融保险服务": "金融服务",
}
BASE_CATEGORY_COUNTS = [
    "交通设施",
    "休闲娱乐",
    "住宿服务",
    "公共服务_政府",
    "医疗服务",
    "商业_购物",
    "商业_餐饮",
    "商务办公",
    "科教文化",
    "金融服务",
    "风景名胜",
]


def recompute_indices(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in BASE_CATEGORY_COUNTS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing Base-15 category-count columns: {missing}")
    out = df.copy()
    values = out[BASE_CATEGORY_COUNTS].to_numpy(dtype=float)
    totals = values.sum(axis=1)
    proportions = np.divide(
        values,
        totals[:, None],
        out=np.zeros_like(values, dtype=float),
        where=totals[:, None] > 0,
    )
    terms = np.zeros_like(proportions)
    positive = proportions > 0
    terms[positive] = proportions[positive] * np.log(proportions[positive])
    out["功能混合度"] = -terms.sum(axis=1) / np.log(len(BASE_CATEGORY_COUNTS))
    out.loc[totals <= 0, "功能混合度"] = 0.0
    out["服务多样性"] = (values > 0).sum(axis=1) / len(BASE_CATEGORY_COUNTS)
    return out


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.replace(r"\s+", "", regex=True)
    return df


def read_points(directory: Path, *, labeled: bool = False) -> pd.DataFrame:
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No input CSVs in {directory}. See data/README.md.")
    frames = []
    required = {"经度", "纬度"}
    if not labeled:
        required.add("行业大")
    for path in files:
        df = clean_columns(pd.read_csv(path, encoding="utf-8-sig"))
        if labeled and not required.issubset(df):
            # Some cluster lists include a title before the header.
            df = clean_columns(pd.read_csv(path, encoding="utf-8-sig", header=1))
        if not required.issubset(df):
            raise ValueError(f"Missing columns in {path}: {sorted(required.difference(df.columns))}")
        frames.append(df[sorted(required)])
    df = pd.concat(frames, ignore_index=True)
    for col in ("经度", "纬度"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["经度", "纬度"])


def assign_grid(df: pd.DataFrame) -> pd.DataFrame:
    lon_bins = np.arange(LON_MIN, LON_MAX + LON_STEP, LON_STEP)
    lat_bins = np.arange(LAT_MIN, LAT_MAX + LAT_STEP, LAT_STEP)
    out = df.copy()
    out["lon_idx"] = np.digitize(out["经度"], lon_bins) - 1
    out["lat_idx"] = np.digitize(out["纬度"], lat_bins) - 1
    valid = (
        out["lon_idx"].between(0, len(lon_bins) - 2)
        & out["lat_idx"].between(0, len(lat_bins) - 2)
    )
    out = out.loc[valid].copy()
    out["grid_id"] = out["lon_idx"].astype(str) + "_" + out["lat_idx"].astype(str)
    return out


def build(raw_dir: Path, output_path: Path) -> None:
    env = assign_grid(read_points(raw_dir / "environment_poi"))
    clusters = assign_grid(read_points(raw_dir / "cluster_poi", labeled=True))
    if env.empty or clusters.empty:
        raise ValueError("No usable points in one of the layers. Check the grid extent and coordinates.")
    env["功能类别"] = env["行业大"].map(CATEGORY_MAPPING).fillna("其他")
    counts = env.groupby(["grid_id", "功能类别"]).size().unstack(fill_value=0)
    features = counts.reindex(columns=BASE_CATEGORY_COUNTS, fill_value=0).copy()
    features["POI总量"] = counts.sum(axis=1)
    features = recompute_indices(features)
    features["商业密度"] = features["商业_购物"] + features["商业_餐饮"]
    features["lon_idx"] = features.index.str.split("_").str[0].astype(int)
    features["lat_idx"] = features.index.str.split("_").str[1].astype(int)
    features["center_lon"] = LON_MIN + (features["lon_idx"] + 0.5) * LON_STEP
    features["center_lat"] = LAT_MIN + (features["lat_idx"] + 0.5) * LAT_STEP
    features["is_cluster"] = features.index.isin(clusters["grid_id"].unique()).astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.reset_index().to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(features)} grids to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the 500 m SNE-GBDT dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/grid_features_labeled_500m.csv")
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    try:
        build(arguments.raw_dir, arguments.output)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
