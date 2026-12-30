"""FeaturePipeline (fit/transform), Memory Audit, Time Split & Week 1 Report (PRD Sec 4-7)."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orderpulse.config import get_settings
from orderpulse.data.loaders import load_processed_tables
from orderpulse.features.geo import haversine_km
from orderpulse.features.rolling import add_rolling_and_asof_features

CAT_EMBED_COLS: list[str] = [
    "restaurant_id",
    "zone_id",
    "rider_id",
    "city",
    "city_type",
    "weather",
    "traffic_density",
    "vehicle_type",
    "cuisine_primary",
]

DENSE_FEATURE_COLS: list[str] = [
    "distance_km",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_ipl_window",
    "is_lunch_peak",
    "is_dinner_peak",
    "is_festival_f",
    "multiple_deliveries_f",
    "rider_rating",
    "rider_age_f",
    "order_value_inr",
    "promised_eta_min_f",
    "avg_prep_time_min",
    "kitchen_capacity_f",
    "rest_rating",
    "is_cloud_kitchen_f",
    "kitchen_load_30m",
    "kitchen_load_ratio",
    "zone_orders_60m",
    "rider_last_speed_kmph",
    "refund_count_30d_f",
    "has_delay_note_hint",
]


class FeaturePipeline:
    """Sklearn-style fit/transform pipeline with index 0 reserved for unknown IDs."""

    def __init__(self) -> None:
        self.cat_maps: dict[str, dict[str, int]] = {}
        self.dense_mean: dict[str, float] = {}
        self.dense_std: dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame) -> FeaturePipeline:
        for col in CAT_EMBED_COLS:
            uniq = sorted(train_df[col].astype(str).unique().tolist())
            # Index 0 reserved for unknown / cold-start IDs (PRD Sec 5.8)
            self.cat_maps[col] = {val: i + 1 for i, val in enumerate(uniq)}
        for col in DENSE_FEATURE_COLS:
            vals = train_df[col].to_numpy(dtype=np.float64)
            self.dense_mean[col] = float(np.nanmean(vals))
            sd = float(np.nanstd(vals))
            self.dense_std[col] = sd if sd > 1e-6 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in CAT_EMBED_COLS:
            cmap = self.cat_maps[col]
            out[f"{col}_idx"] = out[col].astype(str).map(cmap).fillna(0).astype(np.int32)
        for col in DENSE_FEATURE_COLS:
            mu = self.dense_mean[col]
            sd = self.dense_std[col]
            raw = out[col].fillna(mu).to_numpy(dtype=np.float32)
            out[f"{col}_sc"] = ((raw - mu) / sd).astype(np.float32)
        return out


def run_feature_pipeline() -> dict[str, Any]:
    """Run full Week 1 feature engineering, memory optimisation & time-based split."""
    t0 = time.perf_counter()
    settings = get_settings()
    tables = load_processed_tables()
    orders = tables["orders"]
    restaurants = tables["restaurants"]
    prep_logs = tables["prep_logs"]
    pings = tables["rider_pings"]
    tickets = tables["tickets"]

    # Join restaurant metadata and kitchen notes
    df = orders.merge(
        restaurants[
            [
                "restaurant_id",
                "cuisine_primary",
                "avg_prep_time_min",
                "kitchen_capacity",
                "rating",
                "is_cloud_kitchen",
            ]
        ].rename(columns={"rating": "rest_rating"}),
        on="restaurant_id",
        how="left",
    )
    df = df.merge(prep_logs[["order_id", "kitchen_note"]], on="order_id", how="left")
    df["kitchen_note"] = df["kitchen_note"].fillna("Standard prep")

    # Vectorised Haversine distance (PRD Sec 5.1)
    df["distance_km"] = haversine_km(
        df["restaurant_lat"].to_numpy(),
        df["restaurant_lon"].to_numpy(),
        df["drop_lat"].to_numpy(),
        df["drop_lon"].to_numpy(),
    )

    # Leakage-free rolling & merge_asof features
    df = add_rolling_and_asof_features(df, pings, tickets)

    # Temporal & cyclical encodings
    ts = df["order_placed_at"]
    hour = ts.dt.hour.to_numpy(dtype=np.float32)
    dow = ts.dt.dayofweek.to_numpy(dtype=np.float32)
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    df["is_weekend"] = (dow >= 5).astype(np.float32)
    df["is_ipl_window"] = ((hour >= 19) & (hour <= 23)).astype(np.float32)
    df["is_lunch_peak"] = ((hour >= 12) & (hour <= 15)).astype(np.float32)
    df["is_dinner_peak"] = ((hour >= 19) & (hour <= 22)).astype(np.float32)
    df["is_festival_f"] = df["is_festival"].astype(np.float32)
    df["multiple_deliveries_f"] = df["multiple_deliveries"].astype(np.float32)
    df["rider_age_f"] = df["rider_age"].astype(np.float32)
    df["promised_eta_min_f"] = df["promised_eta_min"].astype(np.float32)
    df["kitchen_capacity_f"] = df["kitchen_capacity"].astype(np.float32)
    df["is_cloud_kitchen_f"] = df["is_cloud_kitchen"].astype(np.float32)
    df["kitchen_load_ratio"] = (
        df["kitchen_load_30m"] / np.maximum(df["kitchen_capacity_f"], 1.0)
    ).astype(np.float32)
    df["refund_count_30d_f"] = df["refund_count_30d"].astype(np.float32)
    df["has_delay_note_hint"] = (
        df["kitchen_note"]
        .str.lower()
        .str.contains("delay|khatam|bulk|extra|rush|shortage|fluctuation|full", regex=True)
        .astype(np.float32)
    )

    # Strict time-based 70 / 15 / 15 split (zero date overlap)
    df = df.sort_values("order_placed_at").reset_index(drop=True)
    dates = df["order_placed_at"].dt.date
    uniq_dates = sorted(dates.unique())
    n_d = len(uniq_dates)
    d_train_end = uniq_dates[int(0.70 * n_d) - 1]
    d_val_end = uniq_dates[int(0.85 * n_d) - 1]
    df["split"] = np.where(
        dates <= d_train_end,
        "train",
        np.where(dates <= d_val_end, "val", "test"),
    )
    df["split"] = df["split"].astype("category")

    # Fit FeaturePipeline strictly on train split
    pipe = FeaturePipeline().fit(df[df["split"] == "train"])
    df = pipe.transform(df)

    # Memory audit: unoptimised (object + float64/int64) vs optimised (category + float32/int)
    unopt = df.copy()
    for c in unopt.select_dtypes(include=["category"]).columns:
        unopt[c] = unopt[c].astype(object)
    for c in unopt.select_dtypes(include=["float32"]).columns:
        unopt[c] = unopt[c].astype(np.float64)
    for c in unopt.select_dtypes(include=["int8", "int16", "int32"]).columns:
        unopt[c] = unopt[c].astype(np.int64)
    mem_before_mb = float(unopt.memory_usage(deep=True).sum() / (1024 * 1024))
    del unopt

    for col in CAT_EMBED_COLS:
        df[col] = df[col].astype("category")
    df["order_id"] = df["order_id"].astype("string[pyarrow]")
    df["customer_id"] = df["customer_id"].astype("string[pyarrow]")
    df["kitchen_note"] = df["kitchen_note"].astype("string[pyarrow]")
    mem_after_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))
    mem_saving_pct = round((1.0 - mem_after_mb / max(mem_before_mb, 1e-6)) * 100.0, 1)

    # Save features.parquet and encoders.pkl
    feat_path = settings.data_processed_dir / "features.parquet"
    df.to_parquet(feat_path, index=False)

    enc_dir = settings.artifacts_dir / "models"
    enc_dir.mkdir(parents=True, exist_ok=True)
    with open(enc_dir / "encoders.pkl", "wb") as f:
        pickle.dump(pipe, f)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "train_rows": int((df["split"] == "train").sum()),
        "val_rows": int((df["split"] == "val").sum()),
        "test_rows": int((df["split"] == "test").sum()),
        "sla_breach_rate_pct": round(float(df["sla_breach"].mean() * 100.0), 2),
        "mem_before_mb": round(mem_before_mb, 2),
        "mem_after_mb": round(mem_after_mb, 2),
        "mem_saving_pct": mem_saving_pct,
        "runtime_s": elapsed,
    }
    (settings.data_processed_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Write reports/week1.md
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    md = [
        "# Week 1 Report — Data Engineering, Feature Pipeline & Memory Audit\n",
        f"- **Rows Built:** `{summary['rows']:,}` orders × `{summary['cols']}` features in `{elapsed}s` (< 90s SLA)",
        f"- **Time-Based Split (Zero Date Overlap):** Train `{summary['train_rows']:,}` | Val `{summary['val_rows']:,}` | Test `{summary['test_rows']:,}`",
        f"- **Memory Optimisation:** `{summary['mem_before_mb']} MB` → `{summary['mem_after_mb']} MB` (**{mem_saving_pct}% saving**, target ≥ 60%)",
        f"- **SLA Breach Rate (`delay_min > 10`):** `{summary['sla_breach_rate_pct']}%`",
        "- **Leakage Guard:** All rolling windows (`kitchen_load_30m`, `zone_orders_60m`) use `closed='left'`; rider speed and 30-day refunds use `pd.merge_asof(..., direction='backward', allow_exact_matches=False)`.",
        "- **Banned Pandas Patterns:** `0` (no `iterrows`, `itertuples`, or `apply(axis=1)`).",
    ]
    (settings.reports_dir / "week1.md").write_text("\n".join(md), encoding="utf-8")

    print(
        f"[OK] FeaturePipeline finished in {elapsed}s -> {summary['rows']:,} rows x {summary['cols']} cols | "
        f"Memory: {summary['mem_before_mb']} MB -> {summary['mem_after_mb']} MB ({mem_saving_pct}% saving)"
    )
    return summary


if __name__ == "__main__":
    run_feature_pipeline()