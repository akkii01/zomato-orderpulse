"""Leakage-Free Time-Based Rolling Features & merge_asof Rider Speed (PRD Sec 6.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

IST_NS = "datetime64[ns, Asia/Kolkata]"


def add_rolling_and_asof_features(
    orders: pd.DataFrame,
    pings: pd.DataFrame,
    tickets: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly past rolling kitchen load, zone density, rider speed & 30d refunds."""
    df = orders.copy()
    df["order_placed_at"] = pd.to_datetime(df["order_placed_at"]).astype(IST_NS)
    df = df.sort_values("order_placed_at").reset_index(drop=True)
    df["_row_idx"] = np.arange(len(df), dtype=np.int64)

    # 1. Trailing 30-min kitchen load per restaurant (closed='left' -> zero leakage)
    rest_idx = df.set_index("order_placed_at")
    k_load = (
        rest_idx.groupby("restaurant_id", observed=True)["_row_idx"]
        .rolling("30min", closed="left")
        .count()
        .reset_index(level=0, drop=True)
    )
    df["kitchen_load_30m"] = k_load.to_numpy(dtype=np.float32)
    df["kitchen_load_30m"] = df["kitchen_load_30m"].fillna(0.0).astype(np.float32)

    # 2. Trailing 60-min zone order density (closed='left' -> zero leakage)
    z_load = (
        rest_idx.groupby("zone_id", observed=True)["_row_idx"]
        .rolling("60min", closed="left")
        .count()
        .reset_index(level=0, drop=True)
    )
    df["zone_orders_60m"] = z_load.to_numpy(dtype=np.float32)
    df["zone_orders_60m"] = df["zone_orders_60m"].fillna(0.0).astype(np.float32)

    # 3. Latest rider speed strictly before order_placed_at via pd.merge_asof
    p_clean = pings[["rider_id", "ping_ts", "speed_kmph"]].copy()
    p_clean["ping_ts"] = pd.to_datetime(p_clean["ping_ts"]).astype(IST_NS)
    p_clean["rider_key"] = p_clean["rider_id"].astype(str)
    p_clean = p_clean.sort_values("ping_ts").reset_index(drop=True)

    df["rider_key"] = df["rider_id"].astype(str)
    merged = pd.merge_asof(
        df.sort_values("order_placed_at"),
        p_clean[["rider_key", "ping_ts", "speed_kmph"]],
        left_on="order_placed_at",
        right_on="ping_ts",
        by="rider_key",
        direction="backward",
        allow_exact_matches=False,
    )
    med_speed = float(p_clean["speed_kmph"].median())
    merged["rider_last_speed_kmph"] = merged["speed_kmph"].fillna(med_speed).astype(np.float32)
    merged = merged.drop(columns=["rider_key", "ping_ts", "speed_kmph", "_row_idx"])

    # 4. Customer rolling 30-day refund claim count strictly before order_placed_at
    cred_tkt = tickets[tickets["resolution"].astype(str).isin(["credit", "refund"])][
        ["customer_id", "created_at"]
    ].copy()
    if not cred_tkt.empty:
        cred_tkt["created_at"] = pd.to_datetime(cred_tkt["created_at"]).astype(IST_NS)
        cred_tkt = cred_tkt.sort_values("created_at")
        cred_tkt["cum_claims"] = cred_tkt.groupby("customer_id").cumcount() + 1
        merged = pd.merge_asof(
            merged.sort_values("order_placed_at"),
            cred_tkt[["customer_id", "created_at", "cum_claims"]],
            left_on="order_placed_at",
            right_on="created_at",
            by="customer_id",
            tolerance=pd.Timedelta("30D"),
            direction="backward",
            allow_exact_matches=False,
        )
        merged["refund_count_30d"] = merged["cum_claims"].fillna(0).astype(np.int16)
        merged = merged.drop(columns=["created_at", "cum_claims"])
    else:
        merged["refund_count_30d"] = np.int16(0)

    return merged.sort_values("order_placed_at").reset_index(drop=True)