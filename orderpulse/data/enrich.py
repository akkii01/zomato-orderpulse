"""Week 1: Vectorised 6-Table Data Package Builder (PRD Section 4.2 & 4.4)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from orderpulse.config import (
    CITIES,
    CITY_CODES,
    CITY_COORDS,
    CITY_TYPES,
    CUISINES,
    TRAFFIC_LEVELS,
    VEHICLE_TYPES,
    WEATHER_TYPES,
    get_settings,
)

KITCHEN_NOTES_NORMAL: tuple[str, ...] = (
    "Order packed fresh, ready on time",
    "Standard prep, handed to rider",
    "No issues in kitchen",
    "Packed with extra cutlery",
    "Normal evening rush",
)

KITCHEN_NOTES_DELAY: tuple[str, ...] = (
    "Biryani batch delayed, 2 large party orders ahead",
    "gas khatam, 10 min extra lagega",
    "bulk order ahead, 15 min prep delay",
    "tandoor full hai, thoda time lagega",
    "heavy rain power fluctuation in kitchen",
    "IPL rush, 12 orders queued on counter",
    "packaging container shortage, repacking",
    "chef short-staffed during festival peak",
)

TICKET_TEMPLATES: dict[str, tuple[str, ...]] = {
    "late_delivery": (
        "Order {delay} min late hai aur rider call nahi utha raha. Kya scene hai?",
        "bhai {delay} min ho gaye, order kab aayega??",
        "My {dish} order is {delay} minutes past promised ETA, please check.",
        "Too much delay ({delay} min late), guests aa gaye hain, jaldi bhejo.",
    ),
    "cold_food": (
        "bhai {delay} min ho gaye, khana thanda aaya, refund chahiye",
        "{dish} was completely cold when it arrived after {delay} min delay.",
        "Khana bilkul thanda tha aur late bhi aaya, need compensation.",
    ),
    "spillage": (
        "{dish} gravy spilled in the bag, packaging torn. Want refund.",
        "Pura {dish} gir gaya bag mein, spilled completely.",
    ),
    "missing_item": (
        "Missing item from my {dish} order, side dish nahi aaya.",
        "One item is missing in the delivered packet, please refund.",
    ),
    "wrong_order": (
        "Wrong order delivered! Ordered {dish} but received something else.",
        "Galat order aa gaya bhai, ye mera {dish} nahi hai.",
    ),
    "refund_abuse": (
        "Order late hai full refund do warna cancel kar dunga.",
        "Food was bad, want full paisa wapas immediately.",
    ),
}


def _haversine_np(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorised Haversine distance in km (PRD Section 5.1)."""
    r_earth = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_raw_and_enriched_tables() -> dict[str, Path]:
    """Build all core tables in data/processed/ deterministically (seeded rng=42)."""
    t0 = time.perf_counter()
    settings = get_settings()
    rng = np.random.default_rng(settings.seed)
    proc_dir = settings.data_processed_dir
    proc_dir.mkdir(parents=True, exist_ok=True)

    n = settings.n_orders
    n_rest = 1_200
    n_riders = 1_320
    n_customers = 9_000

    # 1. Restaurants table
    rest_ids = np.array([f"RST-{i + 1:05d}" for i in range(n_rest)])
    rest_cities = rng.choice(CITIES, size=n_rest, p=[0.22, 0.20, 0.18, 0.12, 0.09, 0.07, 0.06, 0.06])
    rest_cuisines = rng.choice(CUISINES, size=n_rest)
    rest_avg_prep = rng.uniform(10.0, 26.0, size=n_rest).astype(np.float32)
    rest_cap = rng.integers(4, 18, size=n_rest, dtype=np.int16)
    rest_rating = np.clip(rng.normal(4.15, 0.42, size=n_rest), 2.5, 5.0).round(2).astype(np.float32)
    rest_cloud = rng.random(n_rest) < 0.28

    base_lat = np.array([CITY_COORDS[c][0] for c in rest_cities], dtype=np.float32)
    base_lon = np.array([CITY_COORDS[c][1] for c in rest_cities], dtype=np.float32)
    rest_lat = (base_lat + rng.normal(0.0, 0.055, size=n_rest)).astype(np.float32)
    rest_lon = (base_lon + rng.normal(0.0, 0.055, size=n_rest)).astype(np.float32)

    # Map (city, lat/lon grid) -> ~180 zone_ids
    lat_bin = np.clip(np.floor((rest_lat - base_lat + 0.12) / 0.05).astype(int), 0, 4)
    lon_bin = np.clip(np.floor((rest_lon - base_lon + 0.12) / 0.05).astype(int), 0, 4)
    zone_num = (lat_bin * 5 + lon_bin) % 22 + 1
    rest_zones = np.array([f"{CITY_CODES[c]}-Z{z:02d}" for c, z in zip(rest_cities, zone_num)])

    restaurants_df = pd.DataFrame(
        {
            "restaurant_id": rest_ids,
            "city": pd.Categorical(rest_cities),
            "zone_id": pd.Categorical(rest_zones),
            "cuisine_primary": pd.Categorical(rest_cuisines),
            "avg_prep_time_min": rest_avg_prep,
            "kitchen_capacity": rest_cap,
            "rating": rest_rating,
            "is_cloud_kitchen": rest_cloud,
            "restaurant_lat": rest_lat,
            "restaurant_lon": rest_lon,
        }
    )

    # 2. Orders table (90-day span: Jun 1 -> Aug 29, 2024, covering monsoon + festivals)
    rest_idx = rng.integers(0, n_rest, size=n)
    rider_idx = rng.integers(0, n_riders, size=n)
    cust_idx = rng.integers(0, n_customers, size=n)

    day_offsets = rng.integers(0, 90, size=n)
    # Realistic lunch (12-15) & dinner/IPL (19-23) hour distribution
    hour_probs = np.array(
        [
            0.01, 0.005, 0.005, 0.005, 0.005, 0.005, 0.01, 0.015, 0.025, 0.03,
            0.035, 0.05, 0.08, 0.09, 0.07, 0.04, 0.035, 0.04, 0.06, 0.095,
            0.115, 0.095, 0.055, 0.025,
        ]
    )
    hour_probs /= hour_probs.sum()
    hours = rng.choice(np.arange(24), size=n, p=hour_probs)
    mins = rng.integers(0, 60, size=n)

    base_ts = pd.Timestamp("2024-06-01 00:00:00", tz="Asia/Kolkata")
    placed_at = base_ts + pd.to_timedelta(day_offsets * 1440 + hours * 60 + mins, unit="m")

    o_city = rest_cities[rest_idx]
    o_zone = rest_zones[rest_idx]
    o_rlat = rest_lat[rest_idx]
    o_rlon = rest_lon[rest_idx]
    o_dlat = (o_rlat + rng.normal(0.0, 0.028, size=n)).astype(np.float32)
    o_dlon = (o_rlon + rng.normal(0.0, 0.028, size=n)).astype(np.float32)
    dist_km = np.clip(_haversine_np(o_rlat, o_rlon, o_dlat, o_dlon), 0.5, 16.0).astype(np.float32)

    o_city_type = rng.choice(CITY_TYPES, size=n, p=[0.65, 0.25, 0.10])
    o_weather = rng.choice(WEATHER_TYPES, size=n, p=[0.28, 0.20, 0.15, 0.12, 0.17, 0.08])
    o_traffic = rng.choice(TRAFFIC_LEVELS, size=n, p=[0.24, 0.30, 0.26, 0.20])
    o_vehicle = rng.choice(VEHICLE_TYPES, size=n, p=[0.52, 0.32, 0.12, 0.04])
    o_mult = rng.choice(np.array([0, 1, 2, 3], dtype=np.int8), size=n, p=[0.42, 0.40, 0.14, 0.04])
    o_fest = (day_offsets % 18 == 0) | (rng.random(n) < 0.035)
    o_rider_rating = np.clip(rng.normal(4.55, 0.38, size=n), 2.5, 5.0).round(2).astype(np.float32)
    o_rider_age = rng.integers(20, 42, size=n, dtype=np.int8)

    # Order value (log-normal, median ~380, tail up to 4500)
    o_value = np.clip(rng.lognormal(mean=np.log(380.0), sigma=0.52, size=n), 120.0, 4500.0).round(0).astype(np.float32)

    # Promised ETA (PRD Section 4.4 exact formula)
    city_base = np.select(
        [o_city_type == "Metropolitan", o_city_type == "Urban"],
        [10.0, 12.0],
        default=16.0,
    )
    promised_eta = np.clip(np.round(8.0 + 2.6 * dist_km + city_base), 20, 55).astype(np.int16)

    # Physics-faithful actual_delivery_min driven by distance, prep, weather, traffic, festival, IPL, batching
    w_pen = pd.Series(o_weather).map(
        {"Sunny": 0.0, "Cloudy": 1.5, "Windy": 2.0, "Fog": 5.5, "Stormy": 9.5, "Sandstorms": 6.5}
    ).to_numpy(dtype=np.float32)
    t_pen = pd.Series(o_traffic).map(
        {"Low": -2.0, "Medium": 1.5, "High": 6.0, "Jam": 11.5}
    ).to_numpy(dtype=np.float32)
    v_pen = pd.Series(o_vehicle).map(
        {"motorcycle": 0.0, "scooter": 1.0, "electric_scooter": 1.5, "bicycle": 5.0}
    ).to_numpy(dtype=np.float32)
    is_ipl = ((hours >= 19) & (hours <= 23)).astype(np.float32)
    prep_base = rest_avg_prep[rest_idx]
    is_delay_note = (rng.random(n) < np.clip(0.08 + 0.14 * (o_weather == "Stormy") + 0.18 * o_fest + 0.08 * is_ipl, 0.0, 0.75))
    note_extra_min = np.where(is_delay_note, rng.uniform(5.0, 13.0, size=n), 0.0).astype(np.float32)

    actual_min_f = (
        6.0
        + 0.48 * prep_base
        + 2.35 * dist_km
        + w_pen
        + t_pen
        + v_pen
        + 3.2 * o_mult
        + 7.5 * o_fest.astype(np.float32)
        + 2.8 * is_ipl
        + note_extra_min
        + rng.normal(0.0, 2.3, size=n)
    )
    actual_min = np.clip(np.round(actual_min_f), 12, 95).astype(np.int16)
    delay_min = (actual_min - promised_eta).astype(np.int16)

    # Pickup & prep timestamps
    prep_dur = np.clip(prep_base * 0.65 + note_extra_min + rng.uniform(1.0, 4.0, size=n), 6.0, 45.0)
    picked_up_at = placed_at + pd.to_timedelta(np.round(prep_dur), unit="m")
    accepted_at = placed_at + pd.to_timedelta(rng.uniform(0.5, 3.0, size=n), unit="m")
    food_ready_at = picked_up_at - pd.to_timedelta(rng.uniform(1.0, 6.0, size=n), unit="m")
    # 3% missing food_ready_at (merchant forgot to tap)
    miss_ready = rng.random(n) < 0.03
    food_ready_series = pd.Series(food_ready_at)
    food_ready_series.loc[miss_ready] = pd.NaT

    date_str = placed_at.strftime("%Y%m%d")
    city_code_arr = np.array([CITY_CODES[c] for c in o_city])
    order_ids = np.array([f"ZMT-{cc}-{ds}-{i + 1:06d}" for i, (cc, ds) in enumerate(zip(city_code_arr, date_str))])
    cust_ids = np.array([f"CUS-{10000000 + int(c)}" for c in cust_idx])
    rider_ids = np.array([f"RDR-{int(r) + 1:04d}" for r in rider_idx])

    orders_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_id": cust_ids,
            "restaurant_id": pd.Categorical(rest_ids[rest_idx]),
            "zone_id": pd.Categorical(o_zone),
            "rider_id": pd.Categorical(rider_ids),
            "city": pd.Categorical(o_city),
            "city_type": pd.Categorical(o_city_type),
            "order_placed_at": placed_at,
            "picked_up_at": picked_up_at,
            "restaurant_lat": o_rlat,
            "restaurant_lon": o_rlon,
            "drop_lat": o_dlat,
            "drop_lon": o_dlon,
            "weather": pd.Categorical(o_weather),
            "traffic_density": pd.Categorical(o_traffic, categories=list(TRAFFIC_LEVELS), ordered=True),
            "vehicle_type": pd.Categorical(o_vehicle),
            "multiple_deliveries": o_mult,
            "is_festival": o_fest.astype(bool),
            "rider_rating": o_rider_rating,
            "rider_age": o_rider_age,
            "order_value_inr": o_value,
            "promised_eta_min": promised_eta,
            "actual_delivery_min": actual_min,
            "delay_min": delay_min,
            "sla_breach": (delay_min > 10).astype(np.int8),
        }
    )

    # 3. Prep logs table
    notes_arr = np.where(
        is_delay_note,
        rng.choice(KITCHEN_NOTES_DELAY, size=n),
        rng.choice(KITCHEN_NOTES_NORMAL, size=n),
    )
    prep_logs_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "accepted_at": accepted_at,
            "food_ready_at": food_ready_series.to_numpy(),
            "kitchen_note": notes_arr,
        }
    )

    # 4. Rider pings table (4 pings per order = ~182k rows; 1% GPS jump outliers)
    n_pings_per = 4
    p_fracs = np.tile(np.array([0.15, 0.45, 0.75, 0.95], dtype=np.float32), n)
    o_rep = np.repeat(np.arange(n), n_pings_per)
    trip_min = np.maximum((actual_min[o_rep] - prep_dur[o_rep]), 5.0)
    ping_ts = picked_up_at[o_rep] + pd.to_timedelta(p_fracs * trip_min, unit="m")
    p_lat = (o_rlat[o_rep] + p_fracs * (o_dlat[o_rep] - o_rlat[o_rep]) + rng.normal(0.0, 0.00015, size=len(o_rep))).astype(np.float32)
    p_lon = (o_rlon[o_rep] + p_fracs * (o_dlon[o_rep] - o_rlon[o_rep]) + rng.normal(0.0, 0.00015, size=len(o_rep))).astype(np.float32)
    # 1% GPS jump outliers
    jump_mask = rng.random(len(o_rep)) < 0.01
    p_lat[jump_mask] += 0.03
    base_spd = np.clip((dist_km[o_rep] / (trip_min / 60.0)) + rng.normal(0.0, 3.0, size=len(o_rep)), 4.0, 80.0).astype(np.float32)

    rider_pings_df = pd.DataFrame(
        {
            "order_id": order_ids[o_rep],
            "rider_id": pd.Categorical(rider_ids[o_rep]),
            "ping_ts": ping_ts,
            "lat": p_lat,
            "lon": p_lon,
            "speed_kmph": base_spd,
        }
    )

    # 5. Support tickets (~6,000 English/Hinglish tickets)
    ticket_logit = (delay_min.astype(np.float64) - 14.0) / 4.5
    p_ticket = 1.0 / (1.0 + np.exp(-np.clip(ticket_logit, -10.0, 10.0)))
    p_ticket = np.where(o_weather == "Stormy", np.minimum(p_ticket * 1.4, 0.85), p_ticket)
    p_ticket *= 0.28  # calibrate to ~6,000 tickets
    has_ticket = rng.random(n) < p_ticket
    t_idx = np.where(has_ticket)[0]
    n_t = len(t_idx)

    t_intents = rng.choice(
        ["late_delivery", "cold_food", "spillage", "missing_item", "wrong_order", "refund_abuse"],
        size=n_t,
        p=[0.42, 0.24, 0.12, 0.10, 0.06, 0.06],
    )
    t_gold = rng.random(n_t) < 0.32
    t_delay = np.maximum(delay_min[t_idx], 1)
    t_dish = rest_cuisines[rest_idx[t_idx]]
    t_msgs = [
        str(rng.choice(TICKET_TEMPLATES[intent])).format(delay=int(d), dish=str(dish))
        for intent, d, dish in zip(t_intents, t_delay, t_dish)
    ]
    t_res = np.where(
        t_intents == "refund_abuse",
        "escalated",
        np.where(t_delay > 15, "credit", "apology"),
    )
    t_cred = np.where(
        t_res == "credit",
        np.minimum(np.round(o_value[t_idx] * 0.20), np.where(t_gold, 250.0, 150.0)),
        0.0,
    ).astype(np.float32)
    t_csat = pd.array(rng.integers(2, 6, size=n_t), dtype="Int8")
    t_csat[rng.random(n_t) < 0.40] = pd.NA

    tickets_df = pd.DataFrame(
        {
            "ticket_id": [f"TKT-{10000000 + i}" for i in range(n_t)],
            "order_id": order_ids[t_idx],
            "customer_id": cust_ids[t_idx],
            "is_gold_member": t_gold,
            "created_at": placed_at[t_idx] + pd.to_timedelta(actual_min[t_idx] + 5, unit="m"),
            "message": t_msgs,
            "intent": pd.Categorical(t_intents),
            "resolution": pd.Categorical(t_res),
            "credit_inr": t_cred,
            "csat": t_csat,
        }
    )

    # Save all 5 tables
    paths = {
        "orders": proc_dir / "orders.parquet",
        "restaurants": proc_dir / "restaurants.parquet",
        "prep_logs": proc_dir / "prep_logs.parquet",
        "rider_pings": proc_dir / "rider_pings.parquet",
        "tickets": proc_dir / "tickets.parquet",
    }
    orders_df.to_parquet(paths["orders"], index=False)
    restaurants_df.to_parquet(paths["restaurants"], index=False)
    prep_logs_df.to_parquet(paths["prep_logs"], index=False)
    rider_pings_df.to_parquet(paths["rider_pings"], index=False)
    tickets_df.to_parquet(paths["tickets"], index=False)

    breach_rate = float(orders_df["sla_breach"].mean() * 100.0)
    print(
        f"[OK] Built 5 enriched tables in {time.perf_counter() - t0:.2f}s -> "
        f"orders={len(orders_df):,} (SLA breach={breach_rate:.1f}%), "
        f"restaurants={len(restaurants_df):,}, pings={len(rider_pings_df):,}, "
        f"tickets={len(tickets_df):,}"
    )
    return paths


if __name__ == "__main__":
    build_raw_and_enriched_tables()