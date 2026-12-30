"""Typed Data Loaders & Chunked Generator for Rider Pings (PRD Sec 3.2 & 6.2)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from orderpulse.config import get_settings


def load_processed_tables(
    proc_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load the 5 enriched Parquet tables with preserved dtypes."""
    base = proc_dir or get_settings().data_processed_dir
    return {
        "orders": pd.read_parquet(base / "orders.parquet"),
        "restaurants": pd.read_parquet(base / "restaurants.parquet"),
        "prep_logs": pd.read_parquet(base / "prep_logs.parquet"),
        "rider_pings": pd.read_parquet(base / "rider_pings.parquet"),
        "tickets": pd.read_parquet(base / "tickets.parquet"),
    }


def iter_ping_chunks(
    pings_path: Path | None = None, chunk_size: int = 25_000
) -> Iterator[pd.DataFrame]:
    """Generator yielding rider_pings DataFrame chunks (PRD Sec 6.2)."""
    path = pings_path or (get_settings().data_processed_dir / "rider_pings.parquet")
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=chunk_size):
        yield batch.to_pandas()