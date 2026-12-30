"""Vectorised Haversine Distance & NumPy Cosine Similarity (PRD Sec 5.1 & 5.2)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def haversine_km(
    lat1: npt.NDArray[np.floating] | float,
    lon1: npt.NDArray[np.floating] | float,
    lat2: npt.NDArray[np.floating] | float,
    lon2: npt.NDArray[np.floating] | float,
) -> npt.NDArray[np.float32]:
    """Vectorised Haversine distance in km over NumPy arrays (R = 6371 km)."""
    r_earth = 6371.0
    phi1 = np.radians(np.asarray(lat1, dtype=np.float64))
    phi2 = np.radians(np.asarray(lat2, dtype=np.float64))
    dphi = np.radians(np.asarray(lat2, dtype=np.float64) - np.asarray(lat1, dtype=np.float64))
    dlam = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    d = 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return np.asarray(d, dtype=np.float32)


def l2_normalize(vecs: npt.NDArray[np.floating], eps: float = 1e-12) -> npt.NDArray[np.float32]:
    """L2-normalise vectors along last axis so dot product equals cosine similarity."""
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, np.float32(eps))


def cosine_similarity_np(
    a: npt.NDArray[np.floating], b: npt.NDArray[np.floating]
) -> float:
    """Cosine similarity between two 1-D vectors implemented by hand in NumPy."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)