"""The 4 OrderPulse Agent Tools with Strict Pydantic v2 Schemas (PRD Appendix A.1)."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import json
import time
import uuid
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
import torch

from orderpulse.config import get_settings
from orderpulse.core.protocols import PolicyChunk, RiskPrediction
from orderpulse.features.pipeline import CAT_EMBED_COLS, DENSE_FEATURE_COLS
from orderpulse.models.calibration import sigmoid
from orderpulse.models.registry import ModelRegistry
from orderpulse.rag.retriever import HybridRetriever


class PredictRiskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ZMT-[A-Z]{3}-\d{8}-\d{6}$")


class PolicySearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=300)
    k: int = Field(default=5, ge=1, le=10)
    section: Literal["refund", "delay", "cold_food", "gold", "fraud", "escalation"] | None = None
    is_gold: bool = False


class ExecuteActionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str
    action: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    credit_inr: int = Field(default=0, ge=0, le=500)
    message: str = Field(min_length=10, max_length=600)
    clause_ids: list[str] = Field(min_length=1)


class OrderPulseRuntime:
    """Lazy-loaded singleton holding OrderPulseNet, encoders, features, pings & Policy RAG."""

    def __init__(self) -> None:
        s = get_settings()
        self.model, self.cfg, self.temperature, self.pipe = ModelRegistry().load()
        self.model_version = f"orderpulse-net-{ModelRegistry().active_version()}"
        self.features_df = pd.read_parquet(s.data_processed_dir / "features.parquet")
        self.order_to_pos = {
            str(oid): i for i, oid in enumerate(self.features_df["order_id"].astype(str))
        }
        self.text_embs = np.load(s.data_processed_dir / "kitchen_note_embeddings.npy", mmap_mode="r")
        self.retriever = HybridRetriever(alpha=0.7)
        self.retriever.load()
        self.ledger_path = s.artifacts_dir / "credit_ledger.jsonl"
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_runtime() -> OrderPulseRuntime:
    return OrderPulseRuntime()


def predict_order_risk(order_id: str) -> RiskPrediction:
    """Tool 1: Score an order using OrderPulseNet + Temperature Scaling (<40 ms CPU)."""
    args = PredictRiskArgs(order_id=order_id)
    rt = get_runtime()
    t0 = time.perf_counter_ns()

    pos = rt.order_to_pos.get(args.order_id, 0)
    row = rt.features_df.iloc[pos]
    cat_vals = torch.tensor([[int(row[f"{c}_idx"]) for c in CAT_EMBED_COLS]], dtype=torch.long)
    dense_vals = torch.tensor([[float(row[f"{c}_sc"]) for c in DENSE_FEATURE_COLS]], dtype=torch.float32)
    text_vals = torch.from_numpy(np.array(rt.text_embs[pos], dtype=np.float32)).unsqueeze(0)

    with torch.inference_mode():
        delay_t, logit_t = rt.model(cat_vals, dense_vals, text_vals)

    delay_min = round(float(delay_t.item()), 2)
    prob = float(sigmoid(np.array([float(logit_t.item())]) / rt.temperature)[0])
    risk_band: Literal["LOW", "MEDIUM", "HIGH"] = (
        "HIGH" if prob >= 0.60 else ("MEDIUM" if prob >= 0.30 else "LOW")
    )

    drivers: list[str] = []
    if str(row["weather"]) in ("Stormy", "Fog", "Sandstorms"):
        drivers.append(f"weather={row['weather']}")
    if str(row["traffic_density"]) in ("High", "Jam"):
        drivers.append(f"traffic={row['traffic_density']}")
    if float(row["kitchen_load_30m"]) >= 2.0:
        drivers.append("kitchen_load_30m=high")
    if bool(row["is_festival"]):
        drivers.append("is_festival=True")
    if not drivers:
        drivers.append(f"distance_km={float(row['distance_km']):.1f}")

    lat_ms = round((time.perf_counter_ns() - t0) / 1e6, 2)
    return RiskPrediction(
        order_id=args.order_id,
        predicted_delay_min=delay_min,
        sla_breach_probability=round(prob, 4),
        risk_band=risk_band,
        top_drivers=drivers[:3],
        model_version=rt.model_version,
        latency_ms=lat_ms,
    )


def search_zomato_policy_rag(
    query: str,
    k: int = 5,
    section: Literal["refund", "delay", "cold_food", "gold", "fraud", "escalation"] | None = None,
    is_gold: bool = False,
) -> list[PolicyChunk]:
    """Tool 2: Hybrid FAISS + BM25 search over Zomato SOP clauses."""
    args = PolicySearchArgs(query=query, k=k, section=section, is_gold=is_gold)
    hits, _ = get_runtime().retriever.search_sync(
        query=args.query, k=args.k, section=args.section, is_gold=args.is_gold
    )
    return hits


def get_order_timeline(order_id: str) -> dict[str, Any]:
    """Tool 3: Return order timestamps, delay, value, Gold status & 30d refund history."""
    rt = get_runtime()
    pos = rt.order_to_pos.get(order_id, 0)
    row = rt.features_df.iloc[pos]
    return {
        "order_id": str(row["order_id"]),
        "customer_id": str(row["customer_id"]),
        "city": str(row["city"]),
        "weather": str(row["weather"]),
        "traffic_density": str(row["traffic_density"]),
        "order_placed_at": str(row["order_placed_at"]),
        "picked_up_at": str(row["picked_up_at"]),
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": int(row["delay_min"]),
        "order_value_inr": float(row["order_value_inr"]),
        "refund_count_30d": int(row["refund_count_30d"]),
        "kitchen_note": str(row["kitchen_note"]),
    }


def execute_resolution_action(
    order_id: str,
    action: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"],
    credit_inr: int,
    message: str,
    clause_ids: list[str],
) -> dict[str, Any]:
    """Tool 4: Persist action to append-only credit/audit ledger and return ActionResult."""
    args = ExecuteActionArgs(
        order_id=order_id,
        action=action,
        credit_inr=credit_inr,
        message=message,
        clause_ids=clause_ids,
    )
    rt = get_runtime()
    ledger_id = f"LED-{uuid.uuid4().hex[:10].upper()}"
    esc_id = f"ESC-{uuid.uuid4().hex[:8].upper()}" if args.action == "ESCALATE" else None
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "ledger_id": ledger_id,
        "order_id": args.order_id,
        "action": args.action,
        "final_credit_inr": args.credit_inr,
        "clause_ids": args.clause_ids,
        "escalation_ticket_id": esc_id,
    }
    with open(rt.ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return {
        "status": "executed",
        "final_credit_inr": args.credit_inr,
        "ledger_id": ledger_id,
        "escalation_ticket_id": esc_id,
    }


if __name__ == "__main__":
    rt = get_runtime()
    sample_oid = str(rt.features_df["order_id"].iloc[0])
    risk = predict_order_risk(sample_oid)
    tl = get_order_timeline(sample_oid)
    pol = search_zomato_policy_rag("khana thanda aaya 20 min late", k=3, is_gold=True)
    print(f"[OK] predict_order_risk -> {risk.order_id}: delay={risk.predicted_delay_min}m, p={risk.sla_breach_probability} ({risk.latency_ms} ms)")
    print(f"[OK] get_order_timeline -> value=₹{tl['order_value_inr']}, delay={tl['delay_min']}m")
    print(f"[OK] search_zomato_policy_rag -> top={pol[0].clause_id} (score={pol[0].score})")