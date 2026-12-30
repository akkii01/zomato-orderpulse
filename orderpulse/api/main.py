"""FastAPI OrderPulse Service: /v1/risk/score, /v1/agent/resolve, Streaming & Console (PRD 3.4)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from orderpulse.agent.graph import resolve_order
from orderpulse.agent.tools import get_runtime, predict_order_risk


class RiskScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^ZMT-[A-Z]{3}-\d{8}-\d{6}$")
    restaurant_id: str = "RST-00001"
    zone_id: str = "BLR-Z01"
    order_placed_at: str = "2024-07-12T20:41:00+05:30"
    distance_km: float = Field(default=4.5, ge=0.0, le=50.0)
    weather: str = "Stormy"
    traffic_density: str = "Jam"
    is_festival: bool = False
    kitchen_note: str = ""


class ResolveOrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^ZMT-[A-Z]{3}-\d{8}-\d{6}$")
    customer_id: str = "CUS-10000001"
    channel: str = "chat"
    message: str = Field(min_length=2, max_length=1000)
    is_gold: bool = False


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Pre-load OrderPulseNet, encoders, features, and FAISS/BM25 index once at startup."""
    get_runtime()
    yield


app = FastAPI(
    title="Zomato OrderPulse — Delivery Risk & Resolution API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/v1/health")
def health() -> dict[str, Any]:
    rt = get_runtime()
    return {
        "status": "ok",
        "service": "zomato-orderpulse",
        "model_version": rt.model_version,
        "policy_clauses_indexed": len(rt.retriever.chunks),
    }


@app.post("/v1/risk/score")
async def score_risk(req: RiskScoreRequest) -> dict[str, Any]:
    """Score live order delay (min) & calibrated SLA-breach probability (<40 ms CPU)."""
    pred = await asyncio.to_thread(predict_order_risk, req.order_id)
    return pred.model_dump()


@app.post("/v1/agent/resolve")
async def resolve_dispute(req: ResolveOrderRequest) -> dict[str, Any]:
    """Investigate delayed/disputed order, retrieve Zomato policy, enforce caps & act."""
    res = await resolve_order(
        order_id=req.order_id,
        customer_id=req.customer_id,
        message=req.message,
        channel=req.channel,
        is_gold=req.is_gold,
    )
    return {k: v for k, v in res.items() if k != "trace"}


@app.post("/v1/agent/resolve/stream")
async def resolve_dispute_stream(req: ResolveOrderRequest) -> StreamingResponse:
    """Stream customer resolution message token-by-token via async generator (PRD Sec 6.2)."""
    res = await resolve_order(
        order_id=req.order_id,
        customer_id=req.customer_id,
        message=req.message,
        channel=req.channel,
        is_gold=req.is_gold,
    )

    async def _gen() -> AsyncIterator[str]:
        for word in res["customer_message"].split():
            yield word + " "
            await asyncio.sleep(0.01)
        meta = {
            "decision": res["decision"],
            "credit_inr": res["credit_inr"],
            "policy_clauses": res["policy_clauses"],
            "escalated": res["escalated"],
            "trace_id": res["trace_id"],
        }
        yield "\n\n" + json.dumps(meta, ensure_ascii=False)

    return StreamingResponse(_gen(), media_type="text/plain; charset=utf-8")


@app.get("/", response_class=HTMLResponse)
def ops_console() -> str:
    """Dark HTML Zomato OrderPulse Risk & Resolution Console."""
    rt = get_runtime()
    sample_oid = str(rt.features_df[rt.features_df["delay_min"] > 18]["order_id"].iloc[0])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Zomato OrderPulse Console</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0b1120;color:#e2e8f0;margin:0;padding:28px;}}
.card{{background:#111827;border:1px solid #1e293b;border-radius:14px;padding:22px;max-width:860px;margin:auto;}}
h1{{color:#ef4444;margin-top:0;}} button{{background:#ef4444;color:#fff;font-weight:700;border:none;padding:10px 16px;border-radius:8px;cursor:pointer;margin-right:8px;}}
input{{background:#020617;color:#e2e8f0;border:1px solid #334155;padding:9px 12px;border-radius:8px;width:440px;margin-right:8px;}}
pre{{background:#020617;padding:14px;border-radius:8px;overflow:auto;color:#34d399;white-space:pre-wrap;}}
</style></head><body><div class="card">
<h1>Zomato OrderPulse — Delivery Risk &amp; Resolution Console</h1>
<p>Multi-Input PyTorch Risk Engine (&lt;40 ms) &amp; Policy-Grounded LangGraph Resolution Agent</p>
<p>OpenAPI Docs: <a href="/docs" style="color:#38bdf8">/docs</a> | Health: <a href="/v1/health" style="color:#38bdf8">/v1/health</a></p>
<div style="margin-bottom:12px;">
<button onclick="scoreRisk()">1. Score Live Order Risk ({sample_oid})</button>
</div>
<div style="margin-bottom:12px;">
<input id="msg" value="bhai 40 min ho gaye, khana thanda aaya, refund chahiye">
<button onclick="resolveCase()">2. Resolve Dispute (Gold)</button>
</div>
<pre id="out">Click a button above to test live risk scoring or autonomous policy resolution...</pre>
<script>
const OID = "{sample_oid}";
async function scoreRisk(){{
  const r = await fetch('/v1/risk/score', {{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{order_id:OID}})}});
  document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
}}
async function resolveCase(){{
  const txt = document.getElementById('msg').value;
  const r = await fetch('/v1/agent/resolve', {{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{order_id:OID,customer_id:'CUS-10000001',message:txt,is_gold:true}})}});
  document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
}}
</script></div></body></html>"""