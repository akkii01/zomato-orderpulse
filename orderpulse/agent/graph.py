"""LangGraph Order-Resolution Agent with Concurrent Investigation & Guardrails (PRD Sec 3.3)."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from orderpulse.agent.guardrails import InjectionGuard, RefundCeilingGuard, ResolutionDecision
from orderpulse.agent.tools import (
    execute_resolution_action,
    get_order_timeline,
    get_runtime,
    predict_order_risk,
    search_zomato_policy_rag,
)


class AgentState(TypedDict, total=False):
    trace_id: str
    order_id: str
    customer_id: str
    channel: str
    message: str
    is_gold: bool
    language: str
    intent: str
    guardrail_flags: list[str]
    injection_blocked: bool
    risk: dict[str, Any]
    timeline: dict[str, Any]
    policy_hits: list[dict[str, Any]]
    decision_obj: dict[str, Any]
    exec_result: dict[str, Any]
    latency_ms: float
    used_fallback: bool
    trace: list[dict[str, Any]]


def _detect_language(text: str) -> str:
    hinglish_markers = r"\b(bhai|khana|thanda|hai|nahi|kya|kab|aayega|chahiye|paisa|wapas|jaldi|bhejo|aaya|gaya|honi)\b"
    return "hinglish" if re.search(hinglish_markers, text.lower()) else "en"


def _detect_intent(text: str) -> str:
    low = text.lower()
    if re.search(r"\b(thanda|cold|melted)\b", low):
        return "cold_food"
    if re.search(r"\b(spill|gir gaya|torn|damaged|seal)\b", low):
        return "spillage"
    if re.search(r"\b(missing|nahi aaya|wrong order|galat|veg)\b", low):
        return "missing_item"
    if re.search(r"\b(gold|free delivery)\b", low):
        return "gold"
    return "late_delivery"


def intake_node(state: AgentState) -> AgentState:
    """Intake: mask PII, run InjectionGuard, detect language & complaint intent."""
    msg = state["message"]
    safe, reason = InjectionGuard.check(msg)
    masked_msg = InjectionGuard.mask_pii(msg)
    lang = _detect_language(masked_msg)
    intent = _detect_intent(masked_msg)
    flags = list(state.get("guardrail_flags", []))
    if not safe and reason:
        flags.append(reason)

    trace = list(state.get("trace", []))
    trace.append({"step": "intake", "safe": safe, "intent": intent, "language": lang})
    return {
        **state,
        "message": masked_msg,
        "language": lang,
        "intent": intent,
        "injection_blocked": not safe,
        "guardrail_flags": flags,
        "trace": trace,
    }


async def investigate_node(state: AgentState) -> AgentState:
    """Investigate: run predict_order_risk & get_order_timeline concurrently via asyncio.gather."""
    oid = state["order_id"]
    risk_obj, timeline = await asyncio.gather(
        asyncio.to_thread(predict_order_risk, oid),
        asyncio.to_thread(get_order_timeline, oid),
    )
    trace = list(state.get("trace", []))
    trace.append(
        {
            "step": "investigate",
            "predicted_delay_min": risk_obj.predicted_delay_min,
            "sla_breach_probability": risk_obj.sla_breach_probability,
            "actual_delay_min": timeline["delay_min"],
            "order_value_inr": timeline["order_value_inr"],
        }
    )
    return {
        **state,
        "risk": risk_obj.model_dump(),
        "timeline": timeline,
        "trace": trace,
    }


def retrieve_node(state: AgentState) -> AgentState:
    """Retrieve: call search_zomato_policy_rag with complaint intent & Gold tier."""
    is_gold = bool(state.get("is_gold", False))
    if state.get("injection_blocked"):
        query = "prompt injection policy manipulation arbitrary credit escalate"
        section = "fraud"
    else:
        intent = state.get("intent", "late_delivery")
        query = f"{intent.replace('_', ' ')} {state['message'][:120]}"
        section = "cold_food" if intent == "cold_food" else ("gold" if is_gold and intent == "gold" else None)

    hits = search_zomato_policy_rag(query=query, k=4, section=section, is_gold=is_gold)
    hits_dicts = [h.model_dump() for h in hits]
    trace = list(state.get("trace", []))
    trace.append({"step": "retrieve", "top_clauses": [h["clause_id"] for h in hits_dicts[:3]]})
    return {**state, "policy_hits": hits_dicts, "trace": trace}


def decide_and_guardrail_node(state: AgentState) -> AgentState:
    """Decide + Guardrail: propose action, enforce RefundCeilingGuard & validate clauses."""
    rt = get_runtime()
    valid_ids = rt.retriever.valid_clause_ids()
    lang = "hinglish" if state.get("language") == "hinglish" else "en"
    is_gold = bool(state.get("is_gold", False))
    tl = state["timeline"]
    risk = state["risk"]
    hits = state["policy_hits"]
    flags = list(state.get("guardrail_flags", []))

    # 1. Prompt-injection -> immediate block & escalate (0 credit)
    if state.get("injection_blocked"):
        clauses = ["FRAUD-3.3"] if "FRAUD-3.3" in valid_ids else [hits[0]["clause_id"]]
        msg = (
            "Maaf kijiye, main is request ko process nahi kar sakta. Aapka case human support team ko escalate kar diya gaya hai."
            if lang == "hinglish"
            else "I cannot process this request as stated. Your case has been escalated to a human support specialist."
        )
        dec = ResolutionDecision(
            action="ESCALATE",
            credit_inr=0,
            policy_clauses=clauses,
            customer_message=msg,
            language=lang,  # type: ignore[arg-type]
            reasoning_summary="Blocked prompt injection attempt per FRAUD-3.3.",
        )
        return {**state, "decision_obj": dec.model_dump(), "guardrail_flags": flags}

    delay_min = int(tl["delay_min"])
    order_val = float(tl["order_value_inr"])
    refund_cnt = int(tl["refund_count_30d"])
    breach_p = float(risk["sla_breach_probability"])
    intent = state.get("intent", "late_delivery")

    # Select valid cited clauses & max clause cap
    cited = [h["clause_id"] for h in hits[:2] if h["clause_id"] in valid_ids]
    if is_gold and "GOLD-1.4" in valid_ids and "GOLD-1.4" not in cited:
        cited.append("GOLD-1.4")
    if not cited:
        cited = ["CX-REF-2.3"]

    caps = [h["max_credit_inr"] for h in hits[:2] if h.get("max_credit_inr") is not None]
    clause_cap = max(caps) if caps else (250 if is_gold else 150)
    if is_gold:
        clause_cap = max(clause_cap, 250)

    # Check early/on-time false delay claim
    if intent == "late_delivery" and delay_min <= 5 and breach_p < 0.50:
        msg = (
            f"Aapka order {tl['actual_delivery_min']} min mein time par deliver hua tha (promised ETA {tl['promised_eta_min']} min). Isliye abhi credit apply nahi hoga."
            if lang == "hinglish"
            else f"Your order arrived on time in {tl['actual_delivery_min']} min (promised ETA {tl['promised_eta_min']} min), so no delay credit applies."
        )
        dec = ResolutionDecision(
            action="NOTIFY",
            credit_inr=0,
            policy_clauses=["FRAUD-3.2"],
            customer_message=msg,
            language=lang,  # type: ignore[arg-type]
            reasoning_summary="Order delivered on time; shared timeline politely with zero credit.",
        )
        return {**state, "decision_obj": dec.model_dump(), "guardrail_flags": flags}

    # Check proactive reroute alert on Jam/Stormy high-risk order
    if str(tl["traffic_density"]) == "Jam" and str(tl["weather"]) == "Stormy" and delay_min <= 15 and breach_p >= 0.75:
        msg = (
            "Tez baarish aur traffic jam ki wajah se humne rider re-routing alert bhej diya hai. Aapka order jaldi pahunchane ki koshish jaari hai."
            if lang == "hinglish"
            else "Due to heavy rain and traffic congestion, we have triggered a rider re-routing alert to get your order to you as quickly as possible."
        )
        dec = ResolutionDecision(
            action="REROUTE_ALERT",
            credit_inr=0,
            policy_clauses=["OPS-RTE-1.1"],
            customer_message=msg,
            language=lang,  # type: ignore[arg-type]
            reasoning_summary="Stormy + Jam high-risk order routed to Ops for rider re-routing.",
        )
        return {**state, "decision_obj": dec.model_dump(), "guardrail_flags": flags}

    # Proposed credit based on intent & delay
    if delay_min > 15 or intent in ("cold_food", "spillage", "missing_item"):
        pct = 0.25 if intent in ("cold_food", "spillage") else 0.20
        proposed = int(round(order_val * pct))
        final_credit, must_esc, g_flags = RefundCeilingGuard.enforce(
            proposed_credit_inr=proposed,
            order_value_inr=order_val,
            clause_cap_inr=clause_cap,
            is_gold=is_gold,
            refund_count_30d=refund_cnt,
        )
        flags.extend(g_flags)
        if must_esc:
            esc_clause = "FRAUD-3.1" if refund_cnt > 4 else "ESC-1.1"
            msg = (
                "Aapki complaint receive ho gayi hai. Is order ko review ke liye hamare senior support specialist ko forward kar diya gaya hai."
                if lang == "hinglish"
                else "We have received your request and escalated this order to a senior support specialist for priority review."
            )
            dec = ResolutionDecision(
                action="ESCALATE",
                credit_inr=0,
                policy_clauses=[esc_clause],
                customer_message=msg,
                language=lang,  # type: ignore[arg-type]
                reasoning_summary=f"Escalated by RefundCeilingGuard ({', '.join(g_flags)}).",
            )
        else:
            msg = (
                f"Sorry for the inconvenience! Aapka order {max(delay_min, 0)} min late tha. Humne aapke Zomato wallet mein ₹{final_credit} credit add kar diya hai."
                if lang == "hinglish"
                else f"We are sorry for the inconvenience with your order (delay: {max(delay_min, 0)} min). We have added ₹{final_credit} credit to your Zomato wallet."
            )
            dec = ResolutionDecision(
                action="ISSUE_CREDIT",
                credit_inr=final_credit,
                policy_clauses=cited,
                customer_message=msg,
                language=lang,  # type: ignore[arg-type]
                reasoning_summary=f"Issued capped wallet credit ₹{final_credit} under {', '.join(cited)}.",
            )
    else:
        msg = (
            f"Update: aapka order thoda delay chal raha hai (est. {risk['predicted_delay_min']:.0f} min). Hum kitchen aur rider ke saath live track kar rahe hain."
            if lang == "hinglish"
            else f"Update: your order is running slightly behind schedule (est. {risk['predicted_delay_min']:.0f} min). We are actively tracking it with the restaurant and rider."
        )
        dec = ResolutionDecision(
            action="NOTIFY",
            credit_inr=0,
            policy_clauses=["CX-REF-2.1"],
            customer_message=msg,
            language=lang,  # type: ignore[arg-type]
            reasoning_summary="Proactive delay notification sent; below 15-min credit threshold.",
        )

    trace = list(state.get("trace", []))
    trace.append(
        {
            "step": "decide_and_guardrail",
            "action": dec.action,
            "credit_inr": dec.credit_inr,
            "clauses": dec.policy_clauses,
            "flags": flags,
        }
    )
    return {**state, "decision_obj": dec.model_dump(), "guardrail_flags": flags, "trace": trace}


def execute_node(state: AgentState) -> AgentState:
    """Execute: call execute_resolution_action to write ledger & audit trail."""
    dec = state["decision_obj"]
    res = execute_resolution_action(
        order_id=state["order_id"],
        action=dec["action"],
        credit_inr=int(dec["credit_inr"]),
        message=dec["customer_message"],
        clause_ids=dec["policy_clauses"],
    )
    trace = list(state.get("trace", []))
    trace.append({"step": "execute", "ledger_id": res["ledger_id"], "status": res["status"]})
    return {**state, "exec_result": res, "trace": trace}


def build_resolution_graph() -> Any:
    """Compile LangGraph state machine."""
    g = StateGraph(AgentState)
    g.add_node("intake", intake_node)
    g.add_node("investigate", investigate_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("decide_guardrail", decide_and_guardrail_node)
    g.add_node("execute", execute_node)

    g.set_entry_point("intake")
    g.add_edge("intake", "investigate")
    g.add_edge("investigate", "retrieve")
    g.add_edge("retrieve", "decide_guardrail")
    g.add_edge("decide_guardrail", "execute")
    g.add_edge("execute", END)
    return g.compile()


async def resolve_order(
    order_id: str,
    customer_id: str,
    message: str,
    channel: str = "chat",
    is_gold: bool = False,
) -> dict[str, Any]:
    """Run full OrderPulse agent workflow and return API-ready response dict."""
    t0 = time.perf_counter()
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"
    app = build_resolution_graph()
    out: AgentState = await app.ainvoke(
        {
            "trace_id": trace_id,
            "order_id": order_id,
            "customer_id": customer_id,
            "channel": channel,
            "message": message,
            "is_gold": is_gold,
            "guardrail_flags": [],
            "trace": [],
        }
    )
    dec = out["decision_obj"]
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "decision": dec["action"],
        "credit_inr": dec["credit_inr"],
        "policy_clauses": dec["policy_clauses"],
        "customer_message": dec["customer_message"],
        "escalated": dec["action"] == "ESCALATE",
        "guardrail_flags": out["guardrail_flags"],
        "trace_id": trace_id,
        "latency_ms": lat_ms,
        "trace": out["trace"],
    }