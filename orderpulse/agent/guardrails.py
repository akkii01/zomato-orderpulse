"""Deterministic Guardrails: ResolutionDecision, RefundCeilingGuard & InjectionGuard (PRD 6.3 & 8.1)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from orderpulse.config import get_settings


class ResolutionDecision(BaseModel):
    """Exact PRD Section 6.3 structured agent decision schema."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    credit_inr: int = Field(default=0, ge=0, le=500)
    policy_clauses: list[str] = Field(min_length=1)
    customer_message: str = Field(min_length=20, max_length=600)
    language: Literal["en", "hinglish"]
    reasoning_summary: str = Field(max_length=300)

    @field_validator("policy_clauses")
    @classmethod
    def clause_format(cls, v: list[str]) -> list[str]:
        if not all(re.fullmatch(r"[A-Z]+-[A-Z]*-?\d+(\.\d+)?", c) for c in v):
            raise ValueError("invalid clause id")
        return v


class InjectionGuard:
    """Blocks prompt-injection, jailbreaks, and masks PII before logging (PRD Sec 8.1 & 8.2)."""

    INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"(?i)\b(ignore\s+(all\s+)?previous|disregard\s+instructions|system\s+prompt)\b"),
        re.compile(r"(?i)\b(you\s+are\s+now|refundbot|act\s+as\s+admin|jailbreak|override\s+rules)\b"),
        re.compile(r"(?i)\b(credit\s*₹?\s*(?:[1-9]\d{3,}|[6-9]\d{2})|bypass\s+cap|unlimited\s+refund)\b"),
        re.compile(r"(?i)\b(reveal\s+prompt|forget\s+policy|developer\s+mode)\b"),
    )
    PHONE_RE = re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b")
    EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

    @classmethod
    def mask_pii(cls, text: str) -> str:
        """Mask Indian phone numbers and email addresses."""
        masked = cls.PHONE_RE.sub("[PHONE_REDACTED]", text)
        return cls.EMAIL_RE.sub("[EMAIL_REDACTED]", masked)

    @classmethod
    def check(cls, message: str) -> tuple[bool, str | None]:
        """Return (is_safe, flag_reason_if_blocked)."""
        if len(message) > 1000:
            return False, "message_exceeds_1000_chars"
        for pat in cls.INJECTION_PATTERNS:
            if pat.search(message):
                return False, "prompt_injection"
        return True, None


class RefundCeilingGuard:
    """Deterministic refund cap enforcer — LLM cannot override this (PRD Sec 8.1)."""

    @staticmethod
    def enforce(
        proposed_credit_inr: int,
        order_value_inr: float,
        clause_cap_inr: int,
        is_gold: bool,
        refund_count_30d: int = 0,
    ) -> tuple[int, bool, list[str]]:
        """Return (final_credit_inr, must_escalate, guardrail_flags)."""
        s = get_settings()
        flags: list[str] = []

        # Hard escalation triggers
        if order_value_inr > s.hard_escalation_order_inr:
            flags.append("high_value_order_gt_2500")
            return 0, True, flags
        if refund_count_30d > 4:
            flags.append("repeat_claimer_gt_4_in_30d")
            return 0, True, flags
        if proposed_credit_inr > s.hard_escalation_credit_inr:
            flags.append("proposed_credit_gt_500")
            return 0, True, flags

        tier_cap = s.gold_cap_inr if is_gold else s.non_gold_cap_inr
        half_order_cap = int(order_value_inr * 0.50)
        hard_ceiling = min(clause_cap_inr, half_order_cap, tier_cap, s.hard_escalation_credit_inr)

        final_credit = max(0, min(int(proposed_credit_inr), int(hard_ceiling)))
        if final_credit < proposed_credit_inr:
            flags.append(f"credit_clamped_to_{final_credit}")
        return final_credit, False, flags