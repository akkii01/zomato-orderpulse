"""Protocol Interfaces & Shared Domain Models (PRD Section 6.2 & 6.3)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


@dataclass(slots=True, frozen=True)
class Message:
    role: str
    content: str


@dataclass(slots=True, frozen=True)
class LLMResponse:
    content: str
    model: str = "local-deterministic"


class OrderFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    restaurant_id: str
    zone_id: str
    distance_km: float = Field(ge=0.0, le=50.0)
    weather: str
    traffic_density: str
    is_festival: bool = False
    kitchen_note: str = ""


class RiskPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    predicted_delay_min: float
    sla_breach_probability: float = Field(ge=0.0, le=1.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    top_drivers: list[str]
    model_version: str
    latency_ms: float


class PolicyChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    clause_id: str
    section: str
    title: str
    text: str
    max_credit_inr: int | None = None
    score: float


class Predictor(Protocol):
    async def predict(self, order: OrderFeatures) -> RiskPrediction: ...


class Retriever(Protocol):
    async def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[PolicyChunk]: ...


class LLMClient(Protocol):
    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse: ...

    def stream(self, messages: list[Message]) -> AsyncIterator[str]: ...


class ActionExecutor(Protocol):
    def execute(self, order_id: str, credit_inr: int, message: str, clause_ids: list[str]) -> dict[str, Any]: ...