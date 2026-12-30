"""Central configuration for Zomato OrderPulse (PRD Section 6.1)."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

CITIES: tuple[str, ...] = (
    "Bengaluru",
    "Mumbai",
    "Delhi NCR",
    "Hyderabad",
    "Pune",
    "Chennai",
    "Kolkata",
    "Jaipur",
)

CITY_CODES: dict[str, str] = {
    "Bengaluru": "BLR",
    "Mumbai": "MUM",
    "Delhi NCR": "DEL",
    "Hyderabad": "HYD",
    "Pune": "PUN",
    "Chennai": "CHN",
    "Kolkata": "KOL",
    "Jaipur": "JAI",
}

CITY_COORDS: dict[str, tuple[float, float]] = {
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi NCR": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Pune": (18.5204, 73.8567),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Jaipur": (26.9124, 75.7873),
}

CITY_TYPES: tuple[str, ...] = ("Metropolitan", "Urban", "Semi-Urban")
WEATHER_TYPES: tuple[str, ...] = ("Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms")
TRAFFIC_LEVELS: tuple[str, ...] = ("Low", "Medium", "High", "Jam")
VEHICLE_TYPES: tuple[str, ...] = ("motorcycle", "scooter", "electric_scooter", "bicycle")
CUISINES: tuple[str, ...] = (
    "North Indian",
    "Biryani",
    "South Indian",
    "Chinese",
    "Pizza",
    "Desserts",
    "Burgers",
    "Rolls",
)
TICKET_INTENTS: tuple[str, ...] = (
    "late_delivery",
    "cold_food",
    "missing_item",
    "spillage",
    "wrong_order",
    "refund_abuse",
)


class Settings(BaseSettings):
    """Application settings loaded from environment or defaults."""

    model_config = SettingsConfigDict(env_prefix="ORDERPULSE_", extra="ignore")

    root_dir: Path = Path(__file__).resolve().parent.parent
    seed: int = 42
    n_orders: int = 45_593
    llm_provider: str = "local"
    llm_api_key: str = ""
    model_name: str = "local-deterministic"
    log_level: str = "INFO"

    # Business cost parameters (PRD Section 5.7)
    c_reactive_inr: float = 95.0
    c_proactive_inr: float = 35.0
    c_false_alarm_inr: float = 12.0

    # Refund guardrails (PRD Section 8.1)
    non_gold_cap_inr: int = 150
    gold_cap_inr: int = 250
    hard_escalation_credit_inr: int = 500
    hard_escalation_order_inr: float = 2500.0

    @property
    def data_raw_dir(self) -> Path:
        return self.root_dir / "data" / "raw"

    @property
    def data_policies_dir(self) -> Path:
        return self.root_dir / "data" / "policies"

    @property
    def data_processed_dir(self) -> Path:
        return self.root_dir / "data" / "processed"

    @property
    def artifacts_dir(self) -> Path:
        return self.root_dir / "artifacts"

    @property
    def eval_sets_dir(self) -> Path:
        return self.root_dir / "eval_sets"

    @property
    def reports_dir(self) -> Path:
        return self.root_dir / "reports"


def get_settings() -> Settings:
    """Return default application settings."""
    return Settings()