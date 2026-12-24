"""Decision and trigger domain models, including strict LLM JSON schema."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tape_pilot.models.market import FeatureSnapshot
from tape_pilot.models.symbol import normalize_symbol


class PersonalityPreset(StrEnum):
    """Trading aggression presets configurable in config/strategy.yaml."""

    AGGRESSIVE = "aggressive"
    NEUTRAL = "neutral"
    CONSERVATIVE = "conservative"


class ActionType(StrEnum):
    """Trading decision action emitted by the LLM."""

    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class OrderType(StrEnum):
    """Order execution type requested by the LLM."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"


class TriggerType(StrEnum):
    """Local Stage-1 trigger types that invoke Stage-2 LLM evaluation."""

    ENTRY_FAST_TRACK = "ENTRY_FAST_TRACK"
    ENTRY_BREAKOUT = "ENTRY_BREAKOUT"
    ENTRY_MOMENTUM = "ENTRY_MOMENTUM"
    POSITION_PERIODIC = "POSITION_PERIODIC"
    POSITION_SELL_SURGE = "POSITION_SELL_SURGE"
    POSITION_VWAP_BREAK = "POSITION_VWAP_BREAK"
    POSITION_BID_DROP = "POSITION_BID_DROP"
    POSITION_IMBALANCE_FLIP = "POSITION_IMBALANCE_FLIP"


class TriggerEvent(BaseModel):
    """Event emitted by the local trigger engine to request LLM evaluation."""

    symbol: str
    trigger_type: TriggerType
    reason: str
    snapshot: FeatureSnapshot
    triggered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value


class LLMDecision(BaseModel):
    """Strict JSON output schema enforced on all LLM responses."""

    model_config = ConfigDict(extra="forbid")

    action: ActionType
    confidence: float = Field(ge=0.0, le=1.0)
    order_type: OrderType = OrderType.MARKET
    limit_price: int = Field(default=0, ge=0)
    allocation_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    take_profit_pct: float = Field(default=1.5, ge=0.0, le=30.0)
    stop_loss_pct: float = Field(default=0.8, ge=0.0, le=30.0)
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _validate_limit_price(self) -> LLMDecision:
        if (
            self.action in (ActionType.BUY, ActionType.SELL)
            and self.order_type == OrderType.LIMIT
            and self.limit_price <= 0
        ):
            raise ValueError("limit_price must be > 0 when order_type is LIMIT for BUY/SELL")
        return self

    @classmethod
    def safe_hold(cls, reason: str) -> LLMDecision:
        """Create a deterministic safe HOLD fallback decision."""
        return cls(
            action=ActionType.HOLD,
            confidence=0.0,
            order_type=OrderType.MARKET,
            limit_price=0,
            allocation_pct=0.0,
            take_profit_pct=0.0,
            stop_loss_pct=0.0,
            reason=reason[:500] if reason else "Safe HOLD fallback",
        )
