"""Market data domain models for ticks, orderbooks, and aggregated scalping features."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from tape_pilot.models.krx_tick import is_valid_tick_price, ticks_between
from tape_pilot.models.symbol import normalize_symbol


class ExchangeType(StrEnum):
    """Supported execution exchange. Paper trading supports KRX only."""

    KRX = "KRX"


class TradeDirection(StrEnum):
    """Aggressive side of a trade tick."""

    BUY = "BUY"
    SELL = "SELL"
    UNKNOWN = "UNKNOWN"


class TradeTick(BaseModel):
    """Normalized trade execution tick (Kiwoom WS 0B)."""

    symbol: str = Field(min_length=6, max_length=12)
    price: int = Field(gt=0)
    volume: int = Field(gt=0)
    direction: TradeDirection = TradeDirection.UNKNOWN
    cum_volume: int = Field(default=0, ge=0)
    cum_trading_value: int = Field(default=0, ge=0)
    exec_strength: float | None = None
    change_pct: float | None = None
    session_open: int = Field(default=0, ge=0)
    session_high: int = Field(default=0, ge=0)
    session_low: int = Field(default=0, ge=0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value

    @property
    def side(self) -> TradeDirection:
        """Alias for direction (BUY/SELL/UNKNOWN)."""
        return self.direction


class OrderbookLevel(BaseModel):
    """Single price level on the orderbook."""

    price: int = Field(gt=0)
    quantity: int = Field(ge=0)


class OrderbookSnapshot(BaseModel):
    """Normalized 5-level orderbook snapshot (Kiwoom WS 0D)."""

    symbol: str = Field(min_length=6, max_length=12)
    asks: list[OrderbookLevel] = Field(default_factory=list)
    bids: list[OrderbookLevel] = Field(default_factory=list)
    total_ask_qty: int = Field(default=0, ge=0)
    total_bid_qty: int = Field(default=0, ge=0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value

    @property
    def best_ask(self) -> int | None:
        return self.asks[0].price if self.asks else None

    @property
    def best_bid(self) -> int | None:
        return self.bids[0].price if self.bids else None

    @property
    def mid_price(self) -> float | None:
        if self.best_ask is None or self.best_bid is None:
            return None
        return (self.best_ask + self.best_bid) / 2.0

    @property
    def spread_ticks(self) -> int | None:
        if self.best_ask is None or self.best_bid is None:
            return None
        if is_valid_tick_price(self.best_bid) and is_valid_tick_price(self.best_ask):
            return ticks_between(self.best_bid, self.best_ask)
        return None


class ConditionAction(StrEnum):
    """Real-time condition search event type (initial match vs live insert/delete)."""

    SNAPSHOT = "SNAPSHOT"
    INSERT = "I"
    DELETE = "D"


class ConditionEvent(BaseModel):
    """Condition search match event from Kiwoom WS CNSRREQ / REAL(02) or replay simulator."""

    symbol: str = Field(min_length=6, max_length=12)
    condition_name: str = Field(min_length=1)
    seq: str = ""
    action: ConditionAction
    is_initial: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value


class OrderbookWall(BaseModel):
    """Detected heavy liquidity wall in levels 1~5."""

    side: str
    level: int = Field(ge=1, le=5)
    price: int = Field(gt=0)
    quantity: int = Field(gt=0)
    share_ratio: float = Field(ge=0.0, le=1.0)
    multiplier: float = Field(default=1.0, ge=0.0)


class OrderbookFeatures(BaseModel):
    """Aggregated orderbook imbalance features."""

    best_bid: int = 0
    best_ask: int = 0
    bid_total_3: int = 0
    ask_total_3: int = 0
    bid_total_5: int = 0
    ask_total_5: int = 0
    bid_ask_ratio_5: float = 1.0
    imbalance_5: float = 0.0
    spread_ticks: int = 0
    bid_wall: OrderbookWall | None = None
    ask_wall: OrderbookWall | None = None


class TradeFlowFeatures(BaseModel):
    """Aggregated trade tape flow features across 10s / 1m / 5m windows."""

    tick_count_10s: int = 0
    tick_count_1m: int = 0
    buy_vol_10s: int = 0
    sell_vol_10s: int = 0
    buy_vol_1m: int = 0
    sell_vol_1m: int = 0
    buy_vol_ratio_10s: float = 0.5
    buy_vol_ratio_1m: float = 0.5
    exec_strength_10s: float = 100.0
    exec_strength_1m: float = 100.0
    exec_strength_delta: float = 0.0  # Relative % change vs prior 10s (or 1m)
    exec_strength_diff_10s: float = 0.0  # Raw %p diff (str_10s - baseline)
    ticks_per_sec_10s: float = 0.0
    ticks_per_sec_1m: float = 0.0
    tick_acceleration: float = 1.0
    window_span_sec: float = 0.0


class PriceContextFeatures(BaseModel):
    """Intraday price positioning relative to VWAP and recent ranges."""

    last_price: int = 0
    vwap: float = 0.0
    vwap_deviation_pct: float = 0.0
    change_pct: float | None = None
    high_1m: int = 0
    low_1m: int = 0
    high_5m: int = 0
    low_5m: int = 0
    session_open: int = 0
    day_high: int = 0
    day_low: int = 0
    from_high_1m_pct: float = 0.0
    from_day_high_pct: float = 0.0
    breakout_1m_high: bool = False
    breakdown_1m_low: bool = False


class CandleBar(BaseModel):
    """Single OHLCV candle bar assembled locally from 0B trade ticks."""

    bucket_start: datetime
    interval_minutes: int = Field(ge=1)
    open: int = Field(gt=0)
    high: int = Field(gt=0)
    low: int = Field(gt=0)
    close: int = Field(gt=0)
    volume: int = Field(default=0, ge=0)
    tick_count: int = Field(default=0, ge=0)


class CandleFeatures(BaseModel):
    """0ms locally-aggregated 1m/3m candle features (None/NEUTRAL while warming up)."""

    bars_1m_count: int = 0
    bars_3m_count: int = 0
    ema5_3m: float | None = None
    ema20_3m: float | None = None
    is_3m_uptrend: bool | None = None
    trend_3m_label: str = "NEUTRAL"  # "UPTREND" | "DOWNTREND" | "NEUTRAL"
    recent_3m_high: int | None = None
    dist_from_3m_high_pct: float | None = None
    last_1m_upper_wick_ratio: float | None = None
    last_1m_body_pct: float | None = None


class MarketRegimeState(StrEnum):
    """Intraday broad-market regime state derived from KOSPI200 index or proxy ETF."""

    RISK_ON = "RISK_ON"
    NEUTRAL = "NEUTRAL"
    RISK_OFF = "RISK_OFF"


class MarketRegimeSnapshot(BaseModel):
    """Cached market regime snapshot (fail-open to NEUTRAL when unavailable or stale)."""

    regime: MarketRegimeState = MarketRegimeState.NEUTRAL
    source: str = "unknown"
    index_value: float = 0.0
    regime_5m_change_pct: float | None = None
    regime_day_change_pct: float | None = None
    updated_at: datetime | None = None
    is_stale: bool = False
    reason: str = "uninitialized"


class SupplyStatus(StrEnum):
    """Availability state for per-symbol program supply telemetry."""

    AVAILABLE = "AVAILABLE"
    UNKNOWN = "UNKNOWN"


class ProgramSupplySnapshot(BaseModel):
    """Cached per-symbol program (arbitrage / non-arbitrage) net buy telemetry."""

    symbol: str = Field(min_length=6, max_length=12)
    status: SupplyStatus = SupplyStatus.UNKNOWN
    source: str = "unknown"
    program_net_buy_krw: int | None = None
    non_arb_net_buy_krw: int | None = None
    arb_net_buy_krw: int | None = None
    program_delta_5m_krw: int | None = None
    updated_at: datetime | None = None
    is_stale: bool = False

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value


class FeatureSnapshot(BaseModel):
    """Compressed per-symbol feature bundle fed into triggers and LLM prompts."""

    symbol: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    orderbook: OrderbookFeatures
    trade_flow: TradeFlowFeatures
    price_context: PriceContextFeatures
    candles: CandleFeatures = Field(default_factory=CandleFeatures)
    market_regime: MarketRegimeSnapshot | None = None
    program_supply: ProgramSupplySnapshot | None = None
    detection_source: str = ""
    detected_elapsed_sec: float = Field(default=0.0, ge=0.0)
    reentry_count: int = Field(default=0, ge=0)

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value

    def to_llm_payload(self) -> dict[str, Any]:
        """Serialize into a compact JSON-ready structure minimizing prompt tokens."""
        return {
            "symbol": self.symbol,
            "ts": self.timestamp.isoformat(),
            "ob": {
                "bid1": self.orderbook.best_bid,
                "ask1": self.orderbook.best_ask,
                "bid_qty_5": self.orderbook.bid_total_5,
                "ask_qty_5": self.orderbook.ask_total_5,
                "bid_ask_ratio": round(self.orderbook.bid_ask_ratio_5, 3),
                "imbalance": round(self.orderbook.imbalance_5, 3),
                "spread_ticks": self.orderbook.spread_ticks,
                "bid_wall": self.orderbook.bid_wall.model_dump() if self.orderbook.bid_wall else None,
                "ask_wall": self.orderbook.ask_wall.model_dump() if self.orderbook.ask_wall else None,
            },
            "flow": {
                "buy_10s": self.trade_flow.buy_vol_10s,
                "sell_10s": self.trade_flow.sell_vol_10s,
                "buy_1m": self.trade_flow.buy_vol_1m,
                "sell_1m": self.trade_flow.sell_vol_1m,
                "str_10s": round(self.trade_flow.exec_strength_10s, 1),
                "str_1m": round(self.trade_flow.exec_strength_1m, 1),
                "str_delta": round(self.trade_flow.exec_strength_delta, 1),
                "tps_10s": round(self.trade_flow.ticks_per_sec_10s, 2),
                "tick_accel": round(self.trade_flow.tick_acceleration, 2),
            },
            "price": {
                "last": self.price_context.last_price,
                "vwap": round(self.price_context.vwap, 2),
                "vwap_dev_pct": round(self.price_context.vwap_deviation_pct, 3),
                "high_1m": self.price_context.high_1m,
                "low_1m": self.price_context.low_1m,
                "brk_1m_hi": self.price_context.breakout_1m_high,
                "brk_1m_lo": self.price_context.breakdown_1m_low,
            },
            "meta": {
                "source": self.detection_source,
                "elapsed_sec": round(self.detected_elapsed_sec, 1),
                "reentry_cnt": self.reentry_count,
            },
        }
