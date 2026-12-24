"""Order, execution fill, position, and account domain models."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator

from tape_pilot.models.decision import OrderType
from tape_pilot.models.market import ExchangeType
from tape_pilot.models.symbol import normalize_symbol


class OrderSide(StrEnum):
    """Order side."""

    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(StrEnum):
    """Lifecycle status of an order."""

    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class PositionState(StrEnum):
    """Position lifecycle state preventing duplicate sell submissions."""

    OPEN = "OPEN"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"


class CloseReason(StrEnum):
    """Reason a position was closed."""

    LLM_SELL = "LLM_SELL"
    HARD_TP = "HARD_TP"
    HARD_SL = "HARD_SL"
    TRAILING_STOP = "TRAILING_STOP"
    EOD_CLOSE = "EOD_CLOSE"
    MANUAL = "MANUAL"


def compute_slippage_bps(side: OrderSide, expected_price: int | float, fill_price: int | float) -> float:
    """Compute signed execution slippage in basis points (positive = adverse slippage).

    - BUY:  (fill_price - expected_price) / expected_price * 10,000
    - SELL: (expected_price - fill_price) / expected_price * 10,000
    """
    if expected_price <= 0 or fill_price <= 0:
        return 0.0
    if side == OrderSide.BUY:
        return round(((fill_price - expected_price) / expected_price) * 10_000.0, 2)
    return round(((expected_price - fill_price) / expected_price) * 10_000.0, 2)


class OrderIntent(BaseModel):
    """Risk-approved order instruction passed to the broker executor."""

    symbol: str = Field(min_length=6, max_length=12)
    side: OrderSide
    order_type: OrderType
    quantity: int = Field(gt=0)
    limit_price: int = Field(default=0, ge=0)
    expected_price: int = Field(gt=0)
    exchange: ExchangeType = ExchangeType.KRX
    take_profit_pct: float | None = None
    stop_loss_pct: float | None = None
    trailing_stop_pct: float | None = None
    detection_source: str = ""
    decision_id: int | None = None
    close_reason: CloseReason | None = None
    reason: str = ""

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value


class OrderRecord(BaseModel):
    """Tracked order entity synchronized with broker and SQLite."""

    order_id: str
    kiwoom_ord_no: str | None = None
    decision_id: int | None = None
    symbol: str
    side: OrderSide
    order_type: OrderType
    req_price: int = Field(ge=0)
    req_qty: int = Field(gt=0)
    filled_qty: int = Field(default=0, ge=0)
    avg_fill_price: float = Field(default=0.0, ge=0.0)
    expected_price: int = Field(default=0, ge=0)
    status: OrderStatus = OrderStatus.PENDING
    exchange: ExchangeType = ExchangeType.KRX
    detection_source: str = ""
    take_profit_pct: float | None = None
    stop_loss_pct: float | None = None
    close_reason: CloseReason | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value


class FillEvent(BaseModel):
    """Real-time or simulated order fill notification (Kiwoom WS 00 / PaperBroker)."""

    kiwoom_ord_no: str
    order_id: str = ""
    orig_ord_no: str = ""
    symbol: str
    side: OrderSide
    status: str = ""
    order_qty: int = Field(default=0, ge=0)
    order_price: int = Field(default=0, ge=0)
    unfilled_qty: int = Field(default=0, ge=0)
    exec_price: int = Field(default=0, ge=0)
    exec_qty: int = Field(default=0, ge=0)
    cum_exec_qty: int | None = Field(default=None, ge=0)
    expected_price: int = Field(default=0, ge=0)
    slippage_bps: float = 0.0
    fee_krw: float = Field(default=0.0, ge=0.0)
    tax_krw: float = Field(default=0.0, ge=0.0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value


class BalanceEvent(BaseModel):
    """Real-time account position balance update (Kiwoom WS 04)."""

    symbol: str
    quantity: int = Field(ge=0)
    avg_entry_price: float = Field(ge=0.0)
    current_price: int = Field(default=0, ge=0)
    orderable_qty: int = Field(default=0, ge=0)
    pnl_pct: float = 0.0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value


class Position(BaseModel):
    """Active intraday position tracked by PositionMonitor (TP / SL / Trailing Stop / State)."""

    position_id: int | None = None
    symbol: str
    quantity: int = Field(gt=0)
    entry_avg_price: float = Field(gt=0.0)
    take_profit_pct: float = Field(gt=0.0)
    stop_loss_pct: float = Field(gt=0.0)
    trailing_stop_pct: float | None = Field(default=None, gt=0.0)
    trailing_activation_pct: float = Field(default=0.9, ge=0.0)
    trailing_min_profit_pct: float = Field(default=0.30, ge=0.0)
    trailing_activated: bool = False
    high_water_mark: float = Field(gt=0.0)
    state: PositionState = PositionState.OPEN
    detection_source: str = ""
    buy_fee_krw: float = Field(default=0.0, ge=0.0)
    closed_quantity: int = Field(default=0, ge=0)
    closed_value_krw: float = Field(default=0.0, ge=0.0)
    sell_fee_krw: float = Field(default=0.0, ge=0.0)
    sell_tax_krw: float = Field(default=0.0, ge=0.0)
    exit_price: float | None = None
    exit_reason: CloseReason | None = None
    realized_pnl_krw: float | None = None
    realized_pnl_pct: float | None = None
    opened_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    closed_at: datetime | None = None

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value

    @property
    def highest_price(self) -> float:
        """Alias for high_water_mark matching SQLite positions.highest_price."""
        return self.high_water_mark

    def update_high_water_mark(self, current_price: float) -> bool:
        """Advance highest price and arm trailing stop once activation_pct is reached."""
        updated = False
        if current_price > self.high_water_mark:
            self.high_water_mark = current_price
            updated = True
        if (
            self.trailing_stop_pct is not None
            and not self.trailing_activated
            and self.unrealized_pnl_pct(self.high_water_mark) >= self.trailing_activation_pct
        ):
            self.trailing_activated = True
        return updated

    def unrealized_pnl_krw(self, current_price: float) -> float:
        return (current_price - self.entry_avg_price) * self.quantity

    def unrealized_pnl_pct(self, current_price: float) -> float:
        return ((current_price - self.entry_avg_price) / self.entry_avg_price) * 100.0

    def drawdown_from_peak_pct(self, current_price: float) -> float:
        if self.high_water_mark <= 0:
            return 0.0
        return ((self.high_water_mark - current_price) / self.high_water_mark) * 100.0


class AccountSummary(BaseModel):
    """Account cash & orderable amount summary (Kiwoom REST kt00001 / kt00010)."""

    deposit_krw: int = Field(default=0, ge=0)
    orderable_cash_krw: int = Field(default=0, ge=0)
    d1_deposit_krw: int = Field(default=0, ge=0)
    d2_deposit_krw: int = Field(default=0, ge=0)
    raw: dict = Field(default_factory=dict)
