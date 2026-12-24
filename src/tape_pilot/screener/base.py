"""Base abstractions and metadata models for intraday stock screening and watchlists."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime, time
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

from tape_pilot.models.market import ConditionEvent
from tape_pilot.models.symbol import normalize_symbol


class WatchlistCandidate(BaseModel):
    """Screened stock candidate produced by a condition or ranking provider."""

    symbol: str = Field(min_length=6, max_length=12)
    detection_source: str = Field(min_length=1)
    priority: int = Field(default=10, ge=1, le=100)
    score: float = 0.0
    first_detected_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_detected_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    reentry_count: int = Field(default=0, ge=0)
    is_initial: bool = False

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value


class WatchlistMetadata(BaseModel):
    """Intraday detection metadata tracked per symbol for FeatureSnapshot & dashboard."""

    symbol: str = Field(min_length=6, max_length=12)
    detection_source: str
    first_detected_at: datetime
    last_detected_at: datetime
    reentry_count: int = Field(default=0, ge=0)
    priority: int = Field(default=10, ge=1, le=100)
    score: float = 0.0
    is_active_in_source: bool = True

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: object) -> object:
        return normalize_symbol(str(value)) if value is not None else value


@runtime_checkable
class MarketSubscriber(Protocol):
    """Subscription sink satisfied by KiwoomWSClient (or mock subscriber in tests)."""

    async def unsubscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = ("0B", "0D"),
    ) -> None: ...

    async def subscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = ("0B", "0D"),
    ) -> None: ...


@runtime_checkable
class ConditionWSClient(Protocol):
    """Condition search WS interface satisfied by KiwoomWSClient."""

    def on_condition(self, handler: Callable[[ConditionEvent], Awaitable[None]]) -> None: ...

    async def fetch_condition_list(self, *, timeout: float | None = None) -> dict[str, str]: ...

    async def register_condition_by_name(
        self,
        condition_name: str,
        *,
        stex_tp: str = "K",
        timeout: float | None = None,
    ) -> list[ConditionEvent]: ...

    async def unregister_condition_by_name(self, condition_name: str) -> None: ...


class ScreenerProvider(ABC):
    """Abstract base class for intraday stock candidate providers."""

    @abstractmethod
    async def refresh(self, now_kst: time | None = None) -> list[WatchlistCandidate]:
        """Refresh and return candidate stocks."""
