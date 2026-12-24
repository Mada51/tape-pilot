"""Async Kiwoom REST API client with OAuth, priority rate limiting, and KRX enforcement."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from tape_pilot.config import is_real_kiwoom_url
from tape_pilot.kiwoom.auth import KiwoomAuthManager
from tape_pilot.kiwoom.exceptions import (
    KiwoomAPIError,
    KiwoomOrderError,
    KiwoomRateLimitError,
    ReadOnlyClientError,
    UnsupportedExchangeError,
)
from tape_pilot.kiwoom.rate_limiter import PriorityTokenBucketLimiter, RequestPriority
from tape_pilot.kiwoom.schemas import (
    PATH_ACCOUNT,
    PATH_MRKCOND,
    PATH_ORDER,
    PATH_RANKING,
    PATH_SECT,
    PATH_STKINFO,
    TR_ACCOUNT_DEPOSIT,
    TR_ACCOUNT_HOLDINGS,
    TR_ORDER_AMEND,
    TR_ORDER_BUY,
    TR_ORDER_CANCEL,
    TR_ORDER_SELL,
    TR_ORDERABLE_CASH,
    TR_PROGRAM_STATUS,
    TR_RANKING_TRADING_VALUE,
    TR_SECTOR_INDEX,
    TR_SECTOR_PROGRAM,
    TR_STOCK_BASIC_INFO,
    TR_SYMBOL_PROGRAM_TREND,
    OrderResponse,
    build_account_deposit_payload,
    build_account_holdings_payload,
    build_amend_order_payload,
    build_cancel_order_payload,
    build_orderable_cash_payload,
    build_place_order_payload,
    build_program_status_payload,
    build_sector_index_payload,
    build_sector_program_payload,
    build_stock_basic_info_payload,
    build_symbol_program_trend_payload,
    build_trading_value_ranking_payload,
    is_success_return_code,
    parse_account_summary,
    parse_order_response,
)
from tape_pilot.models.decision import OrderType
from tape_pilot.models.krx_tick import is_valid_tick_price
from tape_pilot.models.market import ExchangeType
from tape_pilot.models.order import AccountSummary

logger = logging.getLogger(__name__)

DEFAULT_MOCK_MIN_REQUEST_INTERVAL_SEC = 0.50
DEFAULT_REAL_MIN_REQUEST_INTERVAL_SEC = 0.25
READ_ONLY_BLOCKED_PATHS = frozenset({PATH_ORDER.lower().rstrip("/")})
READ_ONLY_BLOCKED_TR_CODES = frozenset({
    TR_ORDER_BUY.lower(),
    TR_ORDER_SELL.lower(),
    TR_ORDER_AMEND.lower(),
    TR_ORDER_CANCEL.lower(),
})


class KiwoomRESTClient:
    """Async REST client for Kiwoom OpenAPI with read-only guard and global request pacing."""

    def __init__(
        self,
        *,
        base_url: str,
        auth: KiwoomAuthManager,
        rate_limiter: PriorityTokenBucketLimiter,
        krx_only: bool = True,
        read_only: bool = False,
        min_request_interval_sec: float | None = None,
        timeout_seconds: float = 10.0,
        max_429_retries: int = 3,
        retry_base_seconds: float = 0.5,
        http_client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._auth = auth
        self._rate_limiter = rate_limiter
        self._krx_only = krx_only
        self._read_only = bool(read_only)
        if min_request_interval_sec is None:
            self._min_request_interval_sec = (
                DEFAULT_REAL_MIN_REQUEST_INTERVAL_SEC
                if is_real_kiwoom_url(self._base_url)
                else DEFAULT_MOCK_MIN_REQUEST_INTERVAL_SEC
            )
        else:
            self._min_request_interval_sec = max(0.0, float(min_request_interval_sec))
        self._timeout = timeout_seconds
        self._max_429_retries = max_429_retries
        self._retry_base_seconds = retry_base_seconds
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None
        self._sleep = sleep
        self._clock = clock
        self._pacing_lock = asyncio.Lock()
        self._last_request_mono: float | None = None

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def min_request_interval_sec(self) -> float:
        return self._min_request_interval_sec

    async def __aenter__(self) -> KiwoomRESTClient:
        await self._get_client()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
            )
        return self._owned_client

    async def close(self) -> None:
        """Close internally owned httpx client."""
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    def _assert_writable(self, *, api_id: str, path: str) -> None:
        """Physically block order/mutation TRs and paths before any token or network call."""
        if not self._read_only:
            return
        norm_id = str(api_id).strip().lower()
        norm_path = str(path).strip().lower().rstrip("/")
        path_blocked = any(
            norm_path == blocked or norm_path.startswith(f"{blocked}/")
            for blocked in READ_ONLY_BLOCKED_PATHS
        )
        if norm_id in READ_ONLY_BLOCKED_TR_CODES or path_blocked:
            raise ReadOnlyClientError(
                f"Blocked order/mutation TR {api_id!r} on path {path!r}: "
                f"KiwoomRESTClient({self._base_url}) is read_only=True"
            )

    async def _wait_global_pacing(self) -> None:
        """Serialize global request spacing across concurrent loops to avoid HTTP 429 bursts."""
        interval = self._min_request_interval_sec
        if interval <= 0.0:
            return
        async with self._pacing_lock:
            now_mono = self._clock()
            if self._last_request_mono is not None:
                wait_sec = interval - (now_mono - self._last_request_mono)
                if wait_sec > 0.0:
                    await self._sleep(wait_sec)
                    now_mono = self._clock()
            self._last_request_mono = now_mono

    def _validate_exchange(self, exchange: ExchangeType | str) -> ExchangeType:
        try:
            resolved = ExchangeType(str(exchange).upper())
        except ValueError as exc:
            raise UnsupportedExchangeError(
                f"Exchange {exchange!r} is not supported; Kiwoom paper trading requires KRX only"
            ) from exc
        if self._krx_only and resolved != ExchangeType.KRX:
            raise UnsupportedExchangeError(
                f"Exchange {resolved.value} is blocked; only KRX is allowed"
            )
        return resolved

    def _validate_limit_price(self, order_type: OrderType, price: int) -> None:
        if order_type == OrderType.LIMIT:
            if price <= 0:
                raise KiwoomOrderError("Limit order price must be > 0")
            if not is_valid_tick_price(price):
                raise KiwoomOrderError(f"Limit price {price} violates 2023 KRX tick size rules")

    async def request(
        self,
        *,
        api_id: str,
        path: str,
        payload: dict[str, Any],
        priority: RequestPriority = RequestPriority.NORMAL,
        cont_yn: str = "N",
        next_key: str = "",
    ) -> dict[str, Any]:
        """Execute a globally paced, rate-limited, authenticated Kiwoom REST POST request."""
        # Physical read-only barrier: runs BEFORE rate limiter, OAuth token, or httpx
        self._assert_writable(api_id=api_id, path=path)

        client = await self._get_client()
        url = path if client.base_url.host else f"{self._base_url}{path}"

        auth_retried = False
        rate_retry = 0

        while True:
            await self._rate_limiter.acquire(priority)
            await self._wait_global_pacing()
            token = await self._auth.get_token()
            headers = {
                "api-id": api_id,
                "authorization": f"Bearer {token}",
                "Content-Type": "application/json;charset=UTF-8",
            }
            if cont_yn == "Y":
                headers["cont-yn"] = "Y"
                headers["next-key"] = next_key

            try:
                response = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                raise KiwoomAPIError(
                    f"HTTP transport error on TR {api_id}: {exc}",
                    api_id=api_id,
                ) from exc

            if response.status_code == 401 and not auth_retried:
                logger.warning("Kiwoom REST 401 on %s; refreshing OAuth token and retrying", api_id)
                self._auth.invalidate(expected_token=token)
                auth_retried = True
                continue

            if response.status_code == 429:
                if rate_retry >= self._max_429_retries:
                    raise KiwoomRateLimitError(
                        f"Kiwoom REST 429 rate limit exhausted on TR {api_id}"
                    )
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    delay = float(retry_after)
                else:
                    delay = self._retry_base_seconds * (2**rate_retry)
                rate_retry += 1
                logger.warning(
                    "Kiwoom REST 429 on %s; backing off %.2fs (attempt %d/%d)",
                    api_id,
                    delay,
                    rate_retry,
                    self._max_429_retries,
                )
                await self._sleep(delay)
                continue

            if response.status_code >= 400:
                raise KiwoomAPIError(
                    f"Kiwoom REST HTTP {response.status_code} on TR {api_id}",
                    api_id=api_id,
                    status_code=response.status_code,
                )

            try:
                data: dict[str, Any] = response.json()
            except ValueError as exc:
                raise KiwoomAPIError(
                    f"Invalid JSON response on TR {api_id}",
                    api_id=api_id,
                    status_code=response.status_code,
                ) from exc

            return_code = data.get("return_code")
            if return_code is not None and not is_success_return_code(return_code):
                raise KiwoomAPIError(
                    f"Kiwoom TR {api_id} rejected (code={return_code}): {data.get('return_msg', '')}",
                    api_id=api_id,
                    status_code=response.status_code,
                    return_code=return_code,
                )

            return data

    async def place_buy_order(
        self,
        *,
        symbol: str,
        quantity: int,
        order_type: OrderType = OrderType.MARKET,
        price: int = 0,
        exchange: ExchangeType | str = ExchangeType.KRX,
    ) -> OrderResponse:
        """Place a KRX buy order (TR: kt10000)."""
        self._assert_writable(api_id=TR_ORDER_BUY, path=PATH_ORDER)
        if quantity <= 0:
            raise KiwoomOrderError(f"Order quantity must be > 0, got {quantity}")
        resolved_exchange = self._validate_exchange(exchange)
        self._validate_limit_price(order_type, price)

        payload = build_place_order_payload(
            symbol=symbol,
            quantity=quantity,
            order_type=order_type,
            price=price,
            exchange=resolved_exchange,
        )
        data = await self.request(
            api_id=TR_ORDER_BUY,
            path=PATH_ORDER,
            payload=payload,
            priority=RequestPriority.HIGH,
        )
        return parse_order_response(data)

    async def place_sell_order(
        self,
        *,
        symbol: str,
        quantity: int,
        order_type: OrderType = OrderType.MARKET,
        price: int = 0,
        exchange: ExchangeType | str = ExchangeType.KRX,
    ) -> OrderResponse:
        """Place a KRX sell order (TR: kt10001)."""
        self._assert_writable(api_id=TR_ORDER_SELL, path=PATH_ORDER)
        if quantity <= 0:
            raise KiwoomOrderError(f"Order quantity must be > 0, got {quantity}")
        resolved_exchange = self._validate_exchange(exchange)
        self._validate_limit_price(order_type, price)

        payload = build_place_order_payload(
            symbol=symbol,
            quantity=quantity,
            order_type=order_type,
            price=price,
            exchange=resolved_exchange,
        )
        data = await self.request(
            api_id=TR_ORDER_SELL,
            path=PATH_ORDER,
            payload=payload,
            priority=RequestPriority.HIGH,
        )
        return parse_order_response(data)

    async def amend_order(
        self,
        *,
        orig_order_no: str,
        symbol: str,
        quantity: int,
        price: int,
        exchange: ExchangeType | str = ExchangeType.KRX,
    ) -> OrderResponse:
        """Amend an existing KRX order (TR: kt10002)."""
        self._assert_writable(api_id=TR_ORDER_AMEND, path=PATH_ORDER)
        if not orig_order_no.strip():
            raise KiwoomOrderError("orig_order_no is required for amend_order")
        if quantity <= 0:
            raise KiwoomOrderError(f"Amend quantity must be > 0, got {quantity}")
        resolved_exchange = self._validate_exchange(exchange)
        self._validate_limit_price(OrderType.LIMIT, price)

        payload = build_amend_order_payload(
            orig_order_no=orig_order_no,
            symbol=symbol,
            quantity=quantity,
            price=price,
            exchange=resolved_exchange,
        )
        data = await self.request(
            api_id=TR_ORDER_AMEND,
            path=PATH_ORDER,
            payload=payload,
            priority=RequestPriority.HIGH,
        )
        return parse_order_response(data)

    async def cancel_order(
        self,
        *,
        orig_order_no: str,
        symbol: str,
        quantity: int = 0,
        exchange: ExchangeType | str = ExchangeType.KRX,
    ) -> OrderResponse:
        """Cancel an existing KRX order (TR: kt10003). quantity=0 cancels remaining qty."""
        self._assert_writable(api_id=TR_ORDER_CANCEL, path=PATH_ORDER)
        if not orig_order_no.strip():
            raise KiwoomOrderError("orig_order_no is required for cancel_order")
        if quantity < 0:
            raise KiwoomOrderError(f"Cancel quantity must be >= 0, got {quantity}")
        resolved_exchange = self._validate_exchange(exchange)

        payload = build_cancel_order_payload(
            orig_order_no=orig_order_no,
            symbol=symbol,
            quantity=quantity,
            exchange=resolved_exchange,
        )
        data = await self.request(
            api_id=TR_ORDER_CANCEL,
            path=PATH_ORDER,
            payload=payload,
            priority=RequestPriority.HIGH,
        )
        return parse_order_response(data)

    async def get_account_summary(self, *, qry_tp: str = "2") -> AccountSummary:
        """Query account deposit & cash summary (TR: kt00001)."""
        data = await self.request(
            api_id=TR_ACCOUNT_DEPOSIT,
            path=PATH_ACCOUNT,
            payload=build_account_deposit_payload(qry_tp=qry_tp),
            priority=RequestPriority.NORMAL,
        )
        return parse_account_summary(data)

    async def get_account_holdings(
        self,
        *,
        qry_tp: str = "1",
        exchange: ExchangeType | str = ExchangeType.KRX,
    ) -> dict[str, Any]:
        """Query account holdings & evaluation balance (TR: kt00018)."""
        resolved_exchange = self._validate_exchange(exchange)
        return await self.request(
            api_id=TR_ACCOUNT_HOLDINGS,
            path=PATH_ACCOUNT,
            payload=build_account_holdings_payload(qry_tp=qry_tp, exchange=resolved_exchange),
            priority=RequestPriority.NORMAL,
        )

    async def get_orderable_cash(
        self,
        *,
        symbol: str,
        order_type: OrderType = OrderType.MARKET,
        price: int = 0,
    ) -> AccountSummary:
        """Query orderable cash for a target symbol (TR: kt00010)."""
        data = await self.request(
            api_id=TR_ORDERABLE_CASH,
            path=PATH_ACCOUNT,
            payload=build_orderable_cash_payload(
                symbol=symbol,
                order_type=order_type,
                price=price,
            ),
            priority=RequestPriority.NORMAL,
        )
        return parse_account_summary(data)

    async def get_trading_value_ranking(
        self,
        *,
        mrkt_tp: str = "000",
        mang_stk_incls: str = "0",
        stex_tp: str = "1",
    ) -> dict[str, Any]:
        """Query top trading value stocks ranking (TR: ka10032)."""
        return await self.request(
            api_id=TR_RANKING_TRADING_VALUE,
            path=PATH_RANKING,
            payload=build_trading_value_ranking_payload(
                mrkt_tp=mrkt_tp,
                mang_stk_incls=mang_stk_incls,
                stex_tp=stex_tp,
            ),
            priority=RequestPriority.LOW,
        )

    async def get_sector_index(
        self,
        *,
        mrkt_tp: str = "2",
        inds_cd: str = "201",
    ) -> dict[str, Any]:
        """Query sector/market index snapshot (TR: ka20001; default KOSPI200)."""
        return await self.request(
            api_id=TR_SECTOR_INDEX,
            path=PATH_SECT,
            payload=build_sector_index_payload(mrkt_tp=mrkt_tp, inds_cd=inds_cd),
            priority=RequestPriority.LOW,
        )

    async def get_stock_basic_info(self, *, symbol: str) -> dict[str, Any]:
        """Query stock basic info / current quote (TR: ka10001; used for proxy ETF fallback)."""
        return await self.request(
            api_id=TR_STOCK_BASIC_INFO,
            path=PATH_STKINFO,
            payload=build_stock_basic_info_payload(symbol=symbol),
            priority=RequestPriority.LOW,
        )

    async def get_symbol_program_trend(
        self,
        *,
        symbol: str,
        date: str,
        amt_qty_tp: str = "1",
    ) -> dict[str, Any]:
        """Query per-symbol intraday program trading trend (TR: ka90008)."""
        return await self.request(
            api_id=TR_SYMBOL_PROGRAM_TREND,
            path=PATH_MRKCOND,
            payload=build_symbol_program_trend_payload(
                symbol=symbol,
                date=date,
                amt_qty_tp=amt_qty_tp,
            ),
            priority=RequestPriority.LOW,
        )

    async def get_program_trading_status(
        self,
        *,
        date: str,
        mrkt_tp: str = "P00101",
        stex_tp: str = "1",
    ) -> dict[str, Any]:
        """Query market-wide per-symbol program trading status (TR: ka90004)."""
        return await self.request(
            api_id=TR_PROGRAM_STATUS,
            path=PATH_STKINFO,
            payload=build_program_status_payload(
                date=date,
                mrkt_tp=mrkt_tp,
                stex_tp=stex_tp,
            ),
            priority=RequestPriority.LOW,
        )

    async def get_sector_program_flow(self, *, symbol: str) -> dict[str, Any]:
        """Query sector/stock arbitrage & non-arbitrage program flow (TR: ka10010)."""
        return await self.request(
            api_id=TR_SECTOR_PROGRAM,
            path=PATH_SECT,
            payload=build_sector_program_payload(symbol=symbol),
            priority=RequestPriority.LOW,
        )
