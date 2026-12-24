"""Unit tests for KiwoomRESTClient (TR headers, KRX enforcement, 401/429 handling)."""

from __future__ import annotations

import json

import httpx
import pytest

from tape_pilot.kiwoom.auth import KiwoomAuthManager
from tape_pilot.kiwoom.exceptions import (
    KiwoomAPIError,
    KiwoomOrderError,
    KiwoomRateLimitError,
    UnsupportedExchangeError,
)
from tape_pilot.kiwoom.rate_limiter import PriorityTokenBucketLimiter
from tape_pilot.kiwoom.rest_client import KiwoomRESTClient
from tape_pilot.kiwoom.schemas import (
    TR_ACCOUNT_DEPOSIT,
    TR_ORDER_AMEND,
    TR_ORDER_BUY,
    TR_ORDER_CANCEL,
    TR_ORDER_SELL,
    TR_ORDERABLE_CASH,
)
from tape_pilot.models.decision import OrderType


def _make_auth(http: httpx.AsyncClient) -> KiwoomAuthManager:
    return KiwoomAuthManager(
        base_url="https://mockapi.kiwoom.com",
        app_key="test-key",
        app_secret="test-secret",
        http_client=http,
    )


@pytest.mark.asyncio
async def test_order_and_account_trs_send_expected_headers_and_krx_payload() -> None:
    recorded: list[tuple[str, str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"token": "tok-abc", "expires_in": 3600})

        api_id = request.headers["api-id"]
        assert request.headers["authorization"] == "Bearer tok-abc"
        body = json.loads(request.content.decode("utf-8"))
        recorded.append((request.url.path, api_id, body))

        if api_id in (TR_ORDER_BUY, TR_ORDER_SELL, TR_ORDER_AMEND, TR_ORDER_CANCEL):
            return httpx.Response(
                200,
                json={"return_code": 0, "return_msg": "OK", "ord_no": "0001234", "dmst_stex_tp": "KRX"},
            )
        if api_id == TR_ACCOUNT_DEPOSIT:
            return httpx.Response(
                200,
                json={"return_code": 0, "entr": "10000000", "ord_alow_amt": "8500000"},
            )
        if api_id == TR_ORDERABLE_CASH:
            return httpx.Response(
                200,
                json={"return_code": 0, "ord_alow_amt": "8000000"},
            )
        raise AssertionError(f"Unexpected api-id: {api_id}")

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=20)
        client = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=_make_auth(http),
            rate_limiter=limiter,
            http_client=http,
        )

        buy = await client.place_buy_order(
            symbol="005930", quantity=10, order_type=OrderType.LIMIT, price=75_200
        )
        assert buy.order_no == "0001234"

        sell = await client.place_sell_order(
            symbol="A005930", quantity=10, order_type=OrderType.MARKET
        )
        assert sell.order_no == "0001234"

        amend = await client.amend_order(
            orig_order_no="0001234", symbol="005930", quantity=10, price=75_300
        )
        assert amend.order_no == "0001234"

        cancel = await client.cancel_order(orig_order_no="0001234", symbol="005930", quantity=0)
        assert cancel.order_no == "0001234"

        summary = await client.get_account_summary()
        assert summary.deposit_krw == 10_000_000
        assert summary.orderable_cash_krw == 8_500_000

        orderable = await client.get_orderable_cash(symbol="005930")
        assert orderable.orderable_cash_krw == 8_000_000

        await limiter.close()

    assert [item[1] for item in recorded] == [
        TR_ORDER_BUY,
        TR_ORDER_SELL,
        TR_ORDER_AMEND,
        TR_ORDER_CANCEL,
        TR_ACCOUNT_DEPOSIT,
        TR_ORDERABLE_CASH,
    ]
    # Verify KRX exchange & symbol normalization
    assert recorded[0][2]["dmst_stex_tp"] == "KRX"
    assert recorded[0][2]["trde_tp"] == "0"
    assert recorded[0][2]["ord_uv"] == "75200"
    assert recorded[1][2]["stk_cd"] == "005930"
    assert recorded[1][2]["trde_tp"] == "3"
    assert recorded[1][2]["ord_uv"] == ""


@pytest.mark.asyncio
async def test_blocks_nxt_exchange_and_invalid_krx_tick_price() -> None:
    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP call must not be made for invalid exchange/tick")

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(fail_if_called),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=10)
        client = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=_make_auth(http),
            rate_limiter=limiter,
            krx_only=True,
            http_client=http,
        )

        with pytest.raises(UnsupportedExchangeError):
            await client.place_buy_order(
                symbol="005930",
                quantity=5,
                order_type=OrderType.MARKET,
                exchange="NXT",
            )

        with pytest.raises(KiwoomOrderError, match="tick size"):
            await client.place_buy_order(
                symbol="005930",
                quantity=5,
                order_type=OrderType.LIMIT,
                price=75_250,  # invalid for >=50,000 tier (100 KRW tick)
            )
        await limiter.close()


@pytest.mark.asyncio
async def test_401_refreshes_token_and_retries_once() -> None:
    token_calls = 0
    api_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_calls, api_calls
        if request.url.path == "/oauth2/token":
            token_calls += 1
            return httpx.Response(200, json={"token": f"tok-{token_calls}", "expires_in": 3600})

        api_calls += 1
        if request.headers["authorization"] == "Bearer tok-1":
            return httpx.Response(401, json={"return_code": 8005, "return_msg": "Token expired"})
        return httpx.Response(200, json={"return_code": 0, "entr": "5000000", "ord_alow_amt": "5000000"})

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=10)
        client = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=_make_auth(http),
            rate_limiter=limiter,
            http_client=http,
        )
        summary = await client.get_account_summary()
        assert summary.deposit_krw == 5_000_000
        assert token_calls == 2
        assert api_calls == 2
        await limiter.close()


@pytest.mark.asyncio
async def test_429_retries_with_backoff_then_raises_on_exhaustion() -> None:
    sleeps: list[float] = []
    attempts = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"token": "tok-1", "expires_in": 3600})
        attempts += 1
        return httpx.Response(429, json={"return_code": 1700, "return_msg": "Too many requests"})

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=10)
        client = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=_make_auth(http),
            rate_limiter=limiter,
            min_request_interval_sec=0.0,
            max_429_retries=2,
            retry_base_seconds=0.25,
            http_client=http,
            sleep=fake_sleep,
        )
        with pytest.raises(KiwoomRateLimitError):
            await client.get_account_summary()

        assert attempts == 3
        assert sleeps == [0.25, 0.5]
        await limiter.close()


@pytest.mark.asyncio
async def test_nonzero_kiwoom_return_code_raises_api_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"token": "tok-1", "expires_in": 3600})
        return httpx.Response(200, json={"return_code": 20, "return_msg": "장 운영시간 아님"})

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=10)
        client = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=_make_auth(http),
            rate_limiter=limiter,
            http_client=http,
        )
        with pytest.raises(KiwoomAPIError, match="장 운영시간 아님") as exc_info:
            await client.place_buy_order(symbol="005930", quantity=1, order_type=OrderType.MARKET)
        assert exc_info.value.return_code == 20
        await limiter.close()


@pytest.mark.asyncio
async def test_string_zero_return_code_and_holdings_ranking_trs() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"return_code": "0", "token": "tok-str", "expires_in": 3600})
        api_id = request.headers["api-id"]
        seen.append((request.url.path, api_id))
        if api_id == "kt00018":
            return httpx.Response(200, json={"return_code": "0", "acnt_evlt_remn_indv_tot": []})
        if api_id == "ka10032":
            return httpx.Response(200, json={"return_code": "0", "trde_prica_upper": [{"stk_cd": "A005930"}]})
        return httpx.Response(200, json={"return_code": "0"})

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        limiter = PriorityTokenBucketLimiter(rate_per_sec=100.0, capacity=10)
        client = KiwoomRESTClient(
            base_url="https://mockapi.kiwoom.com",
            auth=_make_auth(http),
            rate_limiter=limiter,
            http_client=http,
        )
        holdings = await client.get_account_holdings()
        assert holdings["return_code"] == "0"
        ranking = await client.get_trading_value_ranking()
        assert ranking["trde_prica_upper"][0]["stk_cd"] == "A005930"
        await limiter.close()

    assert seen == [("/api/dostk/acnt", "kt00018"), ("/api/dostk/rkinfo", "ka10032")]

