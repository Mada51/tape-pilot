"""Unit tests for KiwoomAuthManager (caching, proactive refresh, single-flight concurrency)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from tape_pilot.kiwoom.auth import KiwoomAuthManager
from tape_pilot.kiwoom.exceptions import KiwoomAuthError


@pytest.mark.asyncio
async def test_token_cached_and_proactively_refreshed() -> None:
    now = [1_700_000_000.0]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path == "/oauth2/token"
        return httpx.Response(
            200,
            json={"token": f"tok-{calls}", "expires_in": 1000, "token_type": "Bearer"},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="https://mockapi.kiwoom.com", transport=transport) as http:
        auth = KiwoomAuthManager(
            base_url="https://mockapi.kiwoom.com",
            app_key="k",
            app_secret="s",
            refresh_margin_seconds=300,
            http_client=http,
            clock=lambda: now[0],
        )

        # First call fetches tok-1 (expires at t + 1000, refresh threshold at t + 700)
        assert await auth.get_token() == "tok-1"
        assert calls == 1

        # Within valid window -> cached
        now[0] += 600
        assert await auth.get_token() == "tok-1"
        assert calls == 1

        # Crosses refresh margin (t + 750 >= t + 700) -> refreshes proactively
        now[0] += 150
        assert await auth.get_token() == "tok-2"
        assert calls == 2


@pytest.mark.asyncio
async def test_single_flight_prevents_concurrent_token_stampede() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return httpx.Response(200, json={"token": f"shared-{calls}", "expires_in": 3600})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="https://mockapi.kiwoom.com", transport=transport) as http:
        auth = KiwoomAuthManager(
            base_url="https://mockapi.kiwoom.com",
            app_key="k",
            app_secret="s",
            http_client=http,
        )

        tokens = await asyncio.gather(*(auth.get_token() for _ in range(10)))
        assert calls == 1
        assert tokens == ["shared-1"] * 10


@pytest.mark.asyncio
async def test_invalidate_guarded_by_expected_token() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"token": f"tok-{calls}", "expires_in": 3600})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="https://mockapi.kiwoom.com", transport=transport) as http:
        auth = KiwoomAuthManager(
            base_url="https://mockapi.kiwoom.com",
            app_key="k",
            app_secret="s",
            http_client=http,
        )
        t1 = await auth.get_token()
        assert t1 == "tok-1"

        # Invalidating with mismatched token should NOT drop the cached token
        auth.invalidate(expected_token="stale-tok")
        assert await auth.get_token() == "tok-1"
        assert calls == 1

        # Invalidating with matching token forces re-fetch
        auth.invalidate(expected_token="tok-1")
        assert await auth.get_token() == "tok-2"
        assert calls == 2


@pytest.mark.asyncio
async def test_parses_kiwoom_expires_dt_and_raises_on_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"return_code": 0, "token": "dt-tok", "expires_dt": "20991231235959"},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="https://mockapi.kiwoom.com", transport=transport) as http:
        auth = KiwoomAuthManager(
            base_url="https://mockapi.kiwoom.com",
            app_key="k",
            app_secret="s",
            http_client=http,
        )
        assert await auth.get_token() == "dt-tok"

    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"return_code": 8005, "return_msg": "Invalid key"})

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(err_handler),
    ) as http:
        auth = KiwoomAuthManager(
            base_url="https://mockapi.kiwoom.com",
            app_key="bad",
            app_secret="bad",
            http_client=http,
        )
        with pytest.raises(KiwoomAuthError):
            await auth.get_token()
