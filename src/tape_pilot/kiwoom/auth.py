"""Kiwoom OAuth2 token acquisition, caching, and single-flight proactive refresh."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import httpx

from tape_pilot.kiwoom.exceptions import KiwoomAuthError
from tape_pilot.kiwoom.schemas import PATH_OAUTH_TOKEN, is_success_return_code

logger = logging.getLogger(__name__)

_KST = timezone(timedelta(hours=9))


@dataclass(slots=True)
class CachedToken:
    """Cached OAuth bearer token with wall-clock expiry timestamp (UTC epoch)."""

    access_token: str
    expires_at: float
    token_type: str = "Bearer"


def _parse_expiry_epoch(payload: dict[str, Any], now_epoch: float) -> float:
    """Parse Kiwoom `expires_dt` (YYYYMMDDHHMMSS in KST) or standard `expires_in` seconds."""
    expires_dt = payload.get("expires_dt")
    if isinstance(expires_dt, str) and expires_dt.strip():
        cleaned = expires_dt.strip()
        for fmt in ("%Y%m%d%H%M%S", "%Y-%m-%d %H:%M:%S"):
            try:
                parsed = datetime.strptime(cleaned, fmt).replace(tzinfo=_KST)
                return parsed.astimezone(UTC).timestamp()
            except ValueError:
                continue

    expires_in = payload.get("expires_in")
    if expires_in is not None:
        try:
            return now_epoch + max(1.0, float(expires_in))
        except (TypeError, ValueError):
            pass

    return now_epoch + 3600.0


class KiwoomAuthManager:
    """Async single-flight OAuth2 token manager for Kiwoom REST & WebSocket."""

    def __init__(
        self,
        *,
        base_url: str,
        app_key: str,
        app_secret: str,
        refresh_margin_seconds: int = 300,
        timeout_seconds: float = 10.0,
        http_client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._app_key = app_key
        self._app_secret = app_secret
        self._refresh_margin = refresh_margin_seconds
        self._timeout = timeout_seconds
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None
        self._clock = clock
        self._lock = asyncio.Lock()
        self._cached: CachedToken | None = None

    def _is_valid(self, token: CachedToken | None) -> bool:
        if token is None:
            return False
        return self._clock() < (token.expires_at - self._refresh_margin)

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
        """Close internally owned httpx client if created."""
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    def invalidate(self, expected_token: str | None = None) -> None:
        """Invalidate cached token (guarded by expected_token to avoid racing a fresh token)."""
        if self._cached is None:
            return
        if expected_token is None or self._cached.access_token == expected_token:
            self._cached = None

    async def get_token(self, *, force_refresh: bool = False) -> str:
        """Return a valid OAuth token, refreshing proactively via a single-flight lock."""
        if not force_refresh and self._is_valid(self._cached):
            assert self._cached is not None
            return self._cached.access_token

        async with self._lock:
            if not force_refresh and self._is_valid(self._cached):
                assert self._cached is not None
                return self._cached.access_token
            token = await self._fetch_token()
            self._cached = token
            return token.access_token

    async def _fetch_token(self) -> CachedToken:
        if not self._app_key or not self._app_secret:
            raise KiwoomAuthError("Kiwoom app_key and app_secret must be configured")

        client = await self._get_client()
        url = (
            PATH_OAUTH_TOKEN
            if client.base_url.host
            else f"{self._base_url}{PATH_OAUTH_TOKEN}"
        )
        body = {
            "grant_type": "client_credentials",
            "appkey": self._app_key,
            "secretkey": self._app_secret,
        }
        try:
            response = await client.post(
                url,
                json=body,
                headers={"Content-Type": "application/json;charset=UTF-8"},
            )
        except httpx.HTTPError as exc:
            raise KiwoomAuthError(f"Failed to connect to Kiwoom OAuth endpoint: {exc}") from exc

        if response.status_code >= 400:
            raise KiwoomAuthError(
                f"Kiwoom OAuth token request failed with HTTP {response.status_code}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise KiwoomAuthError("Kiwoom OAuth response was not valid JSON") from exc

        return_code = data.get("return_code")
        if return_code is not None and not is_success_return_code(return_code):
            msg = data.get("return_msg", "Unknown OAuth error")
            raise KiwoomAuthError(f"Kiwoom OAuth error (code={return_code}): {msg}")

        access_token = str(data.get("token") or data.get("access_token") or "").strip()
        if not access_token:
            raise KiwoomAuthError("Kiwoom OAuth response did not include an access token")

        expires_at = _parse_expiry_epoch(data, self._clock())
        token_type = str(data.get("token_type") or "Bearer")
        logger.info("Issued new Kiwoom OAuth token (expires_at=%.0f)", expires_at)
        return CachedToken(
            access_token=access_token,
            expires_at=expires_at,
            token_type=token_type,
        )
