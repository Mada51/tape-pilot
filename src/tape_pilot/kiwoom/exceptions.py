"""Typed exceptions for Kiwoom REST and WebSocket operations."""

from __future__ import annotations


class KiwoomError(Exception):
    """Base exception for all Kiwoom integration failures."""


class KiwoomAuthError(KiwoomError):
    """Raised when OAuth token issuance or WS login fails."""


class KiwoomRateLimitError(KiwoomError):
    """Raised when REST rate limit retries (HTTP 429) are exhausted."""


class UnsupportedExchangeError(KiwoomError):
    """Raised when an unsupported exchange (e.g. NXT in paper mode) is requested."""


class KiwoomOrderError(KiwoomError):
    """Raised on invalid order parameters or order rejection."""


class ReadOnlyClientError(KiwoomError):
    """Raised when a read_only=True Kiwoom client attempts an order or account-mutation call."""


class KiwoomAPIError(KiwoomError):
    """Raised when Kiwoom REST returns a non-zero return_code or HTTP error."""

    def __init__(
        self,
        message: str,
        *,
        api_id: str = "",
        status_code: int | None = None,
        return_code: int | str | None = None,
    ) -> None:
        super().__init__(message)
        self.api_id = api_id
        self.status_code = status_code
        self.return_code = return_code


class KiwoomWebSocketError(KiwoomError):
    """Raised on Kiwoom WebSocket protocol or connection errors."""
