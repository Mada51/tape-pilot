"""Ultra-low-latency LLM providers (Gemini Helium/Neon via google-genai, OpenAI/Ollama, Mock)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import httpx
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError

from tape_pilot.config import (
    AppSettings,
    LLMProviderType,
    StrategyConfig,
    ThinkingLevelSetting,
)
from tape_pilot.models.decision import ActionType, LLMDecision, OrderType

logger = logging.getLogger(__name__)


class LLMTokenUsage(BaseModel):
    """Token accounting metadata returned by an LLM call when available."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMResult(BaseModel):
    """Structured outcome of a Stage-2 LLM decision call for trading & SQLite logging."""

    decision: LLMDecision
    provider: str
    model: str
    latency_ms: float = Field(ge=0.0)
    usage: LLMTokenUsage = Field(default_factory=LLMTokenUsage)
    is_fallback: bool = False
    error: str | None = None
    raw_text: str | None = None


def _strip_json_fences(raw_text: str) -> str:
    """Strip accidental markdown code fences while keeping strict JSON validation intact."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _decision_json_schema() -> dict[str, Any]:
    """Return strict JSON Schema for LLMDecision."""
    schema = LLMDecision.model_json_schema()
    schema.setdefault("additionalProperties", False)
    return schema


class BaseLLMProvider(ABC):
    """Abstract base LLM provider with strict timeout, latency tracking, and safe HOLD fallback."""

    def __init__(
        self,
        *,
        provider_name: str,
        model: str,
        timeout_seconds: float = 5.0,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        self._provider_name = provider_name
        self._model = model
        self._timeout_seconds = timeout_seconds

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model(self) -> str:
        return self._model

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @abstractmethod
    async def _invoke(
        self,
        system_prompt: str,
        user_payload_json: str,
    ) -> tuple[str, LLMTokenUsage]:
        """Execute underlying provider API call and return `(raw_json_text, token_usage)`."""

    async def close(self) -> None:  # noqa: B027
        """Optional cleanup hook for underlying HTTP/SDK clients."""

    async def decide(
        self,
        system_prompt: str,
        user_payload_json: str,
        *,
        timeout_seconds: float | None = None,
    ) -> LLMResult:
        """Invoke LLM with strict timeout and Pydantic validation; never raises to callers."""
        effective_timeout = timeout_seconds if timeout_seconds is not None else self._timeout_seconds
        started = time.perf_counter()
        raw_text: str | None = None
        usage = LLMTokenUsage()

        try:
            raw_text, usage = await asyncio.wait_for(
                self._invoke(system_prompt, user_payload_json),
                timeout=effective_timeout,
            )
            cleaned = _strip_json_fences(raw_text)
            decision = LLMDecision.model_validate_json(cleaned)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return LLMResult(
                decision=decision,
                provider=self._provider_name,
                model=self._model,
                latency_ms=latency_ms,
                usage=usage,
                is_fallback=False,
                raw_text=raw_text,
            )
        except TimeoutError:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            err = f"timeout after {effective_timeout:.2f}s"
            logger.warning(
                "LLM %s/%s timed out (%.1fms); falling back to HOLD",
                self._provider_name,
                self._model,
                latency_ms,
            )
            return LLMResult(
                decision=LLMDecision.safe_hold(f"fallback: {err}"),
                provider=self._provider_name,
                model=self._model,
                latency_ms=latency_ms,
                usage=usage,
                is_fallback=True,
                error=err,
                raw_text=raw_text,
            )
        except (ValidationError, json.JSONDecodeError) as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            err = f"invalid_json_schema: {exc.__class__.__name__}"
            logger.warning(
                "LLM %s/%s returned invalid JSON/schema (%.1fms): %s",
                self._provider_name,
                self._model,
                latency_ms,
                exc,
            )
            return LLMResult(
                decision=LLMDecision.safe_hold(f"fallback: {err}"),
                provider=self._provider_name,
                model=self._model,
                latency_ms=latency_ms,
                usage=usage,
                is_fallback=True,
                error=err,
                raw_text=raw_text,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            err = f"provider_error: {exc.__class__.__name__}: {exc}"
            logger.warning(
                "LLM %s/%s failed (%.1fms): %s",
                self._provider_name,
                self._model,
                latency_ms,
                exc,
            )
            return LLMResult(
                decision=LLMDecision.safe_hold(f"fallback: {err}"),
                provider=self._provider_name,
                model=self._model,
                latency_ms=latency_ms,
                usage=usage,
                is_fallback=True,
                error=err,
                raw_text=raw_text,
            )


class GeminiProvider(BaseLLMProvider):
    """Gemini provider built on latest google-genai SDK using `thinking_level` (Helium/Neon).

    Uses `types.ThinkingConfig(thinking_level=...)` (never legacy `thinking_budget`) and
    Structured Output (`response_mime_type='application/json'`, `response_json_schema`).
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        thinking_level: ThinkingLevelSetting | str = ThinkingLevelSetting.LOW,
        timeout_seconds: float = 5.0,
        genai_client: Any | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("LLM_MODEL must be configured for GeminiProvider")
        super().__init__(
            provider_name="gemini",
            model=model.strip(),
            timeout_seconds=timeout_seconds,
        )
        self._api_key = api_key
        self._thinking_level = self._resolve_thinking_level(thinking_level)
        self._client = genai_client

    @staticmethod
    def _resolve_thinking_level(
        level: ThinkingLevelSetting | str,
    ) -> genai_types.ThinkingLevel:
        key = level.value.upper() if isinstance(level, ThinkingLevelSetting) else str(level).strip().upper()
        try:
            return genai_types.ThinkingLevel[key]
        except KeyError as exc:
            allowed = [m.name.lower() for m in genai_types.ThinkingLevel if m.name != "THINKING_LEVEL_UNSPECIFIED"]
            raise ValueError(
                f"Unsupported thinking_level {level!r}; allowed values: {allowed}"
            ) from exc

    @property
    def thinking_level(self) -> genai_types.ThinkingLevel:
        return self._thinking_level

    def _get_client(self) -> Any:
        if self._client is None:
            if not self._api_key.strip():
                raise ValueError("GEMINI_API_KEY must be configured for GeminiProvider")
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def close(self) -> None:
        """Close underlying google-genai client if initialized."""
        client = self._client
        if client is not None and hasattr(client, "close"):
            client.close()

    def build_generate_config(self, system_prompt: str) -> genai_types.GenerateContentConfig:
        """Construct GenerateContentConfig with `thinking_level` and strict JSON Schema."""
        return genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_json_schema=_decision_json_schema(),
            thinking_config=genai_types.ThinkingConfig(
                thinking_level=self._thinking_level,
            ),
        )

    async def _invoke(
        self,
        system_prompt: str,
        user_payload_json: str,
    ) -> tuple[str, LLMTokenUsage]:
        client = self._get_client()
        config = self.build_generate_config(system_prompt)
        response = await client.aio.models.generate_content(
            model=self._model,
            contents=user_payload_json,
            config=config,
        )
        raw_text = str(getattr(response, "text", "") or "")
        meta = getattr(response, "usage_metadata", None)
        usage = LLMTokenUsage(
            prompt_tokens=getattr(meta, "prompt_token_count", None) if meta is not None else None,
            completion_tokens=(
                getattr(meta, "candidates_token_count", None) if meta is not None else None
            ),
            total_tokens=getattr(meta, "total_token_count", None) if meta is not None else None,
        )
        return raw_text, usage


class OpenAICompatibleProvider(BaseLLMProvider):
    """OpenAI-compatible provider supporting OpenAI API and local Ollama (`OLLAMA_BASE_URL`)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.1,
        timeout_seconds: float = 5.0,
        use_json_object_mode: bool = False,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("LLM_MODEL must be configured for OpenAICompatibleProvider")
        if not base_url.strip():
            raise ValueError("base_url must be configured for OpenAICompatibleProvider")
        super().__init__(
            provider_name="openai_compat",
            model=model.strip(),
            timeout_seconds=timeout_seconds,
        )
        self._base_url = base_url.strip().rstrip("/")
        self._api_key = api_key.strip()
        self._temperature = temperature
        self._use_json_object_mode = use_json_object_mode
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout_seconds + 1.0,
            )
        return self._owned_client

    async def close(self) -> None:
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    def build_request_payload(
        self,
        system_prompt: str,
        user_payload_json: str,
    ) -> dict[str, Any]:
        """Build OpenAI/Ollama `/chat/completions` JSON payload with Structured Output."""
        if self._use_json_object_mode:
            response_format: dict[str, Any] = {"type": "json_object"}
        else:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "llm_decision",
                    "strict": True,
                    "schema": _decision_json_schema(),
                },
            }

        return {
            "model": self._model,
            "temperature": self._temperature,
            "response_format": response_format,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload_json},
            ],
        }

    async def _invoke(
        self,
        system_prompt: str,
        user_payload_json: str,
    ) -> tuple[str, LLMTokenUsage]:
        client = await self._get_client()
        url = "/chat/completions" if client.base_url.host else f"{self._base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload = self.build_request_payload(system_prompt, user_payload_json)
        response = await client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        body = response.json()

        choices = body.get("choices") or []
        if not choices:
            raise ValueError("Empty choices in OpenAI-compatible response")
        message = choices[0].get("message") or {}
        raw_text = str(message.get("content") or "")

        raw_usage = body.get("usage") or {}
        usage = LLMTokenUsage(
            prompt_tokens=raw_usage.get("prompt_tokens"),
            completion_tokens=raw_usage.get("completion_tokens"),
            total_tokens=raw_usage.get("total_tokens"),
        )
        return raw_text, usage


def _default_mock_tape_responder(ctx: dict[str, Any]) -> LLMDecision:
    """Deterministic KRX tape-reading rule used by MockLLMClient when no scripted queue is set."""
    ob = ctx.get("ob") or {}
    flow = ctx.get("flow") or {}
    px = ctx.get("px") or {}
    pos = ctx.get("pos")

    buy_ratio = float(flow.get("buy_ratio_10s", 0.5))
    bid_ask_ratio = float(ob.get("bid_ask_ratio_5", 1.0))
    vwap_gap = float(px.get("vwap_gap_pct", 0.0))
    spread = int(ob.get("spread_ticks", 1))
    last_px = int(px.get("last", 0))

    if pos is not None:
        if buy_ratio <= 0.40 or vwap_gap < 0.0:
            return LLMDecision(
                action=ActionType.SELL,
                confidence=0.85,
                order_type=OrderType.MARKET,
                limit_price=0,
                allocation_pct=1.0,
                take_profit_pct=1.5,
                stop_loss_pct=0.8,
                reason="보유 중 매도 체결 급증 및 VWAP 이탈로 선제 청산",
            )
        return LLMDecision(
            action=ActionType.HOLD,
            confidence=0.72,
            order_type=OrderType.MARKET,
            limit_price=0,
            allocation_pct=0.0,
            take_profit_pct=1.5,
            stop_loss_pct=0.8,
            reason="매수 수급 유지 및 추세 지속으로 보유 관망",
        )

    # Flat position: block fake bid wall wash or overheated VWAP gap
    if bid_ask_ratio >= 2.5 and buy_ratio <= 0.55:
        return LLMDecision(
            action=ActionType.HOLD,
            confidence=0.25,
            order_type=OrderType.MARKET,
            limit_price=0,
            allocation_pct=0.0,
            take_profit_pct=1.5,
            stop_loss_pct=0.8,
            reason="두꺼운 허매수벽 대비 체결 부진으로 설거지 의심 관망",
        )

    if buy_ratio >= 0.65 and 0.3 <= vwap_gap <= 3.5:
        order_type = OrderType.MARKET if spread <= 1 else OrderType.LIMIT
        limit_px = 0 if order_type == OrderType.MARKET else max(1, last_px)
        return LLMDecision(
            action=ActionType.BUY,
            confidence=0.82,
            order_type=order_type,
            limit_price=limit_px,
            allocation_pct=0.20,
            take_profit_pct=1.5,
            stop_loss_pct=0.8,
            reason="매도벽 시장가 소화 및 VWAP 상단 돌파 수급 가속",
        )

    return LLMDecision(
        action=ActionType.HOLD,
        confidence=0.45,
        order_type=OrderType.MARKET,
        limit_price=0,
        allocation_pct=0.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        reason="돌파 확신 부족으로 관망",
    )


class MockLLMClient(BaseLLMProvider):
    """Deterministic offline LLM client for CI, unit tests, and BOT_MODE=replay."""

    def __init__(
        self,
        *,
        responses: list[LLMDecision | str | Exception] | None = None,
        responder: Callable[[dict[str, Any]], LLMDecision] | None = None,
        simulated_delay_seconds: float = 0.0,
        timeout_seconds: float = 5.0,
        model: str = "mock-tape-reader",
    ) -> None:
        super().__init__(
            provider_name="mock",
            model=model,
            timeout_seconds=timeout_seconds,
        )
        self._queue: list[LLMDecision | str | Exception] = list(responses or [])
        self._responder = responder or _default_mock_tape_responder
        self._delay = max(0.0, simulated_delay_seconds)
        self.call_count = 0
        self.last_system_prompt: str | None = None
        self.last_user_payload: str | None = None

    async def _invoke(
        self,
        system_prompt: str,
        user_payload_json: str,
    ) -> tuple[str, LLMTokenUsage]:
        self.call_count += 1
        self.last_system_prompt = system_prompt
        self.last_user_payload = user_payload_json

        if self._delay > 0:
            await asyncio.sleep(self._delay)

        usage = LLMTokenUsage(
            prompt_tokens=max(1, len(system_prompt) // 4 + len(user_payload_json) // 4),
            completion_tokens=48,
            total_tokens=max(1, len(system_prompt) // 4 + len(user_payload_json) // 4 + 48),
        )

        if self._queue:
            nxt = self._queue.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            if isinstance(nxt, str):
                return nxt, usage
            return nxt.model_dump_json(), usage

        first_line = user_payload_json.splitlines()[0] if user_payload_json else "{}"
        ctx = json.loads(first_line)
        decision = self._responder(ctx)
        return decision.model_dump_json(), usage


def create_llm_provider(
    settings: AppSettings,
    strategy: StrategyConfig,
    *,
    use_review_model: bool = False,
) -> BaseLLMProvider:
    """Instantiate the configured BaseLLMProvider (Helium for scalping, Neon for review)."""
    timeout = min(settings.llm_timeout_seconds, strategy.llm.timeout_seconds)
    model_id = settings.llm_review_model if use_review_model else settings.llm_model
    thinking_level = (
        strategy.llm.review_thinking_level if use_review_model else strategy.llm.thinking_level
    )

    if settings.llm_provider == LLMProviderType.MOCK:
        return MockLLMClient(timeout_seconds=timeout)

    if settings.llm_provider == LLMProviderType.GEMINI:
        return GeminiProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=model_id,
            thinking_level=thinking_level,
            timeout_seconds=timeout,
        )

    if settings.llm_provider == LLMProviderType.OPENAI_COMPAT:
        return OpenAICompatibleProvider(
            base_url=settings.effective_openai_base_url,
            model=model_id,
            api_key=settings.openai_api_key.get_secret_value(),
            temperature=strategy.llm.temperature,
            timeout_seconds=timeout,
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
