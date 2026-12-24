"""Unit tests for LLM prompts, compact JSON serializer, GeminiProvider (thinking_level), OpenAI/Ollama, Mock, fallbacks, and Semaphore."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import types as genai_types

from tape_pilot.config import (
    AppSettings,
    LLMProviderType,
    StrategyConfig,
    ThinkingLevelSetting,
)
from tape_pilot.llm_agent import (
    GeminiProvider,
    LLMDecisionAgent,
    MockLLMClient,
    OpenAICompatibleProvider,
    build_system_prompt,
    create_llm_provider,
    serialize_decision_context,
    serialize_decision_json,
)
from tape_pilot.models.decision import (
    ActionType,
    LLMDecision,
    OrderType,
    PersonalityPreset,
    TriggerEvent,
    TriggerType,
)
from tape_pilot.models.market import (
    FeatureSnapshot,
    OrderbookFeatures,
    OrderbookWall,
    PriceContextFeatures,
    TradeFlowFeatures,
)
from tape_pilot.models.order import Position


def _sample_snapshot(ts: datetime | None = None, symbol: str = "005930") -> FeatureSnapshot:
    now = ts or datetime(2026, 12, 23, 0, 5, 30, tzinfo=UTC)
    return FeatureSnapshot(
        symbol=symbol,
        timestamp=now,
        orderbook=OrderbookFeatures(
            best_bid=71_200,
            best_ask=71_300,
            bid_total_3=18_000,
            ask_total_3=21_000,
            bid_total_5=25_000,
            ask_total_5=30_000,
            bid_ask_ratio_5=0.83,
            imbalance_5=-0.091,
            spread_ticks=1,
            ask_wall=OrderbookWall(
                side="ASK", level=1, price=71_300, quantity=12_000, share_ratio=0.4, multiplier=2.0
            ),
        ),
        trade_flow=TradeFlowFeatures(
            tick_count_10s=26,
            tick_count_1m=90,
            buy_vol_10s=15_000,
            sell_vol_10s=5_000,
            buy_vol_ratio_10s=0.75,
            buy_vol_ratio_1m=0.62,
            exec_strength_10s=300.0,
            exec_strength_1m=163.0,
            exec_strength_diff_10s=137.0,
            ticks_per_sec_10s=2.6,
            ticks_per_sec_1m=1.5,
            tick_acceleration=1.73,
            window_span_sec=65.0,
        ),
        price_context=PriceContextFeatures(
            last_price=71_300,
            vwap=70_500.0,
            vwap_deviation_pct=1.13,
            change_pct=4.5,
            high_1m=71_300,
            low_1m=70_900,
            day_high=71_300,
            from_high_1m_pct=0.0,
            from_day_high_pct=0.0,
            breakout_1m_high=True,
        ),
        detection_source="condition:TAPE_EARLY_BREAK",
        detected_elapsed_sec=25.0,
        reentry_count=1,
    )


def test_compressed_json_format_and_preset_prompt_injection() -> None:
    snap = _sample_snapshot()
    trig = TriggerEvent(
        symbol="005930",
        trigger_type=TriggerType.ENTRY_FAST_TRACK,
        reason="fast_track",
        snapshot=snap,
    )
    pos = Position(
        symbol="005930",
        quantity=10,
        entry_avg_price=71_000.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        trailing_stop_pct=0.5,
        high_water_mark=71_400.0,
        opened_at=snap.timestamp - timedelta(seconds=30),
    )

    ctx = serialize_decision_context(
        snap,
        trigger_event=trig,
        position=pos,
        available_cash_krw=9_500_000,
    )
    assert set(ctx.keys()) == {
        "sym",
        "src",
        "elapsed_s",
        "reentry",
        "trg",
        "px",
        "ob",
        "flow",
        "pos",
        "cash_krw",
    }
    assert ctx["sym"] == "005930"
    assert ctx["src"] == "condition:TAPE_EARLY_BREAK"
    assert ctx["trg"] == "ENTRY_FAST_TRACK"
    assert ctx["px"]["vwap_gap_pct"] == pytest.approx(1.13)
    assert ctx["ob"]["bid_ask_ratio_5"] == pytest.approx(0.83)
    assert ctx["flow"]["buy_ratio_10s"] == pytest.approx(0.75)
    assert ctx["pos"]["qty"] == 10
    assert ctx["cash_krw"] == 9_500_000

    # Ensure compact single-line JSON serialization parses cleanly
    raw_json = serialize_decision_json(snap, trigger_event=trig, available_cash_krw=9_500_000)
    assert "\n" not in raw_json
    parsed = json.loads(raw_json)
    assert parsed["pos"] is None

    # Verify dynamic preset injection in system prompt
    strategy = StrategyConfig()
    p_agg = build_system_prompt(PersonalityPreset.AGGRESSIVE, strategy.presets[PersonalityPreset.AGGRESSIVE])
    p_con = build_system_prompt(PersonalityPreset.CONSERVATIVE, strategy.presets[PersonalityPreset.CONSERVATIVE])
    assert "TAPE_EARLY_BREAK" in p_agg
    assert "허매수 함정" in p_agg
    assert "0.21%" in p_agg
    assert "+0.35%" in p_agg
    assert "AGGRESSIVE" in p_agg and "0.60" in p_agg
    assert "CONSERVATIVE" in p_con and "0.80" in p_con
    assert p_agg != p_con


@pytest.mark.asyncio
async def test_gemini_provider_uses_thinking_level_never_thinking_budget_and_parses_json() -> None:
    captured: dict[str, Any] = {}
    valid_json = json.dumps(
        {
            "action": "BUY",
            "confidence": 0.84,
            "order_type": "MARKET",
            "limit_price": 0,
            "allocation_pct": 0.2,
            "take_profit_pct": 1.6,
            "stop_loss_pct": 0.8,
            "reason": "매도1호가 시장가 소화 및 VWAP 상단 돌파 가속",
        },
        ensure_ascii=False,
    )

    class _FakeAioModels:
        async def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                text=valid_json,
                usage_metadata=SimpleNamespace(
                    prompt_token_count=310,
                    candidates_token_count=55,
                    total_token_count=365,
                ),
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeAioModels()))
    provider = GeminiProvider(
        api_key="test-key",
        model="gemini-helium",
        thinking_level=ThinkingLevelSetting.LOW,
        timeout_seconds=3.0,
        genai_client=fake_client,
    )

    res = await provider.decide("SYSTEM_PROMPT", '{"sym":"005930"}')
    assert res.is_fallback is False
    assert res.decision.action == ActionType.BUY
    assert res.decision.confidence == pytest.approx(0.84)
    assert res.model == "gemini-helium"
    assert res.usage.prompt_tokens == 310
    assert res.usage.total_tokens == 365
    assert res.latency_ms >= 0.0

    # Verify latest google-genai ThinkingConfig uses thinking_level=LOW and NEVER thinking_budget
    cfg: genai_types.GenerateContentConfig = captured["config"]
    assert captured["model"] == "gemini-helium"
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema is not None
    assert "action" in cfg.response_json_schema["properties"]
    assert cfg.thinking_config is not None
    assert cfg.thinking_config.thinking_level == genai_types.ThinkingLevel.LOW
    assert cfg.thinking_config.thinking_budget is None


@pytest.mark.asyncio
async def test_openai_compatible_provider_supports_openai_and_ollama() -> None:
    recorded_reqs: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    valid_reply = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "action": "HOLD",
                            "confidence": 0.4,
                            "order_type": "MARKET",
                            "limit_price": 0,
                            "allocation_pct": 0.0,
                            "take_profit_pct": 1.5,
                            "stop_loss_pct": 0.8,
                            "reason": "체결 가속 미흡으로 관망",
                        },
                        ensure_ascii=False,
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_reqs.append(
            (str(request.url), dict(request.headers), json.loads(request.content.decode("utf-8")))
        )
        return httpx.Response(200, json=valid_reply)

    # Local Ollama endpoint (no API key required)
    async with httpx.AsyncClient(
        base_url="http://localhost:11434/v1",
        transport=httpx.MockTransport(handler),
    ) as http:
        ollama = OpenAICompatibleProvider(
            base_url="http://localhost:11434/v1",
            model="qwen2.5:14b",
            api_key="",
            http_client=http,
        )
        res = await ollama.decide("SYS", '{"sym":"005930"}')
        assert res.is_fallback is False
        assert res.decision.action == ActionType.HOLD
        assert res.usage.total_tokens == 240

    url, headers, body = recorded_reqs[0]
    assert url.endswith("/chat/completions")
    assert "authorization" not in {k.lower() for k in headers}
    assert body["model"] == "qwen2.5:14b"
    assert body["response_format"]["type"] == "json_schema"


@pytest.mark.asyncio
async def test_safe_hold_fallback_on_broken_json_timeout_and_provider_error() -> None:
    # 1. Broken JSON -> safe HOLD fallback without raising
    broken_mock = MockLLMClient(responses=["{not valid json"])
    r_broken = await broken_mock.decide("SYS", '{"sym":"005930"}')
    assert r_broken.is_fallback is True
    assert r_broken.decision.action == ActionType.HOLD
    assert r_broken.decision.confidence == 0.0
    assert r_broken.decision.reason.startswith("fallback:")

    # 2. Schema violation (LIMIT order with limit_price=0) -> safe HOLD fallback
    bad_schema = json.dumps(
        {
            "action": "BUY",
            "confidence": 0.9,
            "order_type": "LIMIT",
            "limit_price": 0,
            "allocation_pct": 0.2,
            "take_profit_pct": 1.5,
            "stop_loss_pct": 0.8,
            "reason": "누락된 지정가",
        }
    )
    r_schema = await MockLLMClient(responses=[bad_schema]).decide("SYS", '{"sym":"005930"}')
    assert r_schema.is_fallback is True
    assert r_schema.decision.action == ActionType.HOLD

    # 3. Timeout exceeded -> safe HOLD fallback
    slow_mock = MockLLMClient(simulated_delay_seconds=0.2, timeout_seconds=0.03)
    r_timeout = await slow_mock.decide("SYS", '{"sym":"005930"}')
    assert r_timeout.is_fallback is True
    assert r_timeout.decision.action == ActionType.HOLD
    assert "timeout" in (r_timeout.error or "")

    # 4. Unexpected provider exception -> safe HOLD fallback
    err_mock = MockLLMClient(responses=[RuntimeError("network down")])
    r_err = await err_mock.decide("SYS", '{"sym":"005930"}')
    assert r_err.is_fallback is True
    assert r_err.decision.action == ActionType.HOLD
    assert "provider_error" in (r_err.error or "")


@pytest.mark.asyncio
async def test_llm_decision_agent_semaphore_bounds_concurrency() -> None:
    in_flight = 0
    peak_in_flight = 0

    class _TrackingProvider(MockLLMClient):
        async def _invoke(self, system_prompt: str, user_payload_json: str):
            nonlocal in_flight, peak_in_flight
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            try:
                await asyncio.sleep(0.03)
                return await super()._invoke(system_prompt, user_payload_json)
            finally:
                in_flight -= 1

    strategy = StrategyConfig()
    provider = _TrackingProvider(
        responses=[
            LLMDecision(
                action=ActionType.BUY,
                confidence=0.8,
                order_type=OrderType.MARKET,
                limit_price=0,
                allocation_pct=0.2,
                take_profit_pct=1.5,
                stop_loss_pct=0.8,
                reason="돌파 매수",
            )
            for _ in range(6)
        ]
    )
    agent = LLMDecisionAgent(
        strategy=strategy,
        provider=provider,
        max_concurrent_calls=2,
    )

    t0 = datetime(2026, 12, 23, 0, 5, 0, tzinfo=UTC)
    symbols = [f"00593{i}" for i in range(6)]
    for sym in symbols:
        agent.trigger_engine.register_symbol(sym, subscribed_at=t0)

    t_eval = t0 + timedelta(seconds=10)
    results = await asyncio.gather(
        *(
            agent.evaluate(
                _sample_snapshot(ts=t_eval, symbol=sym),
                available_cash_krw=10_000_000,
                now=t_eval,
            )
            for sym in symbols
        )
    )
    assert all(r.llm_result is not None and r.llm_result.decision.action == ActionType.BUY for r in results)
    assert peak_in_flight == 2


def test_create_llm_provider_switches_between_helium_and_neon_review_model() -> None:
    settings = AppSettings(
        _env_file=None,
        llm_provider=LLMProviderType.GEMINI,
        llm_model="gemini-helium",
        llm_review_model="gemini-4-neon",
        gemini_api_key="dummy-key",
    )
    strategy = StrategyConfig()

    scalp_provider = create_llm_provider(settings, strategy, use_review_model=False)
    assert isinstance(scalp_provider, GeminiProvider)
    assert scalp_provider.model == "gemini-helium"
    assert scalp_provider.thinking_level == genai_types.ThinkingLevel.LOW

    review_provider = create_llm_provider(settings, strategy, use_review_model=True)
    assert isinstance(review_provider, GeminiProvider)
    assert review_provider.model == "gemini-4-neon"
    assert review_provider.thinking_level == genai_types.ThinkingLevel.MEDIUM
