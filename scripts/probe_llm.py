#!/usr/bin/env python3
"""Gemini / LLM Model Discovery & Low-Latency Strict JSON Probe (scripts/probe_llm.py).

Features:
  1. Lists available Gemini models for your `GEMINI_API_KEY` via `client.models.list()`,
     filtered to text/generateContent models (highlighting Helium / Neon / Flash candidates).
  2. Sends one realistic compressed `TAPE_EARLY_BREAK` KRX orderbook/trade JSON snapshot to
     the configured `LLM_MODEL` using `thinking_level` (default: "low", never thinking_budget)
     and reports `latency_ms`, token usage, raw JSON, and Strict `LLMDecision` parsing status.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from google import genai

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tape_pilot.config import (  # noqa: E402
    AppSettings,
    LLMProviderType,
    StrategyConfig,
    ThinkingLevelSetting,
    load_strategy_config,
)
from tape_pilot.llm_agent.client import (  # noqa: E402
    GeminiProvider,
    OpenAICompatibleProvider,
)
from tape_pilot.llm_agent.prompts import (  # noqa: E402
    build_system_prompt,
    serialize_decision_json,
)
from tape_pilot.models.decision import TriggerEvent, TriggerType  # noqa: E402
from tape_pilot.models.market import (  # noqa: E402
    FeatureSnapshot,
    OrderbookFeatures,
    OrderbookWall,
    PriceContextFeatures,
    TradeFlowFeatures,
)


def build_sample_snapshot() -> tuple[FeatureSnapshot, TriggerEvent]:
    """Create a realistic TAPE_EARLY_BREAK KRX breakout snapshot for latency probing."""
    now = datetime.now(UTC)
    snapshot = FeatureSnapshot(
        symbol="005930",
        timestamp=now,
        orderbook=OrderbookFeatures(
            best_bid=71_200,
            best_ask=71_300,
            bid_total_3=18_500,
            ask_total_3=24_000,
            bid_total_5=28_000,
            ask_total_5=35_000,
            bid_ask_ratio_5=0.80,
            imbalance_5=-0.111,
            spread_ticks=1,
            bid_wall=None,
            ask_wall=OrderbookWall(
                side="ASK",
                level=1,
                price=71_300,
                quantity=15_000,
                share_ratio=0.4286,
                multiplier=2.14,
            ),
        ),
        trade_flow=TradeFlowFeatures(
            tick_count_10s=28,
            tick_count_1m=84,
            buy_vol_10s=19_200,
            sell_vol_10s=6_400,
            buy_vol_1m=48_000,
            sell_vol_1m=27_000,
            buy_vol_ratio_10s=0.75,
            buy_vol_ratio_1m=0.64,
            exec_strength_10s=300.0,
            exec_strength_1m=177.8,
            exec_strength_delta=68.7,
            exec_strength_diff_10s=122.2,
            ticks_per_sec_10s=2.8,
            ticks_per_sec_1m=1.4,
            tick_acceleration=2.0,
            window_span_sec=65.0,
        ),
        price_context=PriceContextFeatures(
            last_price=71_300,
            vwap=70_450.0,
            vwap_deviation_pct=1.21,
            change_pct=4.85,
            high_1m=71_300,
            low_1m=70_900,
            high_5m=71_300,
            low_5m=70_200,
            day_high=71_300,
            day_low=69_800,
            from_high_1m_pct=0.0,
            from_day_high_pct=0.0,
            breakout_1m_high=True,
            breakdown_1m_low=False,
        ),
        detection_source="condition:TAPE_EARLY_BREAK",
        detected_elapsed_sec=22.5,
        reentry_count=0,
    )
    trigger = TriggerEvent(
        symbol="005930",
        trigger_type=TriggerType.ENTRY_FAST_TRACK,
        reason="sample_probe_breakout",
        snapshot=snapshot,
        triggered_at=now,
    )
    return snapshot, trigger


def list_gemini_models(
    client: Any,
    *,
    keyword_filter: str = "",
) -> list[dict[str, Any]]:
    """Call `client.models.list()` and filter to generateContent-capable Gemini models."""
    needle = keyword_filter.strip().lower()
    results: list[dict[str, Any]] = []

    for model in client.models.list():
        raw_name = str(getattr(model, "name", "") or "")
        model_id = raw_name.removeprefix("models/")
        display_name = str(getattr(model, "display_name", "") or "")
        actions = list(getattr(model, "supported_actions", None) or [])
        actions_lower = {str(a).lower() for a in actions}

        if actions_lower and "generatecontent" not in actions_lower:
            continue
        if "gemini" not in model_id.lower():
            continue
        if needle and needle not in model_id.lower() and needle not in display_name.lower():
            continue

        lower_id = model_id.lower()
        tier_hint = (
            "helium_scalping"
            if "helium" in lower_id
            else "neon_precision"
            if "neon" in lower_id
            else "flash_fast"
            if "flash" in lower_id
            else "other"
        )
        results.append(
            {
                "model_id": model_id,
                "display_name": display_name,
                "tier_hint": tier_hint,
            }
        )

    results.sort(key=lambda item: (item["tier_hint"], item["model_id"]))
    return results


def _emit(out: TextIO, title: str, payload: Any) -> None:
    out.write(f"\n{'=' * 72}\n")
    out.write(f"[LLM PROBE] {title}\n")
    out.write(f"{'=' * 72}\n")
    out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    out.flush()


async def _run_probe_calls(
    *,
    provider: GeminiProvider | OpenAICompatibleProvider,
    strategy: StrategyConfig,
    runs: int,
    extra_fields: dict[str, Any],
    out: TextIO,
    label_prefix: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    snapshot, trigger = build_sample_snapshot()
    sys_prompt = build_system_prompt(strategy.preset, strategy.active_preset)
    payload_json = serialize_decision_json(
        snapshot,
        trigger_event=trigger,
        position=None,
        available_cash_krw=10_000_000,
    )

    run_count = max(1, runs)
    run_summaries: list[dict[str, Any]] = []
    for idx in range(run_count):
        run_label = "cold" if idx == 0 else ("warm" if idx == 1 else f"warm_{idx}")
        llm_result = await provider.decide(sys_prompt, payload_json)
        entry: dict[str, Any] = {
            "run": idx + 1,
            "label": run_label,
            **extra_fields,
            "model": llm_result.model,
            "timeout_seconds": provider.timeout_seconds,
            "latency_ms": llm_result.latency_ms,
            "strict_json_ok": not llm_result.is_fallback,
            "is_fallback": llm_result.is_fallback,
            "error": llm_result.error,
            "usage": llm_result.usage.model_dump(),
            "decision": llm_result.decision.model_dump(mode="json"),
        }
        run_summaries.append(entry)
        _emit(
            out,
            f"{label_prefix} - Run {idx + 1}/{run_count} ({run_label}, {llm_result.latency_ms:.1f}ms)",
            entry,
        )

    cold_ms = run_summaries[0]["latency_ms"]
    warm_ms = run_summaries[-1]["latency_ms"] if len(run_summaries) >= 2 else cold_ms
    diff_ms = round(warm_ms - cold_ms, 2)
    improvement_pct = round(((cold_ms - warm_ms) / cold_ms) * 100.0, 1) if cold_ms > 0 else 0.0
    comparison: dict[str, Any] = {
        "model": provider.model,
        "timeout_seconds": provider.timeout_seconds,
        "runs": len(run_summaries),
        "cold_latency_ms": cold_ms,
        "warm_latency_ms": warm_ms if len(run_summaries) >= 2 else None,
        "diff_ms": diff_ms if len(run_summaries) >= 2 else None,
        "improvement_pct": improvement_pct if len(run_summaries) >= 2 else None,
        "all_strict_json_ok": all(r["strict_json_ok"] for r in run_summaries),
    }
    _emit(out, f"Cold vs Warm Latency Comparison ({provider.model})", comparison)
    return run_summaries, comparison


async def run_llm_probe(
    *,
    settings: AppSettings,
    strategy: StrategyConfig,
    model_override: str | None = None,
    thinking_level_override: str | None = None,
    timeout_override: float | None = None,
    runs: int = 2,
    list_models: bool = True,
    model_filter: str = "",
    skip_infer: bool = False,
    genai_client: Any | None = None,
    out: TextIO = sys.stdout,
) -> dict[str, Any]:
    """Run Gemini model discovery (`models.list()`) and 2-call cold vs warm strict-JSON latency probe."""
    model_id = (model_override or settings.llm_model).strip()
    thinking_level = thinking_level_override or strategy.llm.thinking_level.value
    effective_timeout = (
        float(timeout_override)
        if timeout_override is not None
        else max(settings.llm_timeout_seconds, strategy.llm.timeout_seconds)
    )
    if effective_timeout <= 0:
        raise ValueError("--timeout must be > 0")

    result_bundle: dict[str, Any] = {
        "provider": settings.llm_provider.value,
        "model": model_id,
        "thinking_level": thinking_level,
        "timeout_seconds": effective_timeout,
        "models": [],
        "runs": [],
        "latency_comparison": None,
        "inference": None,
    }

    if settings.llm_provider == LLMProviderType.GEMINI:
        api_key = settings.gemini_api_key.get_secret_value().strip()
        if genai_client is None and not api_key:
            raise ValueError("GEMINI_API_KEY must be set in .env to run Gemini LLM probe")
        client = genai_client or genai.Client(api_key=api_key)

        if list_models:
            discovered = list_gemini_models(client, keyword_filter=model_filter)
            result_bundle["models"] = discovered
            _emit(
                out,
                f"Available Gemini Models (count={len(discovered)}, filter={model_filter!r})",
                discovered,
            )

        if not skip_infer:
            provider = GeminiProvider(
                api_key=api_key,
                model=model_id,
                thinking_level=ThinkingLevelSetting(thinking_level.lower()),
                timeout_seconds=effective_timeout,
                genai_client=client,
            )
            try:
                run_summaries, comparison = await _run_probe_calls(
                    provider=provider,
                    strategy=strategy,
                    runs=runs,
                    extra_fields={"thinking_level": provider.thinking_level.value},
                    out=out,
                    label_prefix=f"Sample Scalping Decision Probe ({model_id})",
                )
                result_bundle["runs"] = run_summaries
                result_bundle["latency_comparison"] = comparison
                result_bundle["inference"] = run_summaries[-1]
            finally:
                if genai_client is None:
                    await provider.close()
    elif settings.llm_provider == LLMProviderType.OPENAI_COMPAT and not skip_infer:
        provider_oai = OpenAICompatibleProvider(
            base_url=settings.effective_openai_base_url,
            model=model_id,
            api_key=settings.openai_api_key.get_secret_value(),
            temperature=strategy.llm.temperature,
            timeout_seconds=effective_timeout,
        )
        try:
            run_summaries, comparison = await _run_probe_calls(
                provider=provider_oai,
                strategy=strategy,
                runs=runs,
                extra_fields={"base_url": settings.effective_openai_base_url},
                out=out,
                label_prefix=f"Sample OpenAI-Compatible Probe ({model_id})",
            )
            result_bundle["runs"] = run_summaries
            result_bundle["latency_comparison"] = comparison
            result_bundle["inference"] = run_summaries[-1]
        finally:
            await provider_oai.close()

    return result_bundle


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "List available Gemini models and probe 2-call cold vs warm scalping JSON latency "
            "with thinking_level."
        )
    )
    parser.add_argument("--model", default=None, help="Override LLM_MODEL from .env")
    parser.add_argument(
        "--thinking-level",
        default=None,
        choices=[lvl.value for lvl in ThinkingLevelSetting],
        help="Override llm.thinking_level (default from config/strategy.yaml, e.g. low)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Strict LLM call timeout in seconds (default: 5.0)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=2,
        help="Number of consecutive calls to compare cold vs warm latency (default: 2)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Only list models if combined with --skip-infer (default lists models AND probes)",
    )
    parser.add_argument(
        "--no-list",
        action="store_true",
        help="Skip client.models.list() and only run the sample JSON latency probe",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Substring filter for model listing (e.g. helium, neon, flash)",
    )
    parser.add_argument(
        "--skip-infer",
        action="store_true",
        help="Skip sample inference call (useful with --list-models)",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = _parse_args()
    settings = AppSettings()
    strategy = load_strategy_config(settings.strategy_config_path)
    try:
        asyncio.run(
            run_llm_probe(
                settings=settings,
                strategy=strategy,
                model_override=args.model,
                thinking_level_override=args.thinking_level,
                timeout_override=args.timeout,
                runs=args.runs,
                list_models=not args.no_list,
                model_filter=args.filter,
                skip_infer=args.skip_infer,
            )
        )
    except Exception as exc:
        sys.stderr.write(f"[LLM PROBE ERROR] {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
