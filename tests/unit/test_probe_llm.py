"""Unit tests for scripts/probe_llm.py (Gemini model listing and sample strict-JSON latency probe)."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types as genai_types

from tape_pilot.config import AppSettings, LLMProviderType, StrategyConfig

_PROBE_LLM_PATH = Path(__file__).resolve().parents[2] / "scripts" / "probe_llm.py"
_SPEC = importlib.util.spec_from_file_location("probe_llm", _PROBE_LLM_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_PROBE_LLM = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PROBE_LLM)


@pytest.mark.asyncio
async def test_probe_llm_lists_models_and_validates_strict_json_with_thinking_level() -> None:
    captured: dict[str, Any] = {}

    fake_models = [
        SimpleNamespace(
            name="models/gemini-helium",
            display_name="Gemini Helium",
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-4-neon",
            display_name="Gemini 4 Neon",
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/text-embedding-004",
            display_name="Embedding",
            supported_actions=["embedContent"],
        ),
    ]

    class _FakeSyncModels:
        def list(self):
            return iter(fake_models)

    class _FakeAioModels:
        def __init__(self) -> None:
            self.calls = 0

        async def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            self.calls += 1
            captured["model"] = model
            captured["config"] = config
            captured["calls"] = self.calls
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "action": "BUY",
                        "confidence": 0.81,
                        "order_type": "MARKET",
                        "limit_price": 0,
                        "allocation_pct": 0.2,
                        "take_profit_pct": 1.5,
                        "stop_loss_pct": 0.8,
                        "reason": "매도1호가 소화 및 체결강도 급증",
                    },
                    ensure_ascii=False,
                ),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=280,
                    candidates_token_count=45,
                    total_token_count=325,
                ),
            )

    fake_client = SimpleNamespace(
        models=_FakeSyncModels(),
        aio=SimpleNamespace(models=_FakeAioModels()),
    )

    settings = AppSettings(
        _env_file=None,
        llm_provider=LLMProviderType.GEMINI,
        llm_model="gemini-helium",
        gemini_api_key="SUPER_SECRET_GEMINI_KEY",
    )
    strategy = StrategyConfig()
    out = io.StringIO()

    result = await _PROBE_LLM.run_llm_probe(
        settings=settings,
        strategy=strategy,
        timeout_override=5.0,
        list_models=True,
        genai_client=fake_client,
        out=out,
    )

    assert len(result["models"]) == 2
    assert {m["model_id"] for m in result["models"]} == {"gemini-helium", "gemini-4-neon"}
    assert result["timeout_seconds"] == pytest.approx(5.0)
    assert captured["calls"] == 2
    assert len(result["runs"]) == 2
    assert result["runs"][0]["label"] == "cold"
    assert result["runs"][1]["label"] == "warm"
    assert result["latency_comparison"]["cold_latency_ms"] >= 0.0
    assert result["latency_comparison"]["warm_latency_ms"] >= 0.0
    assert result["latency_comparison"]["all_strict_json_ok"] is True
    assert result["inference"]["strict_json_ok"] is True
    assert result["inference"]["decision"]["action"] == "BUY"
    assert result["inference"]["thinking_level"] == "LOW"
    assert captured["config"].thinking_config.thinking_level == genai_types.ThinkingLevel.LOW
    assert captured["config"].thinking_config.thinking_budget is None
    rendered = out.getvalue()
    assert "Cold vs Warm Latency Comparison" in rendered
    assert "SUPER_SECRET_GEMINI_KEY" not in rendered


def test_probe_llm_cli_timeout_and_runs_defaults() -> None:
    defaults = _PROBE_LLM._parse_args([])
    assert defaults.timeout == pytest.approx(5.0)
    assert defaults.runs == 2

    custom = _PROBE_LLM._parse_args(["--timeout", "7.5", "--runs", "3", "--no-list"])
    assert custom.timeout == pytest.approx(7.5)
    assert custom.runs == 3
    assert custom.no_list is True
