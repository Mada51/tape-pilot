"""Unit tests for AppSettings (.env) and StrategyConfig (config/strategy.yaml)."""

from __future__ import annotations

from datetime import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from tape_pilot.config import (
    DEFAULT_LIVE_REST_URL,
    DEFAULT_LIVE_WS_URL,
    DEFAULT_MOCK_REST_URL,
    DEFAULT_MOCK_WS_URL,
    AppSettings,
    BotMode,
    LLMProviderType,
    load_strategy_config,
)
from tape_pilot.models.decision import PersonalityPreset

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_default_app_settings_paper_mode() -> None:
    settings = AppSettings(_env_file=None)
    assert settings.bot_mode == BotMode.PAPER
    assert settings.llm_provider == LLMProviderType.GEMINI
    assert settings.llm_model == "gemini-helium"
    assert settings.llm_review_model == "gemini-4-neon"
    assert settings.effective_kiwoom_rest_url == DEFAULT_MOCK_REST_URL
    assert settings.effective_kiwoom_ws_url == DEFAULT_MOCK_WS_URL
    assert settings.effective_openai_base_url == "https://api.openai.com/v1"

    ollama_settings = AppSettings(_env_file=None, ollama_base_url="http://localhost:11434/v1/")
    assert ollama_settings.effective_openai_base_url == "http://localhost:11434/v1"


def test_live_mode_blocked_without_explicit_confirm() -> None:
    with pytest.raises(ValidationError, match="CONFIRM_LIVE_TRADING=YES"):
        AppSettings(_env_file=None, bot_mode=BotMode.LIVE, confirm_live_trading="")

    with pytest.raises(ValidationError, match="CONFIRM_LIVE_TRADING=YES"):
        AppSettings(_env_file=None, bot_mode=BotMode.LIVE, confirm_live_trading="yes")


def test_live_mode_allowed_with_confirm_and_uses_live_urls() -> None:
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.LIVE,
        confirm_live_trading="YES",
    )
    assert settings.effective_kiwoom_rest_url == DEFAULT_LIVE_REST_URL
    assert settings.effective_kiwoom_ws_url == DEFAULT_LIVE_WS_URL


def test_custom_url_overrides_and_secret_masking() -> None:
    settings = AppSettings(
        _env_file=None,
        kiwoom_app_key="super-secret-key",
        kiwoom_app_secret="super-secret-val",
        kiwoom_rest_base_url="https://custom.kiwoom.local/",
        kiwoom_ws_url="wss://custom.kiwoom.local/ws",
    )
    assert settings.effective_kiwoom_rest_url == "https://custom.kiwoom.local"
    assert settings.effective_kiwoom_ws_url == "wss://custom.kiwoom.local/ws"
    dumped = str(settings)
    assert "super-secret-key" not in dumped
    assert "super-secret-val" not in dumped


def test_validate_runtime_credentials() -> None:
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        llm_provider=LLMProviderType.GEMINI,
    )
    with pytest.raises(ValueError, match="KIWOOM_APP_KEY"):
        settings.validate_runtime_credentials()

    replay_mock = AppSettings(
        _env_file=None,
        bot_mode=BotMode.REPLAY,
        llm_provider=LLMProviderType.MOCK,
    )
    replay_mock.validate_runtime_credentials()


def test_load_strategy_yaml_confirmed_defaults() -> None:
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    assert strategy.preset == PersonalityPreset.AGGRESSIVE
    assert strategy.active_preset.min_confidence == pytest.approx(0.60)
    assert strategy.presets[PersonalityPreset.NEUTRAL].min_confidence == pytest.approx(0.70)
    assert strategy.presets[PersonalityPreset.CONSERVATIVE].min_confidence == pytest.approx(0.80)

    assert strategy.llm.thinking_level.value == "low"
    assert strategy.llm.timeout_seconds == pytest.approx(5.0)
    assert strategy.active_trigger_preset.entry_cooldown_seconds == 20
    assert strategy.triggers.for_preset(PersonalityPreset.NEUTRAL).entry_cooldown_seconds == 30
    assert strategy.triggers.post_exit_cooldown_sec == pytest.approx(180.0)
    assert strategy.triggers.max_reentries_per_symbol == 2
    assert strategy.triggers.min_hold_sec_for_llm_exit == pytest.approx(45.0)
    assert strategy.triggers.position_review_interval_seconds == 90
    assert strategy.triggers.time_stop_sec == pytest.approx(240.0)
    assert strategy.triggers.periodic_noise_min_pnl_pct == pytest.approx(-0.30)
    assert strategy.triggers.periodic_noise_max_pnl_pct == pytest.approx(0.50)
    assert strategy.triggers.urgent_vwap_break_pct == pytest.approx(-0.30)
    assert strategy.triggers.urgent_vwap_break_min_loss_pct == pytest.approx(-0.25)
    assert strategy.triggers.urgent_sell_min_tps_10s == pytest.approx(2.0)
    assert strategy.triggers.min_vwap_gap_pct == pytest.approx(0.15)
    assert strategy.triggers.fast_track_min_vwap_gap_pct == pytest.approx(0.15)
    assert strategy.triggers.fast_track_min_buy_vol_ratio_10s == pytest.approx(0.65)
    assert strategy.triggers.fast_track_min_exec_strength_10s == pytest.approx(140.0)

    assert strategy.screener.mode.value == "condition"
    assert strategy.screener.allow_fallback_trading is False
    assert [(c.name, c.start_time, c.end_time, c.priority) for c in strategy.screener.conditions] == [
        ("TAPE_GAP_NEW_HIGH", time(9, 2), time(9, 40), 1),
        ("TAPE_EARLY_BREAK", time(9, 2), time(10, 30), 2),
        ("TAPE_PULLBACK_REBREAK", time(9, 50), time(14, 45), 3),
    ]
    assert len(strategy.screener.fallback_watchlist) >= 1
    assert "005930" in strategy.screener.fallback_watchlist

    assert strategy.risk.max_positions == 3
    assert strategy.risk.max_daily_trades == 12
    assert strategy.risk.max_allocation_pct == pytest.approx(0.20)
    assert strategy.risk.daily_max_loss_pct == pytest.approx(-5.0)
    assert strategy.risk.entry_start == time(9, 2)
    assert strategy.risk.entry_end == time(15, 15)
    assert strategy.risk.entry_blackout_windows == ["11:30-14:00"]
    assert strategy.risk.active_blackout_window(time(12, 0)) == "11:30-14:00"
    assert strategy.risk.active_blackout_window(time(14, 0)) is None
    assert strategy.risk.force_close == time(15, 18)
    assert strategy.risk.trailing_stop_enabled is True
    assert strategy.risk.trailing_stop_activation_pct == pytest.approx(0.9)
    assert strategy.risk.trailing_stop_pct == pytest.approx(0.45)
    assert strategy.risk.trailing_min_profit_pct == pytest.approx(0.30)
    assert strategy.risk.llm_sell_weak_profit_guard_pct == pytest.approx(0.35)

    assert strategy.market_data.record_ticks_in_paper is True
    assert strategy.market_data.compress_recordings is True
    assert strategy.market_data.recording_retention_days == 30
    assert strategy.market_data.max_1m_candles == 120
    assert strategy.market_data.max_3m_candles == 120
    assert strategy.market_data.recent_3m_high_lookback == 10
    assert strategy.market_data.ema_fast_period == 5
    assert strategy.market_data.ema_slow_period == 20

    assert strategy.market_regime.enabled is True
    assert strategy.market_regime.risk_off_5m_drop_pct == pytest.approx(-0.25)
    assert strategy.market_regime.index_market_type == "2"
    assert strategy.market_regime.index_code == "201"
    assert strategy.market_regime.proxy_symbol == "069500"

    assert strategy.program_supply.enabled is True
    assert strategy.program_supply.symbol_poll_pacing_seconds == pytest.approx(0.40)
    assert strategy.program_supply.fetch_sector_program_detail is None
    from tape_pilot.config import ExecutionBackend, MarketDataSource

    assert strategy.program_supply.is_ka10010_enabled(MarketDataSource.PAPER) is False
    assert strategy.program_supply.is_ka10010_enabled(MarketDataSource.REAL_READONLY) is True
    assert strategy.program_supply.block_on_net_sell_surge is True
    assert strategy.program_supply.net_sell_surge_5m_krw == -1_000_000_000

    assert strategy.kiwoom.market_data_source == MarketDataSource.PAPER
    assert strategy.kiwoom.mock_min_request_interval_sec == pytest.approx(0.50)
    assert strategy.kiwoom.real_min_request_interval_sec == pytest.approx(0.25)
    assert strategy.execution.backend == ExecutionBackend.KIWOOM_PAPER

    assert strategy.telemetry.record_blocked_signals is True
    assert strategy.telemetry.blocked_signal_sample_interval_sec == pytest.approx(60.0)
    assert strategy.telemetry.skip_after_hours_blocked_signals is True
    assert strategy.triggers.max_last_1m_upper_wick_ratio == pytest.approx(0.70)
    assert strategy.triggers.min_last_1m_body_pct == pytest.approx(-0.80)


def test_risk_config_blackout_windows_validation_and_disable() -> None:
    from tape_pilot.config import RiskConfig

    disabled = RiskConfig(entry_blackout_windows=[])
    assert disabled.active_blackout_window(time(12, 30)) is None

    with pytest.raises(ValidationError, match="Blackout window"):
        RiskConfig(entry_blackout_windows=["14:00-11:30"])


def test_env_file_ignores_extra_third_party_keys_and_defaults_timeout_to_5s(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "BOT_MODE=paper",
                "GEMINI_API_KEY=dummy-gemini-key",
                "OPENAI_API_KEY=sk-dummy-openai-backup",
                "ANTHROPIC_API_KEY=sk-ant-dummy-claude-backup",
                "DEEPSEEK_API_KEY=sk-dummy-deepseek",
                "UNRELATED_TOOL_TOKEN=extra-ignored-value",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    settings = AppSettings(_env_file=env_file)
    assert settings.bot_mode == BotMode.PAPER
    assert settings.llm_timeout_seconds == pytest.approx(5.0)
    assert settings.openai_api_key.get_secret_value() == "sk-dummy-openai-backup"
    assert "sk-dummy-openai-backup" not in str(settings)
    assert "sk-ant-dummy-claude-backup" not in str(settings)


def test_llm_config_accepts_timeout_sec_alias() -> None:
    from tape_pilot.config import LLMConfig

    cfg = LLMConfig.model_validate({"timeout_sec": 6.5})
    assert cfg.timeout_seconds == pytest.approx(6.5)


def test_env_example_contains_no_real_secrets_and_matches_fields() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    defined_vars = {
        line.split("=", 1)[0].strip().lower()
        for line in env_example.splitlines()
        if line.strip() and not line.strip().startswith("#") and "=" in line
    }
    model_fields = set(AppSettings.model_fields.keys())
    assert model_fields == defined_vars
    assert "# ANTHROPIC_API_KEY=" in env_example
    assert "LLM_TIMEOUT_SECONDS=5.0" in env_example
