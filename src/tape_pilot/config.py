"""Application settings (.env) and strategy configuration (config/strategy.yaml)."""

from __future__ import annotations

from datetime import time
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlparse

import yaml
from pydantic import AliasChoices, BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from tape_pilot.models.decision import PersonalityPreset
from tape_pilot.models.market import ExchangeType
from tape_pilot.models.symbol import normalize_symbol

DEFAULT_MOCK_REST_URL = "https://mockapi.kiwoom.com"
DEFAULT_LIVE_REST_URL = "https://api.kiwoom.com"
DEFAULT_MOCK_WS_URL = "wss://mockapi.kiwoom.com:10000/api/dostk/websocket"
DEFAULT_LIVE_WS_URL = "wss://api.kiwoom.com:10000/api/dostk/websocket"


def is_real_kiwoom_url(url: str) -> bool:
    """Return True iff `url` targets the live Kiwoom production host (`api.kiwoom.com`)."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    return host == "api.kiwoom.com"


class BotMode(StrEnum):
    """Runtime execution mode."""

    REPLAY = "replay"
    PAPER = "paper"
    LIVE = "live"


class MarketDataSource(StrEnum):
    """Market data, condition search, and supply telemetry source."""

    PAPER = "paper"
    REAL_READONLY = "real_readonly"


class ExecutionBackend(StrEnum):
    """Order execution backend for paper/shadow sessions."""

    KIWOOM_PAPER = "kiwoom_paper"
    VIRTUAL = "virtual"


class LLMProviderType(StrEnum):
    """Supported LLM provider backends."""

    GEMINI = "gemini"
    OPENAI_COMPAT = "openai_compat"
    MOCK = "mock"


class LogFormat(StrEnum):
    """Log output formatting."""

    CONSOLE = "console"
    JSON = "json"


class PresetProfile(BaseModel):
    """LLM personality preset defining prompt tone and confidence gate."""

    min_confidence: float = Field(ge=0.0, le=1.0)
    prompt_style: str = Field(min_length=1)
    default_take_profit_pct: float = Field(gt=0.0, le=30.0)
    default_stop_loss_pct: float = Field(gt=0.0, le=30.0)


class ScreenerMode(StrEnum):
    """Intraday symbol discovery mode."""

    CONDITION = "condition"
    RANKING = "ranking"
    HYBRID = "hybrid"


class ConditionRuleConfig(BaseModel):
    """Named HTS condition search rule with active KST time window and priority."""

    name: str = Field(min_length=1)
    active_from: str = Field(default="09:00")
    active_to: str = Field(default="15:15")
    priority: int = Field(default=1, ge=1, le=100)

    @field_validator("active_from", "active_to")
    @classmethod
    def _validate_hhmm(cls, value: str) -> str:
        _parse_hhmm(value)
        return value

    @model_validator(mode="after")
    def _validate_window(self) -> ConditionRuleConfig:
        if _parse_hhmm(self.active_from) >= _parse_hhmm(self.active_to):
            raise ValueError(
                f"Condition {self.name!r} active_from ({self.active_from}) must be < active_to ({self.active_to})"
            )
        return self

    @property
    def start_time(self) -> time:
        return _parse_hhmm(self.active_from)

    @property
    def end_time(self) -> time:
        return _parse_hhmm(self.active_to)

    def is_active_at(self, current_kst: time) -> bool:
        return self.start_time <= current_kst <= self.end_time


def _default_conditions() -> list[ConditionRuleConfig]:
    return [
        ConditionRuleConfig(
            name="TAPE_EARLY_BREAK",
            active_from="09:02",
            active_to="10:30",
            priority=1,
        )
    ]


class ScreenerConfig(BaseModel):
    """Intraday stock screener and fallback watchlist configuration."""

    mode: ScreenerMode = ScreenerMode.CONDITION
    max_active_conditions: int = Field(default=10, ge=1, le=10)
    conditions: list[ConditionRuleConfig] = Field(default_factory=_default_conditions)
    refresh_interval_seconds: int = Field(default=240, ge=30, le=3600)
    max_watchlist_size: int = Field(default=8, ge=1, le=20)
    min_change_pct: float = Field(default=2.0)
    max_change_pct: float = Field(default=15.0)
    min_trading_value_krw: int = Field(default=10_000_000_000, ge=0)
    min_exec_strength: float = Field(default=110.0, ge=0.0)
    volume_spike_ratio: float = Field(default=2.0, ge=1.0)
    allow_fallback_trading: bool = False
    fallback_watchlist: list[str] = Field(
        default_factory=lambda: ["005930", "000660", "035420", "035720", "005380"],
        min_length=1,
    )

    @field_validator("fallback_watchlist")
    @classmethod
    def _normalize_fallback_symbols(cls, symbols: list[str]) -> list[str]:
        return [normalize_symbol(s) for s in symbols if s.strip()]

    @model_validator(mode="after")
    def _validate_change_bounds(self) -> ScreenerConfig:
        if self.min_change_pct >= self.max_change_pct:
            raise ValueError("screener.min_change_pct must be less than screener.max_change_pct")
        return self


class MarketDataConfig(BaseModel):
    """Ring buffer window and feature computation settings."""

    short_window_seconds: int = Field(default=10, ge=1)
    medium_window_seconds: int = Field(default=60, ge=10)
    long_window_seconds: int = Field(default=300, ge=60)
    max_ticks_per_symbol: int = Field(default=5000, ge=100)
    wall_volume_multiplier: float = Field(default=2.5, ge=1.1)
    record_ticks_in_paper: bool = False
    compress_recordings: bool = True
    recording_retention_days: int = Field(
        default=30,
        ge=1,
        le=3650,
        validation_alias=AliasChoices("recording_retention_days", "retention_days"),
    )
    max_1m_candles: int = Field(default=120, ge=5, le=1000)
    max_3m_candles: int = Field(default=120, ge=20, le=1000)
    recent_3m_high_lookback: int = Field(default=10, ge=1, le=60)
    ema_fast_period: int = Field(default=5, ge=2, le=50)
    ema_slow_period: int = Field(default=20, ge=5, le=200)

    @model_validator(mode="after")
    def _validate_windows(self) -> MarketDataConfig:
        if not (self.short_window_seconds < self.medium_window_seconds < self.long_window_seconds):
            raise ValueError("Windows must satisfy short < medium < long")
        if self.ema_fast_period >= self.ema_slow_period:
            raise ValueError("Candle EMAs must satisfy ema_fast_period < ema_slow_period")
        return self


class MarketRegimeConfig(BaseModel):
    """Market index / proxy regime gate configuration (fail-open to NEUTRAL on errors)."""

    enabled: bool = True
    poll_interval_seconds: float = Field(default=12.0, ge=3.0, le=300.0)
    index_market_type: str = Field(default="2")
    index_code: str = Field(default="201")
    proxy_symbol: str = Field(default="069500")
    risk_off_5m_drop_pct: float = Field(default=-0.25, le=0.0)
    risk_on_5m_rise_pct: float = Field(default=0.20, ge=0.0)
    risk_off_day_drop_pct: float = Field(default=-1.50, le=0.0)
    risk_on_day_rise_pct: float = Field(default=0.50, ge=0.0)
    stale_seconds: float = Field(default=90.0, ge=10.0, le=3600.0)


class ProgramSupplyConfig(BaseModel):
    """Per-symbol program (arbitrage / non-arbitrage) net buy cache configuration."""

    enabled: bool = True
    poll_interval_seconds: float = Field(default=25.0, ge=5.0, le=300.0)
    symbol_poll_pacing_seconds: float = Field(default=0.40, ge=0.0, le=10.0)
    fetch_sector_program_detail: bool | None = None
    block_on_net_sell_surge: bool = True
    net_sell_surge_5m_krw: int = Field(default=-1_000_000_000, le=0)
    stale_seconds: float = Field(default=120.0, ge=15.0, le=3600.0)

    def is_ka10010_enabled(
        self,
        market_data_source: MarketDataSource = MarketDataSource.PAPER,
    ) -> bool:
        """Auto-enable ka10010 arb/non-arb lookup on real_readonly, keep disabled on paper."""
        if self.fetch_sector_program_detail is not None:
            return self.fetch_sector_program_detail
        return market_data_source == MarketDataSource.REAL_READONLY


class KiwoomConfig(BaseModel):
    """Dual-Client market data source and global REST minimum request pacing intervals."""

    market_data_source: MarketDataSource = MarketDataSource.PAPER
    mock_min_request_interval_sec: float = Field(default=0.50, ge=0.0, le=10.0)
    real_min_request_interval_sec: float = Field(default=0.25, ge=0.0, le=10.0)

    def min_request_interval_for_url(self, base_url: str) -> float:
        if is_real_kiwoom_url(base_url):
            return self.real_min_request_interval_sec
        return self.mock_min_request_interval_sec


class TelemetryConfig(BaseModel):
    """Telemetry recording settings for post-market AI self-improvement (PR #7)."""

    record_blocked_signals: bool = True
    blocked_signal_sample_interval_sec: float = Field(default=60.0, ge=0.0, le=3600.0)
    skip_after_hours_blocked_signals: bool = True


class ThinkingLevelSetting(StrEnum):
    """Supported Gemini thinking_level values (latest google-genai SDK; never thinking_budget)."""

    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"


class LLMConfig(BaseModel):
    """Strategy-level LLM latency and reasoning tier controls."""

    thinking_level: ThinkingLevelSetting = ThinkingLevelSetting.LOW
    review_thinking_level: ThinkingLevelSetting = ThinkingLevelSetting.MEDIUM
    timeout_seconds: float = Field(
        default=5.0,
        gt=0.0,
        le=30.0,
        validation_alias=AliasChoices("timeout_seconds", "timeout_sec"),
    )
    max_concurrent_calls: int = Field(default=3, ge=1, le=20)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class TriggerPresetConfig(BaseModel):
    """Preset-specific Stage-1 entry thresholds and per-symbol cooldown."""

    entry_cooldown_seconds: int = Field(default=20, ge=1)
    min_buy_vol_ratio_10s: float = Field(default=0.62, ge=0.0, le=1.0)
    min_exec_strength_10s: float = Field(default=130.0, ge=0.0)
    min_exec_strength_delta_pp: float = Field(default=5.0)
    min_tps_10s: float = Field(default=2.0, ge=0.0)
    min_tick_acceleration: float = Field(default=1.3, ge=0.0)
    max_from_high_1m_pct: float = Field(default=-0.3, le=0.0)


def _default_trigger_presets() -> dict[PersonalityPreset, TriggerPresetConfig]:
    return {
        PersonalityPreset.AGGRESSIVE: TriggerPresetConfig(
            entry_cooldown_seconds=20,
            min_buy_vol_ratio_10s=0.62,
            min_exec_strength_10s=130.0,
            min_exec_strength_delta_pp=5.0,
            min_tps_10s=2.0,
            min_tick_acceleration=1.3,
            max_from_high_1m_pct=-0.3,
        ),
        PersonalityPreset.NEUTRAL: TriggerPresetConfig(
            entry_cooldown_seconds=30,
            min_buy_vol_ratio_10s=0.66,
            min_exec_strength_10s=145.0,
            min_exec_strength_delta_pp=8.0,
            min_tps_10s=2.5,
            min_tick_acceleration=1.5,
            max_from_high_1m_pct=-0.2,
        ),
        PersonalityPreset.CONSERVATIVE: TriggerPresetConfig(
            entry_cooldown_seconds=40,
            min_buy_vol_ratio_10s=0.72,
            min_exec_strength_10s=160.0,
            min_exec_strength_delta_pp=12.0,
            min_tps_10s=3.0,
            min_tick_acceleration=1.8,
            max_from_high_1m_pct=-0.1,
        ),
    }


class TriggerConfig(BaseModel):
    """Local Stage-1 entry pre-gates, preset entry rules, and held-position triggers."""

    warmup_seconds: float = Field(default=5.0, ge=0.0)
    min_ticks_10s: int = Field(default=5, ge=1)
    max_spread_ticks: int = Field(default=2, ge=1)
    min_vwap_gap_pct: float = Field(default=0.15)
    max_vwap_gap_pct: float = Field(default=5.0)
    fast_track_min_vwap_gap_pct: float = Field(default=0.15)
    fast_track_min_buy_vol_ratio_10s: float = Field(default=0.65, ge=0.0, le=1.0)
    fast_track_min_exec_strength_10s: float = Field(default=140.0, ge=0.0)
    fake_bid_ask_ratio_threshold: float = Field(default=3.5, gt=0.0)
    fake_buy_ratio_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    max_last_1m_upper_wick_ratio: float = Field(default=0.70, ge=0.0, le=1.0)
    min_last_1m_body_pct: float = Field(default=-0.80, le=0.0)
    stale_elapsed_seconds: float = Field(default=180.0, gt=0.0)
    stale_from_high_1m_pct: float = Field(default=-1.0, le=0.0)
    post_exit_cooldown_sec: float = Field(default=180.0, ge=0.0)
    max_reentries_per_symbol: int = Field(default=2, ge=0)
    min_hold_sec_for_llm_exit: float = Field(default=45.0, ge=0.0)
    position_review_interval_seconds: int = Field(
        default=90,
        ge=5,
        validation_alias=AliasChoices(
            "position_review_interval_seconds",
            "position_review_interval_sec",
        ),
    )
    time_stop_sec: float = Field(default=240.0, ge=0.0)
    periodic_noise_min_pnl_pct: float = Field(default=-0.30)
    periodic_noise_max_pnl_pct: float = Field(default=0.50)
    urgent_debounce_seconds: float = Field(default=5.0, ge=1.0)
    urgent_sell_buy_ratio_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    urgent_sell_min_tps_10s: float = Field(default=2.0, ge=0.0)
    urgent_sell_peak_drawdown_pct: float = Field(default=0.3, ge=0.0)
    urgent_vwap_break_pct: float = Field(default=-0.30, le=0.0)
    urgent_vwap_break_min_loss_pct: float = Field(default=-0.25, le=0.0)
    urgent_bid_top3_drop_pct: float = Field(default=50.0, gt=0.0, le=100.0)
    presets: dict[PersonalityPreset, TriggerPresetConfig] = Field(
        default_factory=_default_trigger_presets
    )

    def for_preset(self, preset: PersonalityPreset) -> TriggerPresetConfig:
        return self.presets[preset]


def _parse_hhmm(value: str) -> time:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM time format, got {value!r}")
    return time(hour=int(parts[0]), minute=int(parts[1]))


def _parse_blackout_window(window: str) -> tuple[time, time]:
    parts = [p.strip() for p in window.split("-")]
    if len(parts) != 2:
        raise ValueError(f"Expected 'HH:MM-HH:MM' blackout window, got {window!r}")
    start_t = _parse_hhmm(parts[0])
    end_t = _parse_hhmm(parts[1])
    if start_t >= end_t:
        raise ValueError(f"Blackout window start must be < end, got {window!r}")
    return start_t, end_t


class RiskConfig(BaseModel):
    """Deterministic risk limits, trading hours, and trailing stop configuration."""

    max_positions: int = Field(default=3, ge=1, le=20)
    max_daily_trades: int = Field(default=12, ge=0, le=500)
    max_allocation_pct: float = Field(default=0.20, gt=0.0, le=1.0)
    daily_max_loss_pct: float = Field(default=-5.0, lt=0.0, ge=-50.0)
    min_order_amount_krw: int = Field(default=100_000, ge=1_000)
    entry_start_time: str = Field(default="09:02")
    entry_end_time: str = Field(default="15:15")
    entry_blackout_windows: list[str] = Field(default_factory=lambda: ["11:30-14:00"])
    force_close_time: str = Field(default="15:18")
    min_take_profit_pct: float = Field(default=0.6, gt=0.0)
    max_take_profit_pct: float = Field(default=4.0, gt=0.0)
    min_stop_loss_pct: float = Field(default=0.4, gt=0.0)
    max_stop_loss_pct: float = Field(default=2.0, gt=0.0)
    trailing_stop_enabled: bool = True
    trailing_stop_pct: float = Field(default=0.45, gt=0.0, le=20.0)
    trailing_stop_activation_pct: float = Field(
        default=0.9,
        ge=0.0,
        le=20.0,
        validation_alias=AliasChoices(
            "trailing_stop_activation_pct",
            "trailing_activation_pct",
        ),
    )
    trailing_min_profit_pct: float = Field(default=0.30, ge=0.0, le=20.0)
    llm_sell_weak_profit_guard_pct: float = Field(default=0.35, ge=0.0, le=5.0)
    unfilled_order_timeout_seconds: int = Field(default=10, ge=1, le=120)

    @field_validator("entry_start_time", "entry_end_time", "force_close_time")
    @classmethod
    def _validate_time_format(cls, value: str) -> str:
        _parse_hhmm(value)
        return value

    @field_validator("entry_blackout_windows")
    @classmethod
    def _validate_blackout_windows(cls, windows: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw in windows:
            w = raw.strip()
            if not w:
                continue
            _parse_blackout_window(w)
            cleaned.append(w)
        return cleaned

    @model_validator(mode="after")
    def _validate_bounds(self) -> RiskConfig:
        start = _parse_hhmm(self.entry_start_time)
        end = _parse_hhmm(self.entry_end_time)
        force_close = _parse_hhmm(self.force_close_time)
        if not (start < end < force_close):
            raise ValueError(
                "Trading times must satisfy entry_start_time < entry_end_time < force_close_time"
            )
        if self.min_take_profit_pct > self.max_take_profit_pct:
            raise ValueError("min_take_profit_pct must be <= max_take_profit_pct")
        if self.min_stop_loss_pct > self.max_stop_loss_pct:
            raise ValueError("min_stop_loss_pct must be <= max_stop_loss_pct")
        return self

    @property
    def entry_start(self) -> time:
        return _parse_hhmm(self.entry_start_time)

    @property
    def entry_end(self) -> time:
        return _parse_hhmm(self.entry_end_time)

    @property
    def force_close(self) -> time:
        return _parse_hhmm(self.force_close_time)

    def active_blackout_window(self, current_kst: time) -> str | None:
        """Return matching blackout window label (e.g. '11:30-14:00') if `current_kst` falls inside it."""
        for window in self.entry_blackout_windows:
            start_t, end_t = _parse_blackout_window(window)
            if start_t <= current_kst < end_t:
                return window
        return None


class ExecutionConfig(BaseModel):
    """Order execution backend, simulation fee/tax rates, and daily journal export directory."""

    backend: ExecutionBackend = ExecutionBackend.KIWOOM_PAPER
    buy_fee_rate: float = Field(default=0.00015, ge=0.0, le=0.05)
    sell_fee_rate: float = Field(default=0.00015, ge=0.0, le=0.05)
    sell_tax_rate: float = Field(default=0.0018, ge=0.0, le=0.05)
    initial_paper_cash_krw: int = Field(default=10_000_000, gt=0)
    export_dir: str = Field(default="exports")


def _default_presets() -> dict[PersonalityPreset, PresetProfile]:
    return {
        PersonalityPreset.AGGRESSIVE: PresetProfile(
            min_confidence=0.60,
            prompt_style="공격적 단타 모멘텀 추종",
            default_take_profit_pct=1.5,
            default_stop_loss_pct=0.8,
        ),
        PersonalityPreset.NEUTRAL: PresetProfile(
            min_confidence=0.70,
            prompt_style="균형형 단타 선별 진입",
            default_take_profit_pct=1.3,
            default_stop_loss_pct=0.7,
        ),
        PersonalityPreset.CONSERVATIVE: PresetProfile(
            min_confidence=0.80,
            prompt_style="보수적 확인 돌파 진입",
            default_take_profit_pct=1.0,
            default_stop_loss_pct=0.5,
        ),
    }


class StrategyConfig(BaseModel):
    """Top-level strategy configuration loaded from config/strategy.yaml."""

    preset: PersonalityPreset = PersonalityPreset.AGGRESSIVE
    presets: dict[PersonalityPreset, PresetProfile] = Field(default_factory=_default_presets)
    screener: ScreenerConfig = Field(default_factory=ScreenerConfig)
    market_data: MarketDataConfig = Field(default_factory=MarketDataConfig)
    market_regime: MarketRegimeConfig = Field(default_factory=MarketRegimeConfig)
    program_supply: ProgramSupplyConfig = Field(default_factory=ProgramSupplyConfig)
    kiwoom: KiwoomConfig = Field(default_factory=KiwoomConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    triggers: TriggerConfig = Field(default_factory=TriggerConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @model_validator(mode="after")
    def _validate_active_preset_exists(self) -> StrategyConfig:
        if self.preset not in self.presets:
            raise ValueError(f"Selected preset {self.preset!r} is missing from presets map")
        if self.preset not in self.triggers.presets:
            raise ValueError(f"Selected preset {self.preset!r} is missing from triggers.presets")
        return self

    @property
    def active_preset(self) -> PresetProfile:
        return self.presets[self.preset]

    @property
    def active_trigger_preset(self) -> TriggerPresetConfig:
        return self.triggers.presets[self.preset]


class AppSettings(BaseSettings):
    """Environment-backed runtime settings (reads `.env` and OS env vars)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Execution mode & safety
    bot_mode: BotMode = BotMode.PAPER
    confirm_live_trading: str = ""

    # Paths & logging
    strategy_config_path: Path = Path("config/strategy.yaml")
    sqlite_db_path: Path = Path("data/tape_pilot.db")
    log_level: str = "INFO"
    log_format: LogFormat = LogFormat.CONSOLE
    log_file_path: Path | None = None

    # Kiwoom REST & WebSocket credentials/settings (primary trade/paper keys)
    kiwoom_app_key: SecretStr = SecretStr("")
    kiwoom_app_secret: SecretStr = SecretStr("")
    kiwoom_account_no: SecretStr = SecretStr("")
    # Optional Dual-Client read-only data credentials (real | paper; blank inherits strategy.yaml)
    kiwoom_data_app_key: SecretStr = SecretStr("")
    kiwoom_data_app_secret: SecretStr = SecretStr("")
    kiwoom_data_env: str = ""
    kiwoom_rest_base_url: str = ""
    kiwoom_ws_url: str = ""
    kiwoom_exchange: ExchangeType = ExchangeType.KRX
    kiwoom_rest_rate_limit_per_sec: float = Field(default=3.0, gt=0.0)
    kiwoom_rest_burst_capacity: int = Field(default=5, ge=1)
    kiwoom_http_timeout_seconds: float = Field(default=10.0, gt=0.0)
    kiwoom_token_refresh_margin_seconds: int = Field(default=300, ge=0)
    kiwoom_ws_reconnect_base_seconds: float = Field(default=1.0, gt=0.0)
    kiwoom_ws_reconnect_max_seconds: float = Field(default=30.0, gt=0.0)
    kiwoom_ws_ping_interval_seconds: float = Field(default=20.0, gt=0.0)

    # LLM provider settings (Helium for scalping, Neon for precision/review via .env)
    llm_provider: LLMProviderType = LLMProviderType.GEMINI
    llm_model: str = "gemini-helium"
    llm_review_model: str = "gemini-4-neon"
    eod_optimizer_model: str = "gemini-4-neon"
    llm_timeout_seconds: float = Field(default=5.0, gt=0.0)
    llm_max_concurrent_calls: int = Field(default=3, ge=1)
    gemini_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = ""

    # Offline replay settings
    replay_file_path: Path = Path("data/replays/sample_all_scenarios.jsonl")
    replay_speed: float = Field(default=0.0, ge=0.0)

    # Real-time monitoring dashboard
    dashboard_enabled: bool = True
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = Field(default=8000, ge=1, le=65535)
    dashboard_username: str = ""
    dashboard_password: SecretStr = SecretStr("")

    @property
    def dashboard_basic_auth_enabled(self) -> bool:
        return bool(
            self.dashboard_username.strip()
            and self.dashboard_password.get_secret_value().strip()
        )

    @field_validator("log_file_path", mode="before")
    @classmethod
    def _empty_path_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("kiwoom_data_env", mode="before")
    @classmethod
    def _normalize_data_env(cls, value: object) -> str:
        if value is None:
            return ""
        cleaned = str(value).strip().lower()
        if cleaned not in ("", "paper", "real"):
            raise ValueError(f"KIWOOM_DATA_ENV must be '', 'paper', or 'real'; got {value!r}")
        return cleaned

    @model_validator(mode="after")
    def _validate_safety_guards(self) -> AppSettings:
        if self.bot_mode == BotMode.LIVE and self.confirm_live_trading != "YES":
            raise ValueError(
                "BOT_MODE=live is blocked unless CONFIRM_LIVE_TRADING=YES is explicitly set"
            )
        if self.bot_mode == BotMode.PAPER and self.kiwoom_exchange != ExchangeType.KRX:
            raise ValueError("Kiwoom paper trading supports KRX exchange only (NXT unsupported)")
        if self.kiwoom_ws_reconnect_base_seconds > self.kiwoom_ws_reconnect_max_seconds:
            raise ValueError(
                "KIWOOM_WS_RECONNECT_BASE_SECONDS must be <= KIWOOM_WS_RECONNECT_MAX_SECONDS"
            )
        return self

    @property
    def effective_kiwoom_rest_url(self) -> str:
        if self.kiwoom_rest_base_url.strip():
            return self.kiwoom_rest_base_url.strip().rstrip("/")
        if self.bot_mode == BotMode.LIVE:
            return DEFAULT_LIVE_REST_URL
        return DEFAULT_MOCK_REST_URL

    @property
    def effective_kiwoom_ws_url(self) -> str:
        if self.kiwoom_ws_url.strip():
            return self.kiwoom_ws_url.strip()
        if self.bot_mode == BotMode.LIVE:
            return DEFAULT_LIVE_WS_URL
        return DEFAULT_MOCK_WS_URL

    @property
    def has_dedicated_data_credentials(self) -> bool:
        return bool(
            self.kiwoom_data_app_key.get_secret_value().strip()
            and self.kiwoom_data_app_secret.get_secret_value().strip()
        )

    def effective_market_data_source(
        self,
        strategy: StrategyConfig | None = None,
    ) -> MarketDataSource:
        """Resolve effective market data source (`KIWOOM_DATA_ENV` overrides `strategy.kiwoom`)."""
        if self.kiwoom_data_env == "real":
            return MarketDataSource.REAL_READONLY
        if self.kiwoom_data_env == "paper":
            return MarketDataSource.PAPER
        if strategy is not None:
            return strategy.kiwoom.market_data_source
        return MarketDataSource.PAPER

    def resolve_data_credentials(
        self,
        data_source: MarketDataSource,
    ) -> tuple[str, str]:
        """Resolve (app_key, app_secret) for the market-data client with single-key paper fallback."""
        data_key = self.kiwoom_data_app_key.get_secret_value().strip()
        data_secret = self.kiwoom_data_app_secret.get_secret_value().strip()
        if data_key and data_secret:
            return data_key, data_secret

        primary_key = self.kiwoom_app_key.get_secret_value().strip()
        primary_secret = self.kiwoom_app_secret.get_secret_value().strip()
        if data_source == MarketDataSource.REAL_READONLY and self.bot_mode != BotMode.LIVE:
            raise ValueError(
                "KIWOOM_DATA_APP_KEY and KIWOOM_DATA_APP_SECRET are required when "
                "market_data_source=real_readonly in non-live mode"
            )
        return primary_key, primary_secret

    def resolve_data_urls(
        self,
        data_source: MarketDataSource,
    ) -> tuple[str, str]:
        """Resolve (rest_base_url, ws_url) for the market-data client."""
        if data_source == MarketDataSource.REAL_READONLY:
            return DEFAULT_LIVE_REST_URL, DEFAULT_LIVE_WS_URL
        return self.effective_kiwoom_rest_url, self.effective_kiwoom_ws_url

    @property
    def effective_openai_base_url(self) -> str:
        if self.ollama_base_url.strip():
            return self.ollama_base_url.strip().rstrip("/")
        return self.openai_base_url.strip().rstrip("/")

    def validate_runtime_credentials(
        self,
        *,
        strategy: StrategyConfig | None = None,
    ) -> None:
        """Verify required secrets exist before starting live/paper external connections."""
        if self.bot_mode in (BotMode.PAPER, BotMode.LIVE):
            data_source = self.effective_market_data_source(strategy)
            backend = (
                strategy.execution.backend
                if strategy is not None
                else ExecutionBackend.KIWOOM_PAPER
            )
            needs_trade_creds = self.bot_mode == BotMode.LIVE or backend != ExecutionBackend.VIRTUAL
            if needs_trade_creds:
                if not self.kiwoom_app_key.get_secret_value().strip():
                    raise ValueError("KIWOOM_APP_KEY is required for paper/live mode")
                if not self.kiwoom_app_secret.get_secret_value().strip():
                    raise ValueError("KIWOOM_APP_SECRET is required for paper/live mode")

            data_key, data_secret = self.resolve_data_credentials(data_source)
            if not data_key:
                raise ValueError("KIWOOM_DATA_APP_KEY (or KIWOOM_APP_KEY) is required for market data")
            if not data_secret:
                raise ValueError(
                    "KIWOOM_DATA_APP_SECRET (or KIWOOM_APP_SECRET) is required for market data"
                )

        if (
            self.llm_provider == LLMProviderType.GEMINI
            and not self.gemini_api_key.get_secret_value().strip()
        ):
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")


def load_strategy_config(path: Path | str) -> StrategyConfig:
    """Load and validate StrategyConfig from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Strategy config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fp:
        raw = yaml.safe_load(fp) or {}
    return StrategyConfig.model_validate(raw)
