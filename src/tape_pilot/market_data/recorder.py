"""JSONL TickRecorder persisting 0B/0D/REGIME/SUPPLY streams with .jsonl.gz compression & retention."""

from __future__ import annotations

import gzip
import json
import logging
import re
import shutil
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TextIO

from tape_pilot.models.market import (
    MarketRegimeSnapshot,
    OrderbookSnapshot,
    ProgramSupplySnapshot,
    TradeTick,
)
from tape_pilot.models.symbol import normalize_symbol

logger = logging.getLogger(__name__)
_KST = timezone(timedelta(hours=9))
_TAPE_DATE_RE = re.compile(r"^tape_(\d{8})(?:_|\.|$)")
_PROTECTED_PREFIXES = ("sample_", "scenario_")
_GZIP_MAGIC = b"\x1f\x8b"


def resolve_jsonl_path(path: Path | str) -> Path:
    """Resolve an existing `.jsonl` or `.jsonl.gz` path (transparently falling back to `.jsonl.gz`)."""
    file_path = Path(path)
    if file_path.exists():
        return file_path
    if file_path.suffix == ".jsonl":
        gz_candidate = Path(f"{file_path}.gz")
        if gz_candidate.exists():
            return gz_candidate
    raise FileNotFoundError(f"Replay file not found: {file_path}")


def is_gzip_file(path: Path) -> bool:
    """Return True if `path` has a `.gz` suffix or starts with the gzip magic bytes."""
    if path.suffix.lower() == ".gz":
        return True
    try:
        with path.open("rb") as raw_fp:
            return raw_fp.read(2) == _GZIP_MAGIC
    except OSError:
        return False


def open_jsonl_text(path: Path | str) -> TextIO:
    """Open either plain `.jsonl` or gzipped `.jsonl.gz` transparently in UTF-8 text mode."""
    resolved = resolve_jsonl_path(path)
    if is_gzip_file(resolved):
        return gzip.open(resolved, "rt", encoding="utf-8")
    return resolved.open("r", encoding="utf-8")


def compress_jsonl_file(path: Path | str, *, remove_source: bool = True) -> Path:
    """Atomically compress a completed `.jsonl` file into `.jsonl.gz` and remove the source."""
    src_path = Path(path)
    if src_path.suffix.lower() == ".gz":
        return src_path
    if not src_path.exists():
        raise FileNotFoundError(f"Cannot compress missing recording file: {src_path}")

    gz_path = Path(f"{src_path}.gz")
    tmp_path = Path(f"{gz_path}.tmp")
    try:
        with src_path.open("rb") as f_in, gzip.open(tmp_path, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out, length=1024 * 64)
        tmp_path.replace(gz_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    if remove_source:
        src_path.unlink(missing_ok=True)
    return gz_path


def cleanup_expired_recordings(
    replay_dir: Path | str,
    *,
    retention_days: int = 30,
    now: datetime | None = None,
    exclude_paths: set[Path] | None = None,
) -> list[Path]:
    """Remove `.jsonl` / `.jsonl.gz` recordings older than `retention_days` (preserving samples)."""
    if retention_days <= 0:
        return []
    base = Path(replay_dir)
    if not base.exists() or not base.is_dir():
        return []

    ref_utc = now or datetime.now(UTC)
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=UTC)
    cutoff_utc = ref_utc - timedelta(days=retention_days)
    cutoff_kst_date = cutoff_utc.astimezone(_KST).date()
    excluded = {p.resolve() for p in (exclude_paths or set())}

    deleted: list[Path] = []
    for candidate in sorted(base.iterdir()):
        if not candidate.is_file():
            continue
        name = candidate.name
        if not (name.endswith(".jsonl") or name.endswith(".jsonl.gz")):
            continue
        if name.startswith(_PROTECTED_PREFIXES):
            continue
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in excluded:
            continue

        expired = False
        try:
            mtime_utc = datetime.fromtimestamp(candidate.stat().st_mtime, tz=UTC)
            if mtime_utc < cutoff_utc:
                expired = True
        except OSError:
            continue

        if not expired:
            match = _TAPE_DATE_RE.match(name)
            if match:
                try:
                    file_date = datetime.strptime(match.group(1), "%Y%m%d").date()
                    if file_date < cutoff_kst_date:
                        expired = True
                except ValueError:
                    pass

        if expired:
            try:
                candidate.unlink()
                deleted.append(candidate)
            except OSError:
                logger.warning("Failed to delete expired recording: %s", candidate)

    if deleted:
        logger.info(
            "Cleaned up %d expired replay recordings (> %d days) in %s",
            len(deleted),
            retention_days,
            base,
        )
    return deleted


class TickRecorder:
    """Records 0B/0D/REGIME/SUPPLY streams to JSONL with automatic `.jsonl.gz` compression & retention."""

    def __init__(
        self,
        output_path: Path | str | None = None,
        *,
        replay_dir: Path | str = Path("data/replays"),
        flush_every: int = 1,
        compress_on_close: bool = True,
        retention_days: int | None = 30,
        now: datetime | None = None,
    ) -> None:
        init_ts = now or datetime.now(UTC)
        if init_ts.tzinfo is None:
            init_ts = init_ts.replace(tzinfo=UTC)

        self._explicit_output_path = output_path is not None
        if output_path is not None:
            self._path = Path(output_path)
            self._replay_dir = self._path.parent
            self._current_kst_date: date | None = None
        else:
            self._replay_dir = Path(replay_dir)
            kst_now = init_ts.astimezone(_KST)
            ts_slug = kst_now.strftime("%Y%m%d_%H%M%S")
            self._path = self._replay_dir / f"tape_{ts_slug}.jsonl"
            self._current_kst_date = kst_now.date()

        self._flush_every = max(1, flush_every)
        self._compress_on_close = compress_on_close
        self._retention_days = retention_days
        self._fp: TextIO | None = None
        self._count = 0
        self._last_compressed_path: Path | None = None
        self._final_path: Path = self._path

    @property
    def output_path(self) -> Path:
        return self._path

    @property
    def final_path(self) -> Path:
        """Return `.jsonl.gz` path after compression, or active `.jsonl` path while open/uncompressed."""
        return self._final_path

    @property
    def last_compressed_path(self) -> Path | None:
        return self._last_compressed_path

    @property
    def recorded_count(self) -> int:
        return self._count

    @property
    def compress_on_close(self) -> bool:
        return self._compress_on_close

    @property
    def retention_days(self) -> int | None:
        return self._retention_days

    def _ensure_open(self) -> TextIO:
        if self._fp is None or self._fp.closed:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self._path.open("a", encoding="utf-8")
            self._final_path = self._path
        return self._fp

    def _maybe_rollover_for_timestamp(self, ts: datetime) -> None:
        if self._explicit_output_path:
            return
        ref = ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)
        kst_day = ref.astimezone(_KST).date()
        if self._current_kst_date is None:
            self._current_kst_date = kst_day
            return
        if kst_day > self._current_kst_date:
            self.rollover(now=ref)

    def maybe_rollover(self, now: datetime | None = None) -> Path | None:
        """Roll over and compress the previous day's recording if the KST calendar date advanced."""
        if self._explicit_output_path or self._current_kst_date is None:
            return None
        ref = now or datetime.now(UTC)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=UTC)
        if ref.astimezone(_KST).date() > self._current_kst_date:
            return self.rollover(now=ref)
        return None

    def rollover(self, *, now: datetime | None = None) -> Path | None:
        """Finalize & compress the current `.jsonl` file, enforce retention, and rotate to a new file."""
        ref = now or datetime.now(UTC)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=UTC)

        finished_path = self._finalize_current_file(now=ref)
        kst_now = ref.astimezone(_KST)
        ts_slug = kst_now.strftime("%Y%m%d_%H%M%S")
        next_path = self._replay_dir / f"tape_{ts_slug}.jsonl"
        if next_path == self._path:
            next_path = self._replay_dir / f"tape_{ts_slug}_rot.jsonl"
        self._path = next_path
        self._final_path = next_path
        self._current_kst_date = kst_now.date()
        self._explicit_output_path = False
        return finished_path

    def _finalize_current_file(self, *, now: datetime | None = None) -> Path | None:
        if self._fp is not None and not self._fp.closed:
            self._fp.flush()
            self._fp.close()
            self._fp = None

        finished: Path | None = None
        if self._path.exists():
            if self._compress_on_close and self._path.suffix.lower() != ".gz":
                gz_path = compress_jsonl_file(self._path, remove_source=True)
                self._last_compressed_path = gz_path
                self._final_path = gz_path
                finished = gz_path
                logger.info("Compressed replay recording -> %s", gz_path)
            else:
                self._final_path = self._path
                finished = self._path

        if self._retention_days is not None and self._retention_days > 0:
            cleanup_expired_recordings(
                self._replay_dir,
                retention_days=self._retention_days,
                now=now,
                exclude_paths={finished} if finished is not None else None,
            )

        return finished

    def _write_record(self, record: dict[str, Any], *, record_ts: datetime | None = None) -> None:
        if record_ts is not None:
            self._maybe_rollover_for_timestamp(record_ts)
        fp = self._ensure_open()
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._count += 1
        if self._count % self._flush_every == 0:
            fp.flush()

    async def record_raw_frame(
        self,
        tr_type: str,
        item: str,
        values: dict[str, Any],
        *,
        timestamp: datetime | None = None,
    ) -> None:
        """Async hook compatible with KiwoomWSClient.on_raw_market_frame()."""
        ts = timestamp or datetime.now(UTC)
        record = {
            "ts": ts.isoformat(),
            "type": tr_type,
            "item": normalize_symbol(item),
            "values": values,
        }
        self._write_record(record, record_ts=ts)

    def record_trade(self, tick: TradeTick) -> None:
        """Record a normalized TradeTick in JSONL format."""
        self._write_record(
            {
                "ts": tick.timestamp.isoformat(),
                "type": "0B",
                "item": tick.symbol,
                "normalized": tick.model_dump(mode="json"),
            },
            record_ts=tick.timestamp,
        )

    def record_orderbook(self, orderbook: OrderbookSnapshot) -> None:
        """Record a normalized OrderbookSnapshot in JSONL format."""
        self._write_record(
            {
                "ts": orderbook.timestamp.isoformat(),
                "type": "0D",
                "item": orderbook.symbol,
                "normalized": orderbook.model_dump(mode="json"),
            },
            record_ts=orderbook.timestamp,
        )

    def record_regime(self, snapshot: MarketRegimeSnapshot) -> None:
        """Record a MarketRegimeSnapshot in JSONL format for exact offline replay."""
        ts = snapshot.updated_at or datetime.now(UTC)
        self._write_record(
            {
                "ts": ts.isoformat(),
                "type": "REGIME",
                "item": snapshot.source,
                "normalized": snapshot.model_dump(mode="json"),
            },
            record_ts=ts,
        )

    def record_supply(self, snapshot: ProgramSupplySnapshot) -> None:
        """Record a per-symbol ProgramSupplySnapshot in JSONL format for exact offline replay."""
        ts = snapshot.updated_at or datetime.now(UTC)
        self._write_record(
            {
                "ts": ts.isoformat(),
                "type": "SUPPLY",
                "item": normalize_symbol(snapshot.symbol),
                "normalized": snapshot.model_dump(mode="json"),
            },
            record_ts=ts,
        )

    def close(self, *, now: datetime | None = None) -> Path | None:
        """Flush, close, compress to `.jsonl.gz` (when enabled), and enforce retention policy."""
        return self._finalize_current_file(now=now)

    def __enter__(self) -> TickRecorder:
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
