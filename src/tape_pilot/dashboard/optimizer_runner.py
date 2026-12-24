"""Async background subprocess runner for triggering `scripts/run_eod_optimizer.py` from the web UI."""

from __future__ import annotations

import asyncio
import logging
import re
import sys
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_KST = timezone(timedelta(hours=9))
_REPORT_ID_EXTRACT_RE = re.compile(r"(eod_\d{8}_\d{4}(?:_\d{2})?)\.(?:md|json)")

SubprocessFactory = Callable[..., Awaitable[Any]]


def _default_optimizer_script() -> Path:
    return Path(__file__).resolve().parents[3] / "scripts" / "run_eod_optimizer.py"


class OptimizerJobManager:
    """Manages a single non-overlapping background EOD optimizer subprocess with 200-line log buffer."""

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        strategy_config_path: Path | str = Path("config/strategy.yaml"),
        replay_dir: Path | str = Path("data/replays"),
        report_dir: Path | str = Path("data/reports"),
        script_path: Path | str | None = None,
        max_log_lines: int = 200,
        subprocess_factory: SubprocessFactory | None = None,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else None
        self._strategy_config_path = Path(strategy_config_path)
        self._replay_dir = Path(replay_dir)
        self._report_dir = Path(report_dir)
        self._script_path = Path(script_path) if script_path is not None else _default_optimizer_script()
        self._subprocess_factory: SubprocessFactory = (
            subprocess_factory or asyncio.create_subprocess_exec
        )
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._proc: Any = None
        self._logs: deque[str] = deque(maxlen=max(20, max_log_lines))
        self._status: str = "idle"  # "idle" | "running" | "done" | "error"
        self._started_at: str | None = None
        self._finished_at: str | None = None
        self._exit_code: int | None = None
        self._error_message: str | None = None
        self._params: dict[str, Any] = {}
        self._latest_report_id: str | None = None

    def get_status(self) -> dict[str, Any]:
        return {
            "status": self._status,
            "started_at": self._started_at,
            "started_at_kst": self._to_kst_display(self._started_at),
            "finished_at": self._finished_at,
            "finished_at_kst": self._to_kst_display(self._finished_at),
            "exit_code": self._exit_code,
            "error_message": self._error_message,
            "params": dict(self._params),
            "latest_report_id": self._latest_report_id,
            "logs": list(self._logs),
        }

    @staticmethod
    def _to_kst_display(iso_str: str | None) -> str | None:
        if not iso_str:
            return None
        try:
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.astimezone(_KST).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            return iso_str

    def _build_command(
        self,
        *,
        dry_run: bool,
        provider: str,
        max_files: int,
        lookback_days: int | None,
    ) -> list[str]:
        cmd = [
            sys.executable,
            "-u",
            str(self._script_path),
            "--dry-run" if dry_run else "--create-pr",
            "--provider",
            provider,
            "--strategy-config",
            str(self._strategy_config_path),
            "--replay-dir",
            str(self._replay_dir),
            "--report-dir",
            str(self._report_dir),
            "--max-files",
            str(max(0, int(max_files))),
        ]
        if self._db_path is not None and str(self._db_path) != ":memory:":
            cmd.extend(["--db-path", str(self._db_path)])
        if lookback_days is not None and lookback_days > 0:
            cmd.extend(["--lookback-days", str(int(lookback_days))])
        return cmd

    async def start(
        self,
        *,
        dry_run: bool = True,
        provider: str = "gemini",
        max_files: int = 0,
        lookback_days: int | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Launch optimizer subprocess if idle; returns `(started, status_snapshot)`."""
        async with self._lock:
            if self._status == "running" and self._task is not None and not self._task.done():
                return False, self.get_status()

            self._logs.clear()
            self._status = "running"
            self._started_at = datetime.now(UTC).isoformat()
            self._finished_at = None
            self._exit_code = None
            self._error_message = None
            self._latest_report_id = None
            self._params = {
                "dry_run": bool(dry_run),
                "provider": provider,
                "max_files": max(0, int(max_files)),
                "lookback_days": lookback_days,
            }
            cmd = self._build_command(
                dry_run=dry_run,
                provider=provider,
                max_files=max_files,
                lookback_days=lookback_days,
            )
            self._logs.append(f"[web] Starting EOD optimizer: {' '.join(cmd)}")
            self._task = asyncio.create_task(self._run_subprocess(cmd))
            return True, self.get_status()

    async def _run_subprocess(self, cmd: list[str]) -> None:
        try:
            proc = await self._subprocess_factory(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            self._proc = proc
            stdout = getattr(proc, "stdout", None)
            if stdout is not None:
                while True:
                    raw_line = await stdout.readline()
                    if not raw_line:
                        break
                    line = (
                        raw_line.decode("utf-8", errors="replace")
                        if isinstance(raw_line, (bytes, bytearray))
                        else str(raw_line)
                    ).rstrip("\r\n")
                    self._logs.append(line)
                    m = _REPORT_ID_EXTRACT_RE.search(line)
                    if m:
                        self._latest_report_id = m.group(1)

            rc = await proc.wait()
            self._exit_code = int(rc)
            if self._exit_code == 0:
                self._status = "done"
            else:
                self._status = "error"
                self._error_message = f"Process exited with code {self._exit_code}"
        except asyncio.CancelledError:
            self._status = "error"
            self._error_message = "Job cancelled during shutdown"
            if self._proc is not None and getattr(self._proc, "returncode", None) is None:
                with suppress(Exception):
                    self._proc.terminate()
            raise
        except Exception as exc:
            self._status = "error"
            self._error_message = str(exc)
            self._logs.append(f"[web][ERROR] {exc}")
            logger.exception("Dashboard EOD optimizer subprocess failed")
        finally:
            self._proc = None
            self._finished_at = datetime.now(UTC).isoformat()

    async def shutdown(self) -> None:
        """Terminate any active optimizer subprocess cleanly when the bot exits."""
        if self._proc is not None and getattr(self._proc, "returncode", None) is None:
            with suppress(Exception):
                self._proc.terminate()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._task, timeout=3.0)
        self._task = None
