"""FastAPI real-time monitoring dashboard (SSE `/api/stream`, 3-tab APIs, and manual controls)."""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tape_pilot.dashboard.analytics import query_analytics, query_position_timeline
from tape_pilot.dashboard.optimizer_runner import OptimizerJobManager
from tape_pilot.dashboard.reports import list_eod_reports, load_eod_report, validate_report_id
from tape_pilot.dashboard.state import DashboardStateStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


class PauseBuysRequest(BaseModel):
    """Optional explicit boolean for pause/resume new entries."""

    paused: bool | None = None


class OptimizerRunRequest(BaseModel):
    """Request payload for triggering an asynchronous EOD optimizer job."""

    dry_run: bool = True
    provider: Literal["gemini", "mock"] = "gemini"
    max_files: int = Field(default=0, ge=0, le=100)
    lookback_days: int | None = Field(default=None, ge=1, le=365)


@dataclass(slots=True)
class DashboardControls:
    """Async control callbacks wired from TradingOrchestrator into the FastAPI dashboard."""

    toggle_pause_buys: Callable[[bool | None], Awaitable[bool]]
    panic_close_all: Callable[[], Awaitable[dict[str, Any]]]
    export_daily_csv: Callable[[], Awaitable[dict[str, Any]]]


def _format_sse_event(event_name: str, payload: dict[str, Any]) -> str:
    data_str = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_name}\ndata: {data_str}\n\n"


def _verify_basic_auth(auth_header: str | None, expected_user: str, expected_pass: str) -> bool:
    if not auth_header or not auth_header.startswith("Basic "):
        return False
    encoded = auth_header[6:].strip()
    if not encoded:
        return False
    try:
        decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    if ":" not in decoded:
        return False
    username, password = decoded.split(":", 1)
    user_ok = secrets.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8"))
    pass_ok = secrets.compare_digest(password.encode("utf-8"), expected_pass.encode("utf-8"))
    return user_ok and pass_ok


def create_dashboard_app(
    state_store: DashboardStateStore,
    controls: DashboardControls | None = None,
    *,
    stream_interval_seconds: float = 0.75,
    db_path: Path | str | None = None,
    report_dir: Path | str = Path("data/reports"),
    optimizer_manager: OptimizerJobManager | None = None,
    basic_auth_username: str = "",
    basic_auth_password: str = "",
) -> FastAPI:
    """Build the lightweight FastAPI app serving Vanilla HTML/CSS/JS, SSE, EOD reports, analytics, and controls."""
    app = FastAPI(
        title="tape-pilot Real-Time Dashboard",
        version="0.2.0",
        docs_url=None,
        redoc_url=None,
    )
    resolved_db_path = Path(db_path) if db_path is not None else None
    resolved_report_dir = Path(report_dir)
    job_manager = optimizer_manager or OptimizerJobManager(
        db_path=resolved_db_path,
        report_dir=resolved_report_dir,
    )
    auth_user = basic_auth_username.strip()
    auth_pass = basic_auth_password.strip()
    basic_auth_enabled = bool(auth_user and auth_pass)

    app.state.state_store = state_store
    app.state.controls = controls
    app.state.db_path = resolved_db_path
    app.state.report_dir = resolved_report_dir
    app.state.optimizer_manager = job_manager
    app.state.basic_auth_enabled = basic_auth_enabled

    if basic_auth_enabled:

        @app.middleware("http")
        async def _basic_auth_middleware(
            request: Request,
            call_next: Callable[[Request], Awaitable[Response]],
        ) -> Response:
            if not _verify_basic_auth(request.headers.get("Authorization"), auth_user, auth_pass):
                return Response(
                    status_code=401,
                    content="Unauthorized",
                    headers={"WWW-Authenticate": 'Basic realm="tape-pilot"'},
                )
            return await call_next(request)

    if STATIC_DIR.exists():

        class _NoCacheStaticFiles(StaticFiles):
            async def get_response(self, path: str, scope: Any) -> Response:
                response = await super().get_response(path, scope)
                response.headers["Cache-Control"] = "no-cache"
                return response

        app.mount("/static", _NoCacheStaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        snap = state_store.get_state()
        return {
            "status": "ok",
            "mode": snap["status"]["mode"],
            "ws_connected": snap["status"]["ws_connected"],
            "updated_at": snap["status"]["updated_at"],
        }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return state_store.get_state()

    @app.get("/api/stream")
    async def stream_state(
        max_events: int | None = Query(default=None, ge=1, le=10000),
        interval: float | None = Query(default=None, ge=0.05, le=10.0),
    ) -> StreamingResponse:
        effective_interval = interval if interval is not None else stream_interval_seconds

        async def event_generator() -> AsyncIterator[str]:
            queue = state_store.subscribe()
            sent = 0
            try:
                # Immediately push initial snapshot on connect
                yield _format_sse_event("state", state_store.get_state())
                sent += 1
                if max_events is not None and sent >= max_events:
                    return

                while True:
                    try:
                        payload = await asyncio.wait_for(queue.get(), timeout=effective_interval)
                    except TimeoutError:
                        payload = state_store.get_state()
                    yield _format_sse_event("state", payload)
                    sent += 1
                    if max_events is not None and sent >= max_events:
                        return
            except asyncio.CancelledError:
                return
            finally:
                state_store.unsubscribe(queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Tab 2: EOD AI Reports & Background Optimizer Runner ---

    @app.get("/api/reports")
    async def get_reports() -> dict[str, Any]:
        reports = await asyncio.to_thread(list_eod_reports, resolved_report_dir)
        return {"reports": reports}

    @app.get("/api/reports/{report_id:path}")
    async def get_report_detail(report_id: str) -> dict[str, Any]:
        try:
            validate_report_id(report_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        detail = await asyncio.to_thread(load_eod_report, resolved_report_dir, report_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Report not found: {report_id}")
        return detail

    @app.post("/api/optimizer/run")
    async def run_optimizer(body: OptimizerRunRequest | None = None) -> JSONResponse:
        req = body or OptimizerRunRequest()
        started, status = await job_manager.start(
            dry_run=req.dry_run,
            provider=req.provider,
            max_files=req.max_files,
            lookback_days=req.lookback_days,
        )
        if not started:
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "detail": "EOD optimizer is already running",
                    **status,
                },
            )
        return JSONResponse(
            status_code=202,
            content={
                "ok": True,
                **status,
            },
        )

    @app.get("/api/optimizer/status")
    async def get_optimizer_status() -> dict[str, Any]:
        return job_manager.get_status()

    # --- Tab 3: Trade & Blocked Signal Analytics + Position Timeline ---

    @app.get("/api/analytics")
    async def get_analytics(
        days: int = Query(default=7, ge=0, le=365),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            query_analytics,
            resolved_db_path,
            days=days,
            recent_limit=limit,
        )

    @app.get("/api/positions/{position_id}/timeline")
    async def get_position_timeline(position_id: int) -> dict[str, Any]:
        if position_id <= 0:
            raise HTTPException(status_code=400, detail="Invalid position_id")
        result = await asyncio.to_thread(query_position_timeline, resolved_db_path, position_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Position not found: {position_id}")
        return result

    # --- Manual Controls ---

    @app.post("/api/control/pause-buys")
    async def pause_buys(body: PauseBuysRequest | None = None) -> dict[str, Any]:
        desired = body.paused if body is not None else None
        if controls is not None:
            paused = await controls.toggle_pause_buys(desired)
        else:
            current = bool(state_store.get_state()["status"]["new_buys_paused"])
            paused = (not current) if desired is None else bool(desired)
            state_store.set_new_buys_paused(paused)
        return {
            "ok": True,
            "new_buys_paused": paused,
            "message": "신규 매수가 일시정지되었습니다." if paused else "신규 매수가 재개되었습니다.",
            "timestamp": datetime.now(UTC).isoformat(),
        }

    @app.post("/api/control/panic-close")
    async def panic_close() -> dict[str, Any]:
        if controls is None:
            raise HTTPException(status_code=503, detail="Control callbacks not connected")
        result = await controls.panic_close_all()
        return {
            "ok": True,
            **result,
            "timestamp": datetime.now(UTC).isoformat(),
        }

    @app.post("/api/control/export-csv")
    async def export_csv() -> dict[str, Any]:
        if controls is None:
            raise HTTPException(status_code=503, detail="Control callbacks not connected")
        result = await controls.export_daily_csv()
        return {
            "ok": True,
            **result,
            "timestamp": datetime.now(UTC).isoformat(),
        }

    return app
