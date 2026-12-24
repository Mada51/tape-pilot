"""FastAPI real-time monitoring dashboard (SSE `/api/stream` + 3 manual control endpoints)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from tape_pilot.dashboard.state import DashboardStateStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


class PauseBuysRequest(BaseModel):
    """Optional explicit boolean for pause/resume new entries."""

    paused: bool | None = None


@dataclass(slots=True)
class DashboardControls:
    """Async control callbacks wired from TradingOrchestrator into the FastAPI dashboard."""

    toggle_pause_buys: Callable[[bool | None], Awaitable[bool]]
    panic_close_all: Callable[[], Awaitable[dict[str, Any]]]
    export_daily_csv: Callable[[], Awaitable[dict[str, Any]]]


def _format_sse_event(event_name: str, payload: dict[str, Any]) -> str:
    data_str = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_name}\ndata: {data_str}\n\n"


def create_dashboard_app(
    state_store: DashboardStateStore,
    controls: DashboardControls | None = None,
    *,
    stream_interval_seconds: float = 0.75,
) -> FastAPI:
    """Build the lightweight FastAPI app serving Vanilla HTML/CSS/JS, SSE, and control APIs."""
    app = FastAPI(
        title="tape-pilot Real-Time Dashboard",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
    )
    app.state.state_store = state_store
    app.state.controls = controls

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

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
