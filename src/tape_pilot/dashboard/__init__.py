"""Real-time monitoring web dashboard (FastAPI + Vanilla HTML/CSS/JS + SSE)."""

from tape_pilot.dashboard.app import DashboardControls, create_dashboard_app
from tape_pilot.dashboard.state import DashboardStateStore

__all__ = [
    "DashboardControls",
    "DashboardStateStore",
    "create_dashboard_app",
]
