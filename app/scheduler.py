"""Always-on agent scheduler.

Runs the detection engine + fraud agent loop on a fixed interval in a background
asyncio task, so the agents are continuously active instead of firing only on a
manual button. No extra dependency — uses asyncio + a worker thread (the DB work
is synchronous SQLAlchemy, so it runs via asyncio.to_thread to avoid blocking the
event loop).

Runtime state is exposed through STATUS so the admin panel can show live agent
activity (last run, cycles, cases opened).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from app.config import settings
from app.database import SessionLocal
from app import bridge
from app.agents import orchestrator
from app.detection import engine

STATUS: dict = {
    "enabled": False,
    "running": False,
    "interval_seconds": settings.agent_loop_interval_seconds,
    "cycles": 0,
    "last_run_at": None,
    "last_detection": None,
    "last_bridge": None,
    "last_loop": None,
    "last_agents": None,
    "total_cases_opened": 0,
    "last_error": None,
}


def run_cycle() -> dict:
    """One synchronous detection + agent-review pass."""
    db = SessionLocal()
    try:
        STATUS["running"] = True
        detection = engine.run_all(db)
        bridge_result = bridge.sync_buyer_signals(db)   # pull buyer fraud signals
        loop = orchestrator.run_cycle(db)               # detection + novelty + drafting
        STATUS["cycles"] += 1
        STATUS["last_run_at"] = datetime.now(timezone.utc).isoformat()
        STATUS["last_detection"] = detection
        STATUS["last_bridge"] = bridge_result
        STATUS["last_loop"] = loop
        STATUS["last_agents"] = {
            "detection": loop.get("detection"),
            "novelty": loop.get("novelty"),
            "drafting": loop.get("drafting"),
        }
        STATUS["total_cases_opened"] += loop.get("cases_created", 0)
        STATUS["last_error"] = None
        return {"detection": detection, "bridge": bridge_result, "loop": loop}
    except Exception as e:  # never let one bad cycle kill the scheduler
        STATUS["last_error"] = str(e)
        raise
    finally:
        STATUS["running"] = False
        db.close()


async def _runner():
    # One immediate pass on boot, then every interval.
    while True:
        try:
            await asyncio.to_thread(run_cycle)
        except Exception:
            pass  # error already recorded in STATUS
        await asyncio.sleep(settings.agent_loop_interval_seconds)


def start(app) -> None:
    """Kick off the background loop if enabled in config."""
    if not settings.agent_loop_enabled:
        STATUS["enabled"] = False
        return
    STATUS["enabled"] = True
    STATUS["interval_seconds"] = settings.agent_loop_interval_seconds
    app.state._agent_task = asyncio.create_task(_runner())


def stop(app) -> None:
    task = getattr(app.state, "_agent_task", None)
    if task:
        task.cancel()
