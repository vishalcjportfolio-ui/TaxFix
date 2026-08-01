"""GST-MCP bridge — exposes the gst-admin-api to the Hermes agent as MCP tools.

Hermes launches this over stdio (see mcp_bridge/README.md for the config.yaml
block). It logs into the admin API with the admin bearer token, then surfaces
the enforcement endpoints as tools so a Hermes skill / cron routine can predict,
detect, investigate, and act on GST fraud without the API details leaking into
the prompt.

Design:
  * Read-only tools (dashboard, list/get) are safe to call freely.
  * Mutating tools (open_investigation, update_alert_status, run_detection) are
    marked in their docstrings; the deterministic engine still owns the numbers —
    the agent only triages and narrates.
  * The token is fetched lazily and refreshed automatically on a 401, so the
    bridge survives an admin-API restart.

Env (passed via the Hermes `mcp_servers.gst.env` block):
  GST_ADMIN_BASE_URL   default http://127.0.0.1:8010
  GST_ADMIN_USERNAME   default admin
  GST_ADMIN_PASSWORD   default admin123
"""
from __future__ import annotations

import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

BASE_URL = os.environ.get("GST_ADMIN_BASE_URL", "http://127.0.0.1:8010").rstrip("/")
USERNAME = os.environ.get("GST_ADMIN_USERNAME", "admin")
PASSWORD = os.environ.get("GST_ADMIN_PASSWORD", "admin123")

mcp = FastMCP("gst-admin")

_token: str | None = None


def _login() -> str:
    global _token
    r = httpx.post(
        f"{BASE_URL}/api/auth/login",
        json={"username": USERNAME, "password": PASSWORD},
        timeout=30.0,
    )
    r.raise_for_status()
    _token = r.json()["token"]
    return _token


def _request(method: str, path: str, **kw) -> Any:
    """Call the admin API with the bearer token, re-logging in once on a 401."""
    global _token
    if _token is None:
        _login()
    url = f"{BASE_URL}{path}"
    headers = {"Authorization": f"Bearer {_token}", **kw.pop("headers", {})}
    r = httpx.request(method, url, headers=headers, timeout=60.0, **kw)
    if r.status_code == 401:
        _login()
        headers["Authorization"] = f"Bearer {_token}"
        r = httpx.request(method, url, headers=headers, timeout=60.0, **kw)
    r.raise_for_status()
    if r.headers.get("content-type", "").startswith("application/json"):
        return r.json()
    return r.text


def _params(**kw) -> dict:
    """Drop None values so optional filters are omitted from the query string."""
    return {k: v for k, v in kw.items() if v is not None}


# ── Monitoring ────────────────────────────────────────────────────────────────
@mcp.tool()
def gst_dashboard() -> dict:
    """Headline compliance stats + top-risk taxpayers. Start here for a monitoring
    sweep — it summarizes total exposure, open alerts, and flagged entities."""
    return _request("GET", "/api/dashboard")


@mcp.tool()
def run_detection_cycle() -> dict:
    """MUTATING. Run one full detection + fraud-review cycle now (the 12 checks +
    circular-trading graph, then the agent loop). Returns counts of alerts and
    cases opened. Use for an on-demand nightly monitoring pass."""
    return _request("POST", "/api/agents/run-now")


# ── Detect / Predict ──────────────────────────────────────────────────────────
@mcp.tool()
def list_alerts(
    priority: str | None = None,
    check_code: str | None = None,
    status: str | None = None,
) -> list[dict]:
    """Ranked fraud/compliance alerts (critical first). Filters:
    priority = critical | pattern | medium; status = open | investigating |
    resolved | dismissed; check_code e.g. itc_overclaim, circular_trading,
    rule_37_180day, blocked_itc_17_5, supplier_cancelled."""
    return _request("GET", "/api/alerts", params=_params(
        priority=priority, check_code=check_code, status=status))


@mcp.tool()
def get_alert(alert_id: int) -> dict:
    """Full case for one alert: the alert, its evidence `details` (invoice-level
    breakout), the taxpayer profile, sales/purchase totals, and the entity's
    other alerts. This is the evidence bundle to reason over before investigating."""
    return _request("GET", f"/api/alerts/{alert_id}")


@mcp.tool()
def list_taxpayers(flagged_only: bool | None = None, q: str | None = None) -> list[dict]:
    """Taxpayer registry with risk scores. flagged_only=true for high-risk only;
    q filters by GSTIN / legal name."""
    return _request("GET", "/api/taxpayers", params=_params(
        flagged_only=flagged_only, q=q))


# ── Investigate / Prevent (act) ───────────────────────────────────────────────
@mcp.tool()
def list_investigations(status: str | None = None, priority: str | None = None) -> list[dict]:
    """Open investigation cases. status = investigating | resolved | escalated |
    closed; priority = critical | high | medium | low."""
    return _request("GET", "/api/investigations", params=_params(
        status=status, priority=priority))


@mcp.tool()
def open_investigation(alert_id: int) -> dict:
    """MUTATING (idempotent). Open an investigation case for one alert — compiles
    findings, a recommended action, and the governing GST provision. Re-running
    for the same alert returns the existing case, never a duplicate."""
    return _request("POST", f"/api/investigations/from-alert/{alert_id}")


@mcp.tool()
def update_alert_status(alert_id: int, status: str) -> dict:
    """MUTATING. Set an alert's workflow status: investigating | dismissed |
    resolved. Use to triage after review (e.g. dismiss a false positive)."""
    return _request("PATCH", f"/api/alerts/{alert_id}", json={"status": status})


if __name__ == "__main__":
    mcp.run()
