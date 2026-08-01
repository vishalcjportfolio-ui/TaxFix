"""Orchestrates every check, writes Alert rows, and updates taxpayer risk.

Run after seeding or when new filings arrive. In production a Celery beat job
triggers this nightly.
"""
from __future__ import annotations

import json
from collections import defaultdict

from sqlalchemy.orm import Session

from app import models
from app.detection import checks, circular_trading

PRIORITY_WEIGHT = {"critical": 1.0, "medium": 0.75, "pattern": 0.85}

# Alerts ingested from outside the check suite (e.g. buyer-side fraud signals)
# must survive the engine's "disappeared finding" cleanup.
EXTERNAL_CHECK_CODES = {"buyer_reported_fake"}

# Learned-layer findings (classifier + anomaly). Fused after the rules so the
# deterministic pass is never blocked by a model error or a missing model.
ML_CHECK_CODES = {"ml_pattern", "ml_anomaly"}


def run_all(db: Session) -> dict:
    """Idempotent detection pass — safe to run continuously.

    Alerts are *upserted* by a natural key (check_code, taxpayer_id, title) so
    their ids and human-set status (investigating/resolved) survive re-runs, and
    the agent loop never opens duplicate cases. Findings that disappear are
    cleared only if no Investigation is attached.
    """
    ctx = checks.Ctx.load(db)
    for t in ctx.taxpayers.values():
        t.risk_score = 0.0
        t.is_flagged = False

    # Index existing alerts by natural key to preserve ids/status across runs.
    existing: dict[tuple, models.Alert] = {}
    for a in db.query(models.Alert).all():
        existing[(a.check_code, a.taxpayer_id, a.title)] = a

    risk: dict[int, float] = defaultdict(float)
    by_priority = {"critical": 0, "medium": 0, "pattern": 0}
    by_code: dict[str, int] = defaultdict(int)
    seen: set[tuple] = set()

    def emit(f: dict):
        key = (f["check_code"], f.get("taxpayer_id"), f["title"])
        seen.add(key)
        a = existing.get(key)
        if a is None:
            a = models.Alert(
                check_code=f["check_code"], taxpayer_id=f.get("taxpayer_id"),
                title=f["title"], status="open",
            )
            db.add(a)
            existing[key] = a
        # Refresh the mutable facts; preserve id + status (human workflow).
        a.priority = f["priority"]
        a.alert_type = f["alert_type"]
        a.severity = f["severity"]
        a.description = f["description"]
        a.score = f["score"]
        a.amount_at_risk = f.get("amount_at_risk", 0.0)
        a.details = json.dumps(f.get("details", {}))

        by_priority[f["priority"]] += 1
        by_code[f["check_code"]] += 1
        tid = f.get("taxpayer_id")
        if tid is not None:
            weighted = f["score"] * PRIORITY_WEIGHT[f["priority"]]
            risk[tid] = max(risk[tid], weighted)

    # 1-10, 12 : rule / reconciliation / pattern checks
    for check in checks.ALL_CHECKS:
        for f in check(ctx):
            emit(f)

    # 11 : circular trading (graph based)
    for ring in circular_trading.detect(ctx.invoices):
        members = ring["members"]
        gstins = [ctx.gstin.get(m, str(m)) for m in members]
        emit({
            "check_code": "circular_trading",
            "priority": "pattern",
            "alert_type": "Circular Trading",
            "severity": "high" if ring["score"] >= 60 else "medium",
            "title": f"Suspected trading ring ({ring['length']} entities, ₹{ring['total_value']:,.0f})",
            "description": (
                f"Circular invoice flow of ₹{ring['total_value']:,.0f} across "
                f"{ring['length']} GSTINs; balance ratio {ring['balance_ratio']}."
            ),
            "taxpayer_id": None,
            "score": ring["score"],
            "amount_at_risk": ring["total_value"],
            "details": {"members": gstins, "length": ring["length"],
                        "total_value": ring["total_value"], "balance_ratio": ring["balance_ratio"]},
        })
        for m in members:
            risk[m] = max(risk[m], ring["score"] * PRIORITY_WEIGHT["pattern"])

    # ML layer (classifier + anomaly). Optional: no model on disk -> no findings.
    # Never let a model error break the deterministic pass.
    try:
        from app.detection import ml_layer
        for f in ml_layer.run_ml(db):
            emit(f)
    except Exception:  # pragma: no cover - defensive
        pass

    # Clear findings that no longer fire — but keep any alert that has a case,
    # so investigation links never dangle.
    inv_alert_ids = {i.alert_id for i in db.query(models.Investigation).all()}
    for key, a in list(existing.items()):
        if (
            key not in seen
            and a.id is not None
            and a.id not in inv_alert_ids
            and a.check_code not in EXTERNAL_CHECK_CODES
        ):
            db.delete(a)

    # Persist risk scores
    for tid, score in risk.items():
        t = ctx.taxpayers.get(tid)
        if t:
            t.risk_score = round(min(score, 100.0), 1)
            t.is_flagged = t.risk_score >= 60

    db.commit()
    total = sum(by_priority.values())
    return {"alerts_created": total, "by_priority": dict(by_priority), "by_check": dict(by_code)}
