"""Agent runtime — the three enforcement agents + ML layer controls.

  GET  /api/agents          -> the 3 agents, their roles, and last-run results
  GET  /api/agents/status   -> scheduler state (enabled, last run, cycles, cases)
  POST /api/agents/run-now  -> run one full cycle (detect + novelty + draft)
  POST /api/agents/{key}/run-now -> run just one agent
  GET  /api/agents/notices  -> notices drafted by the drafting agent
  GET  /api/agents/patterns -> the scam-pattern library + what the model knows
  GET  /api/agents/ml       -> ML layer state (enabled? trained? feedback pending?)
  POST /api/agents/retrain  -> fold human feedback into the models and persist
"""
import asyncio
import json
from collections import Counter

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app import scheduler, models
from app.agents import orchestrator, registry
from app.config import settings
from app.database import get_db
from app.detection import feedback, model_store, pattern_registry, recovery

router = APIRouter(prefix="/api/agents", tags=["agents"])


@router.get("")
def list_agents():
    """The three agents, their roles, and each one's last-run summary."""
    last = (scheduler.STATUS.get("last_agents") or {})
    return {
        "agents": [
            {**a, "last_run": last.get(a["key"])} for a in registry.AGENTS
        ],
        "scheduler_enabled": scheduler.STATUS.get("enabled"),
        "ml_layer_enabled": settings.ml_layer_enabled,
    }


@router.get("/status")
def agent_status():
    return scheduler.STATUS


@router.post("/run-now")
async def run_now():
    """Run one full cycle on demand (in addition to the automatic schedule)."""
    result = await asyncio.to_thread(scheduler.run_cycle)
    return {"ran": True, **result}


@router.post("/{key}/run-now")
async def run_one_agent(key: str, db: Session = Depends(get_db)):
    """Run a single agent (detection / novelty / drafting) on demand."""
    if key not in registry.BY_KEY:
        raise HTTPException(404, f"Unknown agent {key!r}")
    result = await asyncio.to_thread(orchestrator.run_one, db, key)
    return {"ran": True, **result}


def _alert_typology(alert: models.Alert) -> str | None:
    if not alert or not alert.details:
        return None
    try:
        d = json.loads(alert.details)
    except json.JSONDecodeError:
        return None
    return d.get("typology") or d.get("typology_hint")


@router.get("/{key}/findings")
def agent_findings(key: str, limit: int = 60, db: Session = Depends(get_db)):
    """What this agent has surfaced: the cases/patterns it produced (radar blips).

    detection -> cases from rule + classifier alerts; novelty -> cases from
    anomaly alerts; drafting -> notices it drafted.
    """
    if key not in registry.BY_KEY:
        raise HTTPException(404, f"Unknown agent {key!r}")

    tps = {t.id: t for t in db.query(models.Taxpayer).all()}
    alerts = {a.id: a for a in db.query(models.Alert).all()}
    findings: list[dict] = []

    if key == "drafting":
        notices = (db.query(models.Notice)
                   .order_by(models.Notice.created_at.desc()).limit(limit).all())
        for n in notices:
            c = db.get(models.Investigation, n.investigation_id)
            tp = tps.get(c.taxpayer_id) if c else None
            findings.append({
                "investigation_id": n.investigation_id,
                "case_number": c.case_number if c else None,
                "title": f"{n.notice_type} — {n.legal_provision}",
                "gstin": tp.gstin if tp else None,
                "legal_name": tp.legal_name if tp else None,
                "score": c.score if c else 0,
                "amount_at_risk": c.amount_at_risk if c else 0,
                "status": n.status,
                "created_at": n.created_at,
                "pattern": {"key": n.notice_type, "name": n.notice_type,
                            "family": "notice", "legal_basis": n.legal_provision,
                            "description": ""},
                "source_layer": "drafting",
                "link": f"/cases/{n.investigation_id}",
            })
        pattern_counts = Counter(f["pattern"]["key"] for f in findings)

    elif key == "complaints":
        _sev = {"high": 85.0, "medium": 60.0, "low": 35.0}
        comps = (db.query(models.Complaint)
                 .order_by(models.Complaint.created_at.desc()).limit(limit).all())
        for cp in comps:
            cat = cp.category or "other"
            findings.append({
                "investigation_id": None,
                "complaint_id": cp.id,
                "case_number": f"C-{cp.id}",
                "title": cp.subject or "(no subject)",
                "gstin": cp.against_gstin,
                "legal_name": None,
                "score": _sev.get(cp.severity, 50.0),
                "amount_at_risk": 0,
                "status": cp.status,
                "created_at": cp.created_at,
                "pattern": {"key": cat, "name": cat.replace("_", " ").title(),
                            "family": "complaint", "legal_basis": "",
                            "description": cp.triage_summary or ""},
                "source_layer": "complaint",
                "link": "/complaints",
            })
        pattern_counts = Counter(f["pattern"]["key"] for f in findings)

    else:
        # detection / novelty own a slice by alert source; investigator sees all.
        cases = (db.query(models.Investigation)
                 .order_by(models.Investigation.created_at.desc()).all())
        for c in cases:
            a = alerts.get(c.alert_id)
            code = a.check_code if a else ""
            if key in ("detection", "novelty") and registry.agent_for_check(code) != key:
                continue
            typ = _alert_typology(a)
            pat = pattern_registry.pattern_for(code, typ)
            tp = tps.get(c.taxpayer_id)
            source_layer = "anomaly" if code == "ml_anomaly" else (
                "classifier" if code == "ml_pattern" else "rule")
            findings.append({
                "investigation_id": c.id,
                "case_number": c.case_number,
                "title": c.title,
                "gstin": tp.gstin if tp else None,
                "legal_name": tp.legal_name if tp else None,
                "score": c.score,
                "amount_at_risk": c.amount_at_risk,
                "status": c.status,
                "created_at": c.created_at,
                "pattern": pat,
                "source_layer": source_layer,
                "link": f"/cases/{c.id}",
            })
            if len(findings) >= limit:
                break
        pattern_counts = Counter(f["pattern"]["key"] for f in findings)

    name_by_key: dict[str, str] = {}
    for f in findings:
        name_by_key.setdefault(f["pattern"]["key"], f["pattern"]["name"])
    patterns = [{"key": k, "name": name_by_key.get(k, k), "count": n}
                for k, n in pattern_counts.most_common()]
    return {
        "agent": registry.BY_KEY[key],
        "count": len(findings),
        "patterns": patterns,
        "findings": findings,
    }


@router.get("/notices")
def list_notices(limit: int = 50, db: Session = Depends(get_db)):
    """Notices the drafting agent has produced, newest first."""
    q = (db.query(models.Notice)
         .order_by(models.Notice.created_at.desc())
         .limit(limit).all())
    return [
        {"id": n.id, "investigation_id": n.investigation_id,
         "notice_type": n.notice_type, "legal_provision": n.legal_provision,
         "status": n.status, "created_at": n.created_at, "body": n.body}
        for n in q
    ]


@router.get("/patterns")
def patterns():
    """The full scam-pattern library, and which patterns the current model knows.

    `learned_now` = classifier typologies the persisted model was actually trained
    on (grows as confirmed novel patterns are folded in via retrain)."""
    bundle = model_store.load()
    trained_classes = set(bundle.meta.get("classes", [])) if bundle else set()
    return {
        "total": len(pattern_registry.PATTERNS),
        "classifier_typologies": pattern_registry.CLASSIFIER_TYPOLOGIES,
        "learned_now": sorted(c for c in trained_classes if c != "legit"),
        "patterns": pattern_registry.as_dicts(),
    }


@router.get("/scoreboard")
def scoreboard(db: Session = Depends(get_db)):
    """Model-vs-reality (feature 4): how detection performs against human verdicts.

    A case an officer resolved/escalated = the flag was RIGHT (confirmed); a case
    closed/dismissed = it was WRONG (rejected). Precision = confirmed / reviewed.
    We break this down by detection layer and by pattern, track it over time, and
    total the rupees actually recovered on confirmed cases.
    """
    _CONFIRMED = {"resolved", "escalated"}
    _REJECTED = {"closed"}
    alerts = {a.id: a for a in db.query(models.Alert).all()}

    def layer_of(code: str) -> str:
        return {"ml_anomaly": "anomaly", "ml_pattern": "classifier"}.get(code, "rule")

    overall = {"reviewed": 0, "confirmed": 0, "rejected": 0, "pending": 0,
               "recovered": 0.0}
    by_layer: dict[str, dict] = {}
    by_pattern: dict[str, dict] = {}
    by_month: dict[str, dict] = {}

    for c in db.query(models.Investigation).all():
        alert = alerts.get(c.alert_id)
        code = alert.check_code if alert else ""
        layer = layer_of(code)
        typ = _alert_typology(alert)
        pat = pattern_registry.pattern_for(code, typ)
        confirmed = c.status in _CONFIRMED
        rejected = c.status in _REJECTED
        if not (confirmed or rejected):
            overall["pending"] += 1
            continue

        rec = recovery.compute(c.amount_at_risk, check_code=code,
                               legal_provision=c.legal_provision,
                               created_at=c.created_at)["recoverable"] if confirmed else 0.0
        overall["reviewed"] += 1
        overall["confirmed"] += int(confirmed)
        overall["rejected"] += int(rejected)
        overall["recovered"] += rec

        for bucket, key, name in (
            (by_layer, layer, layer),
            (by_pattern, pat["key"], pat["name"]),
        ):
            b = bucket.setdefault(key, {"key": key, "name": name, "confirmed": 0,
                                        "rejected": 0, "recovered": 0.0})
            b["confirmed"] += int(confirmed)
            b["rejected"] += int(rejected)
            b["recovered"] += rec

        # Verdict month = when it was resolved/escalated (fallback: created).
        when = c.resolved_at or c.escalated_at or c.updated_at or c.created_at
        month = when.strftime("%Y-%m") if when else "unknown"
        m = by_month.setdefault(month, {"month": month, "confirmed": 0,
                                        "rejected": 0, "recovered": 0.0})
        m["confirmed"] += int(confirmed)
        m["rejected"] += int(rejected)
        m["recovered"] += rec

    def finalize(rows):
        out = []
        for b in rows:
            reviewed = b["confirmed"] + b["rejected"]
            b["reviewed"] = reviewed
            b["precision"] = round(b["confirmed"] / reviewed, 3) if reviewed else None
            b["recovered"] = round(b["recovered"], 2)
            out.append(b)
        return out

    overall["precision"] = (round(overall["confirmed"] / overall["reviewed"], 3)
                            if overall["reviewed"] else None)
    overall["recovered"] = round(overall["recovered"], 2)

    bundle = model_store.load()
    return {
        "overall": overall,
        "by_layer": finalize(list(by_layer.values())),
        "by_pattern": sorted(finalize(list(by_pattern.values())),
                             key=lambda x: x["reviewed"], reverse=True),
        "timeline": sorted(finalize(list(by_month.values())), key=lambda x: x["month"]),
        "model": {
            "trained": bundle is not None,
            "classes": len(bundle.meta.get("classes", [])) if bundle else 0,
            "feedback_pending": feedback.count(),
            "ml_layer_enabled": settings.ml_layer_enabled,
        },
    }


@router.get("/ml")
def ml_status():
    """Is a model trained, and how much unlearned feedback is waiting?"""
    bundle = model_store.load()
    return {
        "enabled": settings.ml_layer_enabled,   # is the layer feeding the live engine?
        "model_trained": bundle is not None,
        "meta": bundle.meta if bundle else None,
        "feedback_pending": feedback.count(),
    }


@router.post("/retrain")
async def retrain():
    """Retrain the classifier + anomaly detector, folding in human feedback.

    This is the active-learning step: confirmed 'suspicious/novel' entities
    become labelled examples the classifier now recognises by name.
    """
    from app.detection import train
    meta = await asyncio.to_thread(train.train_and_persist)
    return {"retrained": True, **meta}
