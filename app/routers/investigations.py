"""Investigations — the agent-review loop over high-risk alerts.

  POST /api/investigations/run                -> agents scan open high-risk alerts,
                                                 open a case for each (idempotent)
  POST /api/investigations/from-alert/{id}    -> open a case for one alert
  GET  /api/investigations                     -> list cases (filter status/priority)
  GET  /api/investigations/{id}                -> one case
  PATCH /api/investigations/{id}               -> officer edits / sign-off
"""
import json
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app import agent, audit, models, schemas
from app.auth import get_current_user
from app.database import get_db
from app.detection import recovery
from app.detection.engine import ML_CHECK_CODES

router = APIRouter(prefix="/api/investigations", tags=["investigations"])

_CASE_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# Case status -> whether the officer confirmed the flag as real fraud.
_CONFIRM = {"resolved", "escalated"}
_REJECT = {"closed"}


def _capture_feedback(db: Session, case: models.Investigation, new_status: str) -> None:
    """Turn a human verdict on an ML-sourced case into a labelled training example.

    Confirmed -> the flagged pattern's typology (or 'confirmed_novel' when the
    anomaly layer had no typology to offer). Rejected -> 'legit'. The next
    retrain folds it in, so a first-seen 'suspicious/novel' entity becomes a
    typology the classifier can name.
    """
    if new_status not in (_CONFIRM | _REJECT) or not case.alert_id:
        return
    alert = db.get(models.Alert, case.alert_id)
    if not alert or alert.check_code not in ML_CHECK_CODES:
        return
    tp = db.get(models.Taxpayer, alert.taxpayer_id) if alert.taxpayer_id else None
    if not tp:
        return

    from app.detection import feedback
    from app.detection.features import entity_features

    feats = entity_features(db)
    if tp.gstin not in feats.index:
        return
    try:
        details = json.loads(alert.details or "{}")
    except json.JSONDecodeError:
        details = {}

    confirmed = new_status in _CONFIRM
    hint = details.get("typology") or details.get("typology_hint")
    if confirmed:
        label = hint if hint and hint != "legit" else "confirmed_novel"
    else:
        label = "legit"

    feedback.record(
        tp.gstin, feats.loc[tp.gstin].to_dict(), label,
        source_layer=details.get("source_layer", "ml"), case_id=case.id,
    )


@router.post("/run", response_model=schemas.LoopResult)
def run_loop(limit: int | None = None, db: Session = Depends(get_db)):
    """Run the fraud agent over all open high-risk alerts."""
    return agent.run_fraud_loop(db, limit=limit)


@router.post("/from-alert/{alert_id}", response_model=schemas.InvestigationOut)
def investigate_alert(alert_id: int, db: Session = Depends(get_db)):
    a = db.get(models.Alert, alert_id)
    if not a:
        raise HTTPException(404, "Alert not found")
    inv = agent.analyze_alert(db, a)
    return schemas.InvestigationOut.model_validate(inv)


@router.get("", response_model=list[schemas.InvestigationOut])
def list_investigations(
    status: str | None = None,
    priority: str | None = None,
    db: Session = Depends(get_db),
):
    q = db.query(models.Investigation)
    if status:
        q = q.filter(models.Investigation.status == status)
    if priority:
        q = q.filter(models.Investigation.priority == priority)
    cases = q.all()
    cases.sort(key=lambda c: (_CASE_RANK.get(c.priority, 9), -(c.score or 0)))
    return [schemas.InvestigationOut.model_validate(c) for c in cases]


@router.get("/worklist")
def worklist(status: str | None = None, limit: int = 100, db: Session = Depends(get_db)):
    """Recovery-value worklist (feature 1) — actionable cases ranked by the
    rupees actually recoverable (tax + §50 interest + §74/§73 penalty), not by
    detection confidence. This is the officer's ₹-weighted queue."""
    statuses = ({status} if status else {"investigating", "escalated"})
    cases = (db.query(models.Investigation)
             .filter(models.Investigation.status.in_(statuses)).all())
    tps = {t.id: t for t in db.query(models.Taxpayer).all()}
    alerts = {a.id: a for a in db.query(models.Alert).all()}

    rows = []
    for c in cases:
        alert = alerts.get(c.alert_id)
        code = alert.check_code if alert else None
        rec = recovery.compute(c.amount_at_risk, check_code=code,
                               legal_provision=c.legal_provision, created_at=c.created_at)
        tp = tps.get(c.taxpayer_id)
        rows.append({
            "case_id": c.id,
            "case_number": c.case_number,
            "title": c.title,
            "status": c.status,
            "priority": c.priority,
            "severity": c.severity,
            "alert_type": c.alert_type,
            "score": c.score,
            "gstin": tp.gstin if tp else None,
            "legal_name": tp.legal_name if tp else None,
            "state": tp.state if tp else None,
            "amount_at_risk": c.amount_at_risk,
            "legal_provision": c.legal_provision,
            "recovery": rec,
            "recoverable": rec["recoverable"],
        })
    rows.sort(key=lambda r: r["recoverable"], reverse=True)
    total = round(sum(r["recoverable"] for r in rows), 2)
    return {"count": len(rows), "total_recoverable": total, "items": rows[:limit]}


@router.get("/{case_id}", response_model=schemas.InvestigationOut)
def get_investigation(case_id: int, db: Session = Depends(get_db)):
    c = db.get(models.Investigation, case_id)
    if not c:
        raise HTTPException(404, "Investigation not found")
    return schemas.InvestigationOut.model_validate(c)


@router.get("/{case_id}/context")
def case_context(case_id: int, db: Session = Depends(get_db)):
    """Everything the case-history view needs: which agent opened it, the pattern
    behind it, the evidence, whether it was forwarded (and to which agent), the
    drafted notices, and a full timeline."""
    from app.agents import registry
    from app.detection import feedback, pattern_registry

    c = db.get(models.Investigation, case_id)
    if not c:
        raise HTTPException(404, "Investigation not found")

    alert = db.get(models.Alert, c.alert_id) if c.alert_id else None
    tp = db.get(models.Taxpayer, c.taxpayer_id) if c.taxpayer_id else None
    try:
        details = json.loads(alert.details) if alert and alert.details else {}
    except json.JSONDecodeError:
        details = {}

    code = alert.check_code if alert else ""
    typ = details.get("typology") or details.get("typology_hint")
    opened_by = registry.agent_for_check(code)
    pattern = pattern_registry.pattern_for(code, typ)

    notices = (db.query(models.Notice)
               .filter(models.Notice.investigation_id == case_id)
               .order_by(models.Notice.created_at).all())
    forwarded = bool(notices)

    # Did confirming this case feed the learning loop? (feedback keyed by case_id)
    learned = [f for f in feedback.load() if f.get("case_id") == case_id]

    # ---- timeline (derived from timestamps; we have no separate audit log) ----
    def ev(ts, agent, kind, label):
        return {"ts": ts, "agent": agent, "kind": kind, "label": label}

    events = [ev(c.created_at, opened_by, "opened",
                 f"Case opened by {registry.name_of(opened_by)} "
                 f"from {alert.alert_type if alert else 'a detection alert'}")]
    if c.escalated_at:
        events.append(ev(c.escalated_at, "officer", "escalated", "Escalated by officer"))
    for n in notices:
        events.append(ev(n.created_at, "drafting", "notice",
                         f"{n.notice_type} drafted by {registry.name_of('drafting')}"))
    if learned:
        events.append(ev(learned[0].get("ts"), "novelty", "learned",
                         f"Confirmed → fed to the learning loop as '{learned[0].get('label')}'"))
    if c.resolved_at:
        events.append(ev(c.resolved_at, "officer", "resolved", "Case resolved"))
    events = [e for e in events if e["ts"]]
    events.sort(key=lambda e: str(e["ts"]))

    return {
        "investigation": schemas.InvestigationOut.model_validate(c),
        "taxpayer": schemas.TaxpayerOut.model_validate(tp) if tp else None,
        "alert": None if not alert else {
            "id": alert.id, "check_code": alert.check_code, "alert_type": alert.alert_type,
            "priority": alert.priority, "severity": alert.severity, "score": alert.score,
            "amount_at_risk": alert.amount_at_risk,
            "source_layer": details.get("source_layer", "rule"),
            "confidence": details.get("confidence"),
            "details": details,
        },
        "pattern": pattern,
        "opened_by": {"key": opened_by, "name": registry.name_of(opened_by)},
        "forwarded": forwarded,
        "forwarded_to": ({"key": "drafting", "name": registry.name_of("drafting")}
                         if forwarded else None),
        "notices": [
            {"id": n.id, "notice_type": n.notice_type, "legal_provision": n.legal_provision,
             "status": n.status, "created_at": n.created_at, "body": n.body}
            for n in notices
        ],
        "learning": {"confirmed": bool(learned),
                     "label": learned[0].get("label") if learned else None},
        "timeline": events,
    }


@router.get("/{case_id}/evidence")
def evidence_pack(case_id: int, db: Session = Depends(get_db)):
    """A complete, self-contained evidence bundle for adjudication (feature 8):
    the case, taxpayer, computed alert evidence + invoices, network ring (if any),
    recoverable breakdown, drafted notices, the derived timeline, AND the
    case-scoped audit trail with a chain-integrity check. This is the packet an
    officer exports so an ML-sourced finding can survive appeal."""
    from app.agents import registry
    from app.detection import pattern_registry

    c = db.get(models.Investigation, case_id)
    if not c:
        raise HTTPException(404, "Investigation not found")

    alert = db.get(models.Alert, c.alert_id) if c.alert_id else None
    tp = db.get(models.Taxpayer, c.taxpayer_id) if c.taxpayer_id else None
    try:
        details = json.loads(alert.details) if alert and alert.details else {}
    except json.JSONDecodeError:
        details = {}

    code = alert.check_code if alert else ""
    typ = details.get("typology") or details.get("typology_hint")
    pattern = pattern_registry.pattern_for(code, typ)
    rec = recovery.compute(c.amount_at_risk, check_code=code,
                           legal_provision=c.legal_provision, created_at=c.created_at)

    notices = (db.query(models.Notice)
               .filter(models.Notice.investigation_id == case_id)
               .order_by(models.Notice.created_at).all())

    trail = (db.query(models.AuditLog)
             .filter(models.AuditLog.entity_type == "investigation",
                     models.AuditLog.entity_id == case_id)
             .order_by(models.AuditLog.id).all())

    return {
        "generated_at": datetime.utcnow(),
        "case": schemas.InvestigationOut.model_validate(c),
        "taxpayer": schemas.TaxpayerOut.model_validate(tp) if tp else None,
        "pattern": pattern,
        "legal_basis": c.legal_provision or pattern.get("legal_basis"),
        "opened_by": {"key": registry.agent_for_check(code),
                      "name": registry.name_of(registry.agent_for_check(code))},
        "alert": None if not alert else {
            "id": alert.id, "check_code": alert.check_code,
            "alert_type": alert.alert_type, "priority": alert.priority,
            "severity": alert.severity, "score": alert.score,
            "amount_at_risk": alert.amount_at_risk,
            "source_layer": details.get("source_layer", "rule"),
            "confidence": details.get("confidence"),
        },
        "evidence": {
            "invoices": details.get("invoices", []),
            "ring_members": details.get("members"),
            "metrics": {k: v for k, v in details.items()
                        if k not in ("invoices", "members")},
        },
        "recovery": rec,
        "notices": [
            {"id": n.id, "notice_type": n.notice_type, "legal_provision": n.legal_provision,
             "status": n.status, "created_at": n.created_at, "served_at": n.served_at,
             "response_due": n.response_due, "outcome": n.outcome, "body": n.body}
            for n in notices
        ],
        "audit_trail": [
            {"id": r.id, "created_at": r.created_at, "actor": r.actor,
             "action": r.action, "summary": r.summary, "entry_hash": r.entry_hash}
            for r in trail
        ],
        "chain_integrity": audit.verify(db),
    }


@router.patch("/{case_id}", response_model=schemas.InvestigationOut)
def update_investigation(
    case_id: int, payload: schemas.InvestigationUpdate,
    db: Session = Depends(get_db), user: str = Depends(get_current_user),
):
    c = db.get(models.Investigation, case_id)
    if not c:
        raise HTTPException(404, "Investigation not found")

    data = payload.model_dump(exclude_unset=True)
    old_status = c.status
    new_status = data.get("status")
    if new_status == "resolved" and not c.resolved_at:
        c.resolved_at = datetime.utcnow()
    if new_status == "escalated" and not c.escalated_at:
        c.escalated_at = datetime.utcnow()
    # Closing / resolving an alert-backed case moves the alert with it.
    if new_status in ("resolved", "closed") and c.alert_id:
        a = db.get(models.Alert, c.alert_id)
        if a:
            a.status = "resolved" if new_status == "resolved" else "dismissed"

    # Resolving a case closes its live notices (the automated lifecycle's only
    # closing path — live notices are never auto-closed by the scheduler).
    if new_status in ("resolved", "closed"):
        try:
            from app import notice_automation
            notice_automation.close_for_investigation(db, c.id, user)
        except Exception:
            pass

    # Learn from the verdict on ML-sourced cases (best-effort; never block the edit).
    if new_status:
        try:
            _capture_feedback(db, c, new_status)
        except Exception:
            pass

    for k, v in data.items():
        setattr(c, k, v)

    # Audit officer edits (status change / assignment / sign-off).
    if new_status and new_status != old_status:
        audit.record(db, user, "case.status_change", "investigation", c.id,
                     summary=f"{c.case_number}: {old_status} → {new_status}",
                     detail={"from": old_status, "to": new_status,
                             "fields": [k for k in data if k != "status"]},
                     commit=False)
    elif data:
        audit.record(db, user, "case.edit", "investigation", c.id,
                     summary=f"{c.case_number}: edited {', '.join(data)}",
                     detail={"fields": list(data)}, commit=False)

    db.commit()
    db.refresh(c)
    return schemas.InvestigationOut.model_validate(c)
