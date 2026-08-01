"""Automated notice lifecycle (replaces the manual Notices page).

Each scheduler cycle:
  * auto-serves every drafted notice (draft -> served, stamping the statutory
    reply window), and
  * auto-escalates any served notice past its reply window (served -> escalated,
    i.e. DRC-07).

Closing is deliberately NOT automated on live notices — it is tied to case
resolution via `close_for_investigation`, so a notice an officer is still working
is never closed out from under them. Every transition is written to the audit
trail under the actor "system:auto", exactly like the manual path.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from app import audit, models
from app.notice_sla import sla_days

AUTO_ACTOR = "system:auto"


def _sla_for(n: models.Notice) -> int:
    return n.sla_days if n.sla_days else sla_days(n.notice_type)


def run(db: Session) -> dict:
    """Auto-serve drafts and auto-escalate overdue served notices. Idempotent."""
    now = datetime.utcnow()
    served = escalated = 0

    for n in db.query(models.Notice).filter(models.Notice.status == "draft").all():
        if not n.sla_days:
            n.sla_days = sla_days(n.notice_type)
        n.served_at = now
        n.response_due = now + timedelta(days=_sla_for(n))
        n.status = "served"
        audit.record(
            db, AUTO_ACTOR, "notice.serve", "notice", n.id,
            summary=f"{n.notice_type} draft → served (auto)",
            detail={"from": "draft", "to": "served", "auto": True,
                    "investigation_id": n.investigation_id},
            commit=False,
        )
        served += 1

    for n in db.query(models.Notice).filter(models.Notice.status == "served").all():
        if n.response_due and n.response_due.date() < now.date():
            n.closed_at = now
            n.outcome = "escalated_drc07"
            n.status = "escalated"
            audit.record(
                db, AUTO_ACTOR, "notice.escalate", "notice", n.id,
                summary=f"{n.notice_type} served → escalated (SLA breach, auto)",
                detail={"from": "served", "to": "escalated", "outcome": "escalated_drc07",
                        "auto": True, "investigation_id": n.investigation_id},
                commit=False,
            )
            escalated += 1

    db.commit()
    return {"served": served, "escalated": escalated}


def close_for_investigation(db: Session, investigation_id: int, actor: str) -> int:
    """Close a resolved case's live notices. served/responded -> closed (demand
    confirmed); still-draft -> dropped (never issued). Terminal states untouched.
    Does NOT commit — the caller (investigations PATCH) commits."""
    now = datetime.utcnow()
    closed = 0
    notices = (
        db.query(models.Notice)
        .filter(models.Notice.investigation_id == investigation_id,
                models.Notice.status.in_(("draft", "served", "responded")))
        .all()
    )
    for n in notices:
        old = n.status
        if old == "draft":
            n.status, n.outcome, act = "dropped", "dropped", "drop"
        else:
            n.status, n.outcome, act = "closed", "demand_confirmed", "close"
        n.closed_at = now
        audit.record(
            db, actor, f"notice.{act}", "notice", n.id,
            summary=f"{n.notice_type} {old} → {n.status} (case resolved)",
            detail={"from": old, "to": n.status, "outcome": n.outcome,
                    "auto": True, "investigation_id": investigation_id},
            commit=False,
        )
        closed += 1
    return closed
