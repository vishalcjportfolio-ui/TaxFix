r"""Notice lifecycle tracker (feature 3).

A drafted notice is only impact once it is served, tracked against its statutory
reply window, and driven to an outcome. This router exposes the full lifecycle:

  GET   /api/notices                 -> all notices with computed SLA + overdue flag
  GET   /api/notices/summary         -> counts by stage + overdue count
  PATCH /api/notices/{id}            -> advance state (serve/respond/close/escalate/drop)

State machine:  draft -> served -> responded -> closed
                              \-> escalated (DRC-07)
                draft ----------------------> dropped
"""
from __future__ import annotations

from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app import audit, models, schemas
from app.auth import get_current_user
from app.database import get_db
from app.notice_sla import sla_days

router = APIRouter(prefix="/api/notices", tags=["notices"])

# Which action is legal from which state.
_TRANSITIONS = {
    "serve": ({"draft"}, "served"),
    "respond": ({"served"}, "responded"),
    "close": ({"served", "responded"}, "closed"),
    "escalate": ({"served", "responded"}, "escalated"),
    "drop": ({"draft", "served", "responded"}, "dropped"),
}


def _sla_for(n: models.Notice) -> int:
    """Stamped window if present, else derive from the type (legacy rows)."""
    return n.sla_days if n.sla_days else sla_days(n.notice_type)


def _serialize(n: models.Notice) -> dict:
    days = _sla_for(n)
    overdue = False
    days_left = None
    if n.status == "served" and n.response_due:
        delta = (n.response_due.date() - datetime.utcnow().date()).days
        days_left = delta
        overdue = delta < 0
    return {
        "id": n.id,
        "investigation_id": n.investigation_id,
        "notice_type": n.notice_type,
        "legal_provision": n.legal_provision,
        "status": n.status,
        "body": n.body,
        "created_at": n.created_at,
        "served_at": n.served_at,
        "response_due": n.response_due,
        "responded_at": n.responded_at,
        "closed_at": n.closed_at,
        "outcome": n.outcome,
        "sla_days": days,
        "days_left": days_left,
        "overdue": overdue,
    }


@router.get("")
def list_notices(status: str | None = None, overdue_only: bool = False,
                 db: Session = Depends(get_db)):
    q = db.query(models.Notice).order_by(models.Notice.created_at.desc())
    if status:
        q = q.filter(models.Notice.status == status)
    rows = [_serialize(n) for n in q.all()]
    if overdue_only:
        rows = [r for r in rows if r["overdue"]]
    return rows


@router.get("/summary")
def summary(db: Session = Depends(get_db)):
    rows = [_serialize(n) for n in db.query(models.Notice).all()]
    by_status: dict[str, int] = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    overdue = sum(1 for r in rows if r["overdue"])
    return {
        "total": len(rows),
        "by_status": by_status,
        "overdue": overdue,
        "awaiting_response": by_status.get("served", 0),
    }


@router.patch("/{notice_id}")
def advance(notice_id: int, payload: schemas.NoticeAction,
            db: Session = Depends(get_db), user: str = Depends(get_current_user)):
    n = db.get(models.Notice, notice_id)
    if not n:
        raise HTTPException(404, "Notice not found")

    action = payload.action
    if action not in _TRANSITIONS:
        raise HTTPException(400, f"Unknown action {action!r}")
    allowed, new_status = _TRANSITIONS[action]
    if (n.status or "draft") not in allowed:
        raise HTTPException(409, f"Cannot {action} a notice in state {n.status!r}")

    now = datetime.utcnow()
    old_status = n.status
    if action == "serve":
        if not n.sla_days:
            n.sla_days = sla_days(n.notice_type)  # backfill legacy rows on first serve
        n.served_at = now
        n.response_due = now + timedelta(days=_sla_for(n))
    elif action == "respond":
        n.responded_at = now
    elif action in ("close", "escalate", "drop"):
        n.closed_at = now
        n.outcome = payload.outcome or {
            "close": "demand_confirmed", "escalate": "escalated_drc07", "drop": "dropped",
        }[action]
    n.status = new_status

    audit.record(
        db, user, f"notice.{action}", "notice", n.id,
        summary=f"{n.notice_type} {old_status} → {new_status}"
                + (f" ({n.outcome})" if n.outcome and action != "serve" else ""),
        detail={"from": old_status, "to": new_status, "outcome": n.outcome,
                "note": payload.note, "investigation_id": n.investigation_id},
        commit=False,
    )
    db.commit()
    db.refresh(n)
    return _serialize(n)
