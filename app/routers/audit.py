"""Audit trail (feature 8) — read + integrity verification.

  GET /api/audit          -> the append-only log, newest first (filterable)
  GET /api/audit/verify   -> walk the hash chain, prove nothing was tampered with

Writes happen through app.audit.record() from the action endpoints, never here.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app import audit, models
from app.database import get_db

router = APIRouter(prefix="/api/audit", tags=["audit"])


@router.get("")
def list_audit(entity_type: str | None = None, entity_id: int | None = None,
               action: str | None = None, limit: int = 200,
               db: Session = Depends(get_db)):
    q = db.query(models.AuditLog).order_by(models.AuditLog.id.desc())
    if entity_type:
        q = q.filter(models.AuditLog.entity_type == entity_type)
    if entity_id is not None:
        q = q.filter(models.AuditLog.entity_id == entity_id)
    if action:
        q = q.filter(models.AuditLog.action == action)
    rows = q.limit(limit).all()
    return [
        {
            "id": r.id,
            "created_at": r.created_at,
            "actor": r.actor,
            "action": r.action,
            "entity_type": r.entity_type,
            "entity_id": r.entity_id,
            "summary": r.summary,
            "detail": json.loads(r.detail or "{}"),
            "entry_hash": r.entry_hash,
            "prev_hash": r.prev_hash,
        }
        for r in rows
    ]


@router.get("/verify")
def verify_chain(db: Session = Depends(get_db)):
    """Tamper-evidence check: recompute every hash and report the first break."""
    return audit.verify(db)
