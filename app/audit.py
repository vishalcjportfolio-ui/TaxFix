"""Append-only, tamper-evident audit trail (feature 8).

Every officer action and consequential agent decision is written here as a
hash-chained row: `entry_hash = sha256(prev_hash + canonical_payload)`. Because
each row commits the hash of the one before it, deleting or editing any historical
row breaks every hash after it — `verify()` walks the chain and reports the first
break. This is what lets an ML-sourced finding survive appeal: the chain of
custody is provable, not just asserted.

Usage (best-effort — never let audit failure block the primary action):
    from app import audit
    audit.record(db, actor, "case.status_change", "investigation", case.id,
                 summary="...", detail={"from": "investigating", "to": "escalated"})
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime

from sqlalchemy.orm import Session

from app import models

_GENESIS = "0" * 64


def _canonical(actor: str, action: str, entity_type: str, entity_id, ts: str,
               summary: str, detail: dict | None) -> str:
    payload = {
        "actor": actor, "action": action, "entity_type": entity_type,
        "entity_id": entity_id, "ts": ts, "summary": summary,
        "detail": detail or {},
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _last_hash(db: Session) -> str:
    row = (db.query(models.AuditLog.entry_hash)
           .order_by(models.AuditLog.id.desc()).first())
    return row[0] if row and row[0] else _GENESIS


def record(db: Session, actor: str, action: str, entity_type: str,
           entity_id: int | None = None, *, summary: str = "",
           detail: dict | None = None, commit: bool = True) -> models.AuditLog | None:
    """Append one audit entry, chained to the previous. Best-effort."""
    try:
        prev = _last_hash(db)
        ts = datetime.utcnow()
        body = _canonical(actor, action, entity_type, entity_id,
                          ts.isoformat(), summary, detail)
        entry_hash = hashlib.sha256((prev + body).encode()).hexdigest()
        row = models.AuditLog(
            created_at=ts, actor=actor, action=action, entity_type=entity_type,
            entity_id=entity_id, summary=summary,
            detail=json.dumps(detail or {}, default=str),
            prev_hash=prev, entry_hash=entry_hash,
        )
        db.add(row)
        if commit:
            db.commit()
        return row
    except Exception:
        db.rollback()
        return None


def verify(db: Session) -> dict:
    """Walk the whole chain and confirm no row has been altered or removed."""
    rows = db.query(models.AuditLog).order_by(models.AuditLog.id.asc()).all()
    prev = _GENESIS
    for r in rows:
        body = _canonical(r.actor, r.action, r.entity_type, r.entity_id,
                          r.created_at.isoformat() if r.created_at else "",
                          r.summary, json.loads(r.detail or "{}"))
        expected = hashlib.sha256((prev + body).encode()).hexdigest()
        if r.prev_hash != prev or r.entry_hash != expected:
            return {"ok": False, "entries": len(rows), "broken_at": r.id}
        prev = r.entry_hash
    return {"ok": True, "entries": len(rows), "broken_at": None}
