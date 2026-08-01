"""Human-in-the-loop review queue for novel / uncertain findings (feature 9).

The anomaly layer's fixed threshold has a known false-positive tail, so its hits
must not sit in the main worklist. This queue isolates them (plus low-confidence
classifier hits) into a bounded, top-k review budget where an officer confirms or
rejects each one. Every verdict feeds the active-learning loop and, once enough
accrue, the model is retrained — turning a first-seen "novel" entity into a named
typology the classifier recognises.

  GET  /api/review-queue                 -> the bounded queue, richest exposure first
  POST /api/review-queue/{case_id}/verdict  -> confirm (real) / reject (legit)
"""
from __future__ import annotations

import json
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app import audit, models, schemas
from app.agents.novelty import LEARN_THRESHOLD
from app.auth import get_current_user
from app.database import get_db
from app.detection import feedback, model_store, pattern_registry, recovery
from app.routers.investigations import _capture_feedback

router = APIRouter(prefix="/api/review-queue", tags=["review-queue"])

# Novel = anomaly layer; uncertain = classifier hit under this confidence.
_UNCERTAIN_CONFIDENCE = 0.65


def _learn_progress() -> dict:
    bundle = model_store.load()
    trained_on = int(bundle.meta.get("n_feedback", 0)) if bundle else 0
    pending = feedback.count()
    new = pending - trained_on
    return {
        "pending_feedback": pending,
        "trained_on": trained_on,
        "new_since_train": max(0, new),
        "threshold": LEARN_THRESHOLD,
        "ready_to_retrain": new >= LEARN_THRESHOLD,
    }


@router.get("")
def review_queue(budget: int = 25, db: Session = Depends(get_db)):
    """Open novel/uncertain cases, ranked by recoverable exposure, capped at `budget`."""
    cases = (db.query(models.Investigation)
             .filter(models.Investigation.status == "investigating")
             .all())
    items = []
    for c in cases:
        alert = db.get(models.Alert, c.alert_id) if c.alert_id else None
        if not alert:
            continue
        code = alert.check_code
        try:
            details = json.loads(alert.details or "{}")
        except json.JSONDecodeError:
            details = {}
        confidence = details.get("confidence")
        is_novel = code == "ml_anomaly"
        is_uncertain = code == "ml_pattern" and (
            confidence is None or confidence < _UNCERTAIN_CONFIDENCE)
        if not (is_novel or is_uncertain):
            continue

        tp = db.get(models.Taxpayer, c.taxpayer_id) if c.taxpayer_id else None
        typ = details.get("typology") or details.get("typology_hint")
        pattern = pattern_registry.pattern_for(code, typ)
        rec = recovery.compute(c.amount_at_risk, check_code=code,
                               legal_provision=c.legal_provision, created_at=c.created_at)
        items.append({
            "case_id": c.id,
            "case_number": c.case_number,
            "title": c.title,
            "gstin": tp.gstin if tp else None,
            "legal_name": tp.legal_name if tp else None,
            "kind": "novel" if is_novel else "uncertain",
            "source_layer": "anomaly" if is_novel else "classifier",
            "confidence": confidence,
            "score": c.score,
            "amount_at_risk": c.amount_at_risk,
            "recoverable": rec["recoverable"],
            "recovery": rec,
            "pattern": pattern,
            "findings": c.findings,
            "created_at": c.created_at,
            "why_flagged": details.get("reason") or pattern.get("description"),
        })
    items.sort(key=lambda x: x["recoverable"], reverse=True)
    return {
        "count": len(items),
        "budget": budget,
        "items": items[:budget],
        "learning": _learn_progress(),
    }


@router.post("/{case_id}/verdict")
def submit_verdict(case_id: int, payload: schemas.ReviewVerdict,
                   db: Session = Depends(get_db), user: str = Depends(get_current_user)):
    c = db.get(models.Investigation, case_id)
    if not c:
        raise HTTPException(404, "Case not found")
    if payload.verdict not in ("confirm", "reject"):
        raise HTTPException(400, "verdict must be 'confirm' or 'reject'")

    now = datetime.utcnow()
    if payload.verdict == "confirm":
        new_status = "escalated"
        c.status = new_status
        if not c.escalated_at:
            c.escalated_at = now
    else:
        new_status = "closed"
        c.status = new_status
        if c.alert_id:
            a = db.get(models.Alert, c.alert_id)
            if a:
                a.status = "dismissed"

    # Active-learning: turn the verdict into a labelled example (best-effort).
    try:
        _capture_feedback(db, c, new_status)
    except Exception:
        pass

    audit.record(
        db, user, "review.verdict", "investigation", c.id,
        summary=f"{c.case_number}: {payload.verdict} → {new_status}",
        detail={"verdict": payload.verdict, "new_status": new_status,
                "note": payload.note},
        commit=False,
    )
    db.commit()
    db.refresh(c)
    return {"case_id": c.id, "status": c.status, "verdict": payload.verdict,
            "learning": _learn_progress()}
