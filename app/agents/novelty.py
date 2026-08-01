"""Novelty & learning agent — novel scams (anomaly layer) + the learn loop.

Opens a review case for each anomaly flag (entities unlike anything legit, no
known typology). Then closes the loop: once officers have confirmed/rejected
enough of these flags — captured as feedback by the investigations router — it
retrains so the newly-confirmed pattern becomes a named classifier typology.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from app import agent
from app.detection import feedback, model_store

# Retrain once this many NEW verdicts have accrued since the last training.
LEARN_THRESHOLD = 3

NOVELTY_CODES = {"ml_anomaly"}


def _maybe_learn() -> dict:
    """Fold accrued human feedback into the model when enough has piled up."""
    bundle = model_store.load()
    trained_on = int(bundle.meta.get("n_feedback", 0)) if bundle else 0
    pending = feedback.count()
    new = pending - trained_on
    if new >= LEARN_THRESHOLD:
        from app.detection import train  # local import: heavy deps
        meta = train.train_and_persist()
        return {"retrained": True, "folded_feedback": meta["n_feedback"],
                "classes": len(meta["classes"])}
    return {"retrained": False, "pending_feedback": pending, "trained_on": trained_on,
            "need": max(0, LEARN_THRESHOLD - new)}


def run(db: Session, limit: int | None = None) -> dict:
    result = agent.run_fraud_loop(db, limit=limit, include=NOVELTY_CODES)
    result["agent"] = "novelty"
    result["learning"] = _maybe_learn()
    return result
