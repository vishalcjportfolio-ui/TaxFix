"""Detection agent — known scams (rules + trained classifier).

Owns every high-risk alert EXCEPT the anomaly layer's novel flags (those belong
to the novelty agent). Opens one investigation per flag, idempotently.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from app import agent

# The novelty agent owns anomaly flags; everything else (rules, circular trading,
# classifier pattern matches, buyer-reported fakes) is "known" and lands here.
NOVELTY_CODES = {"ml_anomaly"}


def run(db: Session, limit: int | None = None) -> dict:
    result = agent.run_fraud_loop(db, limit=limit, exclude=NOVELTY_CODES)
    result["agent"] = "detection"
    return result
