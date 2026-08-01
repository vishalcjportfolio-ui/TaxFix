"""Runs the three agents in order: detect -> flag novelty/learn -> draft notices."""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.agents import detection, drafting, novelty


def run_cycle(db: Session) -> dict:
    det = detection.run(db)
    nov = novelty.run(db)
    dra = drafting.run(db)
    # Automated notice lifecycle: serve fresh drafts, escalate overdue ones.
    from app import notice_automation
    notices = notice_automation.run(db)
    return {
        "detection": det,
        "novelty": nov,
        "drafting": dra,
        "notices": notices,
        "cases_created": det.get("cases_created", 0) + nov.get("cases_created", 0),
    }


def run_one(db: Session, key: str) -> dict:
    if key == "detection":
        return detection.run(db)
    if key == "novelty":
        return novelty.run(db)
    if key == "drafting":
        return drafting.run(db)
    if key == "investigator":
        # follows up the whole caseload = detection + novelty case-opening
        d, n = detection.run(db), novelty.run(db)
        return {"agent": "investigator",
                "cases_created": d.get("cases_created", 0) + n.get("cases_created", 0)}
    if key == "complaints":
        from app import models
        return {"agent": "complaints",
                "reviewed": db.query(models.Complaint).count()}
    return {"agent": key}
