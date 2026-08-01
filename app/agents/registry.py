"""Static description of the enforcement agents — served to the admin panel."""
from __future__ import annotations

AGENTS = [
    {
        "key": "detection",
        "name": "Fraud Detection Agent",
        "layer": "rules + classifier",
        "scope": "known",
        "description": (
            "Reviews deterministic rule hits and trained-classifier pattern "
            "matches (known scams). Opens an investigation for each high-risk "
            "flag and cites the governing GST provision."
        ),
    },
    {
        "key": "novelty",
        "name": "Novelty & Learning Agent",
        "layer": "anomaly detector",
        "scope": "novel",
        "description": (
            "Watches the anomaly layer for entities unlike anything legitimate — "
            "possible NEW scams with no known typology. Opens a review case for "
            "each, and once officers confirm enough of them, retrains so the "
            "pattern becomes one the classifier can name."
        ),
    },
    {
        "key": "drafting",
        "name": "Notice Drafting Agent",
        "layer": "explanation",
        "scope": "workflow",
        "description": (
            "Turns confirmed / escalated cases into draft statutory notices "
            "(ASMT-10, DRC-01C, or a §74 show-cause), grounded strictly in the "
            "evidence the detection engine computed."
        ),
    },
    {
        "key": "investigator",
        "name": "Investigation Follow-up",
        "layer": "case management",
        "scope": "cases",
        "description": (
            "Follows up every open investigation — tracks status across the whole "
            "caseload, compiles the evidence bundle, and readies the next step "
            "for the officer."
        ),
    },
    {
        "key": "complaints",
        "name": "Complaint Management",
        "layer": "intake triage",
        "scope": "complaints",
        "description": (
            "Triages inbound complaints, classifies category and severity, and "
            "routes them toward enforcement."
        ),
    },
]

BY_KEY = {a["key"]: a for a in AGENTS}


def agent_for_check(check_code: str) -> str:
    """Which agent owns an alert of this check_code."""
    return "novelty" if check_code == "ml_anomaly" else "detection"


def name_of(key: str) -> str:
    a = BY_KEY.get(key)
    return a["name"] if a else key
