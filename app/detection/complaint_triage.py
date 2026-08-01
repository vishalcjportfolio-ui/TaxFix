"""Complaint triage.

Uses the configured LLM (Claude, or a self-hosted Hermes via app.llm) to
classify a free-text complaint into a category + severity and write a one-line
summary for the case officer. If no LLM back-end is configured, falls back to a
transparent keyword rule engine so the system still works offline.
"""
from __future__ import annotations

import json

from app import llm

CATEGORIES = ["fake_invoice", "itc_denial", "non_filing", "wrong_gstin", "other"]

_KEYWORDS = {
    "fake_invoice": ["fake", "bogus", "fraud", "no supply", "without goods", "bill trading"],
    "itc_denial": ["itc", "input tax", "credit denied", "credit not", "2b", "reversal"],
    "non_filing": ["not filed", "non filing", "gstr", "return not", "defaulter"],
    "wrong_gstin": ["wrong gstin", "invalid gstin", "cancelled gstin", "fake gstin"],
}


def _rule_based(subject: str, body: str) -> dict:
    text = f"{subject} {body}".lower()
    category, hits = "other", 0
    for cat, words in _KEYWORDS.items():
        c = sum(1 for w in words if w in text)
        if c > hits:
            category, hits = cat, c
    severity = "high" if any(w in text for w in ["fraud", "fake", "bogus", "crore", "lakh"]) else "medium"
    return {
        "category": category,
        "severity": severity,
        "summary": f"Auto-classified as {category.replace('_', ' ')} (rule-based).",
    }


def triage(subject: str, body: str) -> dict:
    if not llm.is_enabled():
        return _rule_based(subject, body)

    try:
        prompt = (
            "You are a GST enforcement intake officer. Classify this taxpayer "
            "complaint. Respond ONLY with JSON: "
            '{"category": one of '
            f"{CATEGORIES}, "
            '"severity": "low"|"medium"|"high", "summary": "<=25 word summary"}.\n\n'
            f"Subject: {subject}\nComplaint: {body}"
        )
        raw = llm.complete(prompt, max_tokens=300)
        # Strip code fences if present.
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        data = json.loads(raw)
        if data.get("category") not in CATEGORIES:
            data["category"] = "other"
        return data
    except Exception:
        # Never let triage failure block complaint intake.
        return _rule_based(subject, body)
