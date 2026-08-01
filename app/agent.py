"""Fraud / investigation agents.

Turns high-risk detection `Alert` rows into `Investigation` cases. The agent uses
the configured LLM (app.llm — Claude or a self-hosted Hermes) to narrate the
evidence, recommend an action, and name the governing provision. If no LLM
back-end is configured it falls back to a deterministic template, so the loop
always works offline.

Design notes:
  * Deterministic engine detects; the LLM only *explains* — it never invents the
    numbers, which come straight from the Alert's `details`.
  * `analyze_alert` is idempotent: one Investigation per Alert. Re-running the
    loop never duplicates cases.
  * Every case is created in status "investigating" for a human officer to
    review, edit, and sign off — the LLM output is advisory.
"""
from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy.orm import Session

from app import llm, models

# An alert is "high risk" (agent-worthy) if it is critical or scores high.
HIGH_RISK_SCORE = 70.0

# Fallback provision map (check_code -> governing GST provision).
PROVISION = {
    "itc_overclaim": "Rule 88C r/w §42 (DRC-01C)",
    "rule_37_180day": "Rule 37 r/w §16(2) proviso",
    "rule_37a_supplier_nonfiling": "Rule 37A",
    "blocked_itc_17_5": "§17(5)",
    "gstr1_vs_3b_output": "§37 / §39",
    "rule_42_exempt": "Rule 42/43",
    "section_16_4_timebar": "§16(4)",
    "duplicate_itc": "§16 r/w Rule 36",
    "missing_irn_einvoice": "Rule 48(4)",
    "itc_spike": "§16 r/w §74 (fraudulent ITC)",
    "supplier_cancelled": "§16(2)(a)/(b) — non-existent supplier",
    "hsn_rate_mismatch": "§9 rate misclassification r/w §74",
    "hsn_missing_on_goods": "Rule 46 (invoice particulars)",
    "circular_trading": "§16 r/w §74 — fake ITC / bill trading",
    "buyer_reported_fake": "§16(2)(b) — no receipt of goods r/w §74 (fake ITC)",
    "ml_pattern": "§16 r/w §74 — fraudulent ITC (classifier pattern match)",
    "ml_anomaly": "§74 r/w §16 — suspected fraudulent ITC (novel pattern, under review)",
}

# Alert.priority (critical/pattern/medium) -> Investigation.priority.
_CASE_PRIORITY = {"critical": "critical", "pattern": "high", "medium": "medium"}


def is_high_risk(a: models.Alert) -> bool:
    return a.priority == "critical" or (a.score or 0) >= HIGH_RISK_SCORE


def _details(alert: models.Alert) -> dict:
    try:
        return json.loads(alert.details) if alert.details else {}
    except Exception:
        return {}


def _fallback_analysis(alert: models.Alert, taxpayer: models.Taxpayer | None) -> dict:
    """Deterministic case narrative when no LLM back-end is configured."""
    who = taxpayer.gstin if taxpayer else "the flagged entity"
    action = (
        "Issue ASMT-10 scrutiny notice and seek explanation."
        if alert.priority == "critical"
        else "Add to watchlist and request supporting documents."
    )
    return {
        "findings": (
            f"{alert.alert_type}: {alert.description} "
            f"Exposure ₹{alert.amount_at_risk:,.0f}. Evidence taken directly from the "
            f"detection engine's invoice-level breakout for {who}."
        ),
        "recommended_action": action,
        "legal_provision": PROVISION.get(alert.check_code, "GST Act — to be determined"),
    }


def _llm_analysis(alert: models.Alert, taxpayer: models.Taxpayer | None) -> dict:
    d = _details(alert)
    # Keep the prompt bounded — send at most the first invoices in the breakout.
    if isinstance(d.get("invoices"), list):
        d = {**d, "invoices": d["invoices"][:8]}

    tp = (
        f"{taxpayer.gstin} ({taxpayer.legal_name}), business_type={taxpayer.business_type}, "
        f"risk_score={taxpayer.risk_score}"
        if taxpayer else "not attributable to a single GSTIN (network-level pattern)"
    )
    system = (
        "You are a GST enforcement investigation assistant. You explain evidence "
        "already computed by a deterministic detection engine — you must NOT invent "
        "numbers, invoices, or provisions. Base everything on the JSON supplied. "
        "Respond ONLY with JSON."
    )
    prompt = (
        f"Alert type: {alert.alert_type}\n"
        f"Check code: {alert.check_code}\n"
        f"Priority: {alert.priority}  Severity: {alert.severity}\n"
        f"Amount at risk: {alert.amount_at_risk}\n"
        f"Taxpayer: {tp}\n"
        f"Description: {alert.description}\n"
        f"Evidence (JSON): {json.dumps(d)[:4000]}\n\n"
        'Return JSON: {"findings": "<=120 word evidence-based narrative", '
        '"recommended_action": "concrete next step for the officer", '
        '"legal_provision": "the specific GST section/rule"}'
    )
    raw = llm.complete(prompt, system=system, max_tokens=500)
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()
    data = json.loads(raw)
    # Guard: fill any missing key from the fallback so the row is always complete.
    fb = _fallback_analysis(alert, taxpayer)
    for k in ("findings", "recommended_action", "legal_provision"):
        if not data.get(k):
            data[k] = fb[k]
    return data


def analyze_alert(db: Session, alert: models.Alert) -> models.Investigation | None:
    """Create (idempotently) an Investigation for one alert. Returns it, or the
    existing case if one already exists."""
    existing = (
        db.query(models.Investigation)
        .filter(models.Investigation.alert_id == alert.id)
        .first()
    )
    if existing:
        return existing

    taxpayer = db.get(models.Taxpayer, alert.taxpayer_id) if alert.taxpayer_id else None

    if llm.is_enabled():
        try:
            analysis = _llm_analysis(alert, taxpayer)
        except Exception:
            analysis = _fallback_analysis(alert, taxpayer)
    else:
        analysis = _fallback_analysis(alert, taxpayer)

    inv = models.Investigation(
        alert_id=alert.id,
        taxpayer_id=alert.taxpayer_id,
        case_number=f"CASE-{alert.id}",
        title=alert.title,
        description=alert.description,
        status="investigating",
        priority=_CASE_PRIORITY.get(alert.priority, "medium"),
        severity=alert.severity,
        alert_type=alert.alert_type,
        score=alert.score,
        amount_at_risk=alert.amount_at_risk,
        findings=analysis["findings"],
        recommended_action=analysis["recommended_action"],
        legal_provision=analysis["legal_provision"],
    )
    db.add(inv)
    alert.status = "investigating"
    db.commit()
    db.refresh(inv)
    return inv


def run_fraud_loop(
    db: Session,
    limit: int | None = None,
    include: set[str] | None = None,
    exclude: set[str] | None = None,
) -> dict:
    """Scan open high-risk alerts and open an Investigation for each.

    `include` / `exclude` filter by Alert.check_code so different agents can own
    different alert sources (e.g. the detection agent excludes 'ml_anomaly', which
    the novelty agent owns). This is the 'agents review high-risk flags' loop.
    """
    q = (
        db.query(models.Alert)
        .filter(models.Alert.status == "open")
        .order_by(models.Alert.score.desc(), models.Alert.amount_at_risk.desc())
    )
    alerts = [
        a for a in q.all()
        if is_high_risk(a)
        and (include is None or a.check_code in include)
        and (exclude is None or a.check_code not in exclude)
    ]
    if limit:
        alerts = alerts[:limit]

    # One query for all alert_ids that already have a case, instead of one
    # existence query per alert (N+1). analyze_alert stays idempotent regardless.
    existing_ids = {aid for (aid,) in db.query(models.Investigation.alert_id).all()}
    created, skipped, cases = 0, 0, []
    for a in alerts:
        if a.id in existing_ids:
            skipped += 1
        else:
            created += 1
        cases.append(analyze_alert(db, a))

    return {
        "reviewed": len(alerts),
        "cases_created": created,
        "already_open": skipped,
        "case_ids": [c.id for c in cases],
    }
