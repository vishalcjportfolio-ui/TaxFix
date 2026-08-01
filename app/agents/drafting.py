"""Notice-drafting agent — turns confirmed cases into statutory notices.

For high-priority / escalated investigations it drafts the appropriate notice
(ASMT-10 scrutiny, DRC-01C for ITC overclaim, or a §74 show-cause for fraudulent
ITC), grounded strictly in the case's computed evidence. One notice per case
(idempotent). Uses the LLM if configured, else a deterministic template.
"""
from __future__ import annotations

from datetime import date

from sqlalchemy.orm import Session

from app import llm, models
from app.notice_sla import sla_days

# check_code families that warrant a §74 fraud show-cause rather than scrutiny.
_SCN_CODES = {"circular_trading", "ml_pattern", "ml_anomaly", "buyer_reported_fake"}


def _notice_type(check_code: str, provision: str | None) -> tuple[str, str]:
    if check_code == "itc_overclaim":
        return "DRC-01C", provision or "Rule 88C r/w §42"
    if check_code in _SCN_CODES:
        return "DRC-01A (§74 show-cause)", provision or "§74 — fraudulent ITC"
    return "ASMT-10", provision or "§61 — return scrutiny"


def _fallback_body(c, tp, notice_type, provision) -> str:
    who = f"{tp.gstin} ({tp.legal_name})" if tp else "the taxpayer"
    return (
        f"NOTICE — {notice_type} under {provision}\n"
        f"Case: {c.case_number}    Date: {date.today().isoformat()}\n"
        f"To: {who}\n\n"
        f"1. On examination of the return and invoice data it is observed that: "
        f"{c.findings}\n"
        f"2. The revenue exposure is assessed at Rs {c.amount_at_risk:,.0f}.\n"
        f"3. Proposed action: {c.recommended_action}\n\n"
        f"You are hereby called upon to show cause / furnish an explanation with "
        f"supporting documents within 15 days of receipt, failing which the matter "
        f"will be adjudicated on the basis of available records."
    )


def _draft_body(c, tp, notice_type, provision) -> str:
    if not llm.is_enabled():
        return _fallback_body(c, tp, notice_type, provision)
    who = f"{tp.gstin} ({tp.legal_name})" if tp else "the taxpayer"
    system = (
        "You are a GST enforcement officer drafting a formal statutory notice. "
        "Use ONLY the facts supplied — do not invent numbers, invoices, or "
        "provisions. Keep it formal and under 200 words."
    )
    prompt = (
        f"Draft a {notice_type} under {provision}.\n"
        f"Taxpayer: {who}\nCase: {c.case_number}\n"
        f"Findings: {c.findings}\nExposure: Rs {c.amount_at_risk:,.0f}\n"
        f"Proposed action: {c.recommended_action}\n"
        f"Include a 15-day show-cause window."
    )
    try:
        return llm.complete(prompt, system=system, max_tokens=400)
    except Exception:
        return _fallback_body(c, tp, notice_type, provision)


def run(db: Session, limit: int | None = None) -> dict:
    have_notice = {n.investigation_id for n in db.query(models.Notice).all()}
    cases = (
        db.query(models.Investigation)
        .filter(models.Investigation.status.in_(("investigating", "escalated")))
        .order_by(models.Investigation.score.desc())
        .all()
    )
    drafted, ids = 0, []
    for c in cases:
        if c.id in have_notice:
            continue
        if not (c.status == "escalated" or c.priority in ("critical", "high")):
            continue
        alert = db.get(models.Alert, c.alert_id) if c.alert_id else None
        ntype, prov = _notice_type(alert.check_code if alert else "", c.legal_provision)
        tp = db.get(models.Taxpayer, c.taxpayer_id) if c.taxpayer_id else None
        db.add(models.Notice(
            investigation_id=c.id, notice_type=ntype, legal_provision=prov,
            body=_draft_body(c, tp, ntype, prov), status="draft",
            sla_days=sla_days(ntype),   # statutory reply window, fixed at draft time
        ))
        drafted += 1
        ids.append(c.id)
        if limit and drafted >= limit:
            break
    db.commit()
    return {"agent": "drafting", "drafted": drafted, "case_ids": ids}
