"""Recovery-value estimation (feature 1 — go after the money, not the count).

Detection surfaces `amount_at_risk` (the tax / ITC exposure). What an officer
actually recovers is that base PLUS statutory interest and penalty. This module
turns one exposure figure into the full recoverable amount so cases can be
ranked by rupees at stake, not by detection confidence.

The model is deliberately transparent and defensible:
  * tax        = amount_at_risk (wrongly-availed ITC / evaded output tax)
  * interest   = tax * 18% p.a. (§50) accrued over days the demand is outstanding
  * penalty    = tax * penalty_rate, where the rate follows the section the case
                 is booked under (§74 fraud = 100%, §73 non-fraud = 10%,
                 Rule 88C / scrutiny mismatch = 15% as an interim estimate).

These are estimates for prioritisation, not an adjudication order.
"""
from __future__ import annotations

from datetime import date, datetime

INTEREST_RATE = 0.18  # §50(3) — 18% per annum on wrongly-availed/utilised ITC

# Penalty rate by the governing section. Keys are matched as substrings against
# the case's legal_provision / check_code, most-specific first.
_PENALTY_BY_SECTION = [
    ("74", 1.00),   # §74 — fraud / wilful misstatement: penalty = 100% of tax
    ("73", 0.10),   # §73 — non-fraud: 10% of tax (or ₹10k, whichever higher)
    ("88c", 0.15),  # Rule 88C / DRC-01C ITC mismatch — interim estimate
    ("17(5)", 1.00),
    ("16", 0.15),
]

# check_codes that are inherently §74 (fraud) regardless of the wording stored.
_FRAUD_CODES = {
    "circular_trading", "ml_pattern", "ml_anomaly", "buyer_reported_fake",
    "itc_spike", "supplier_cancelled", "duplicate_itc",
}


def _penalty_rate(check_code: str | None, legal_provision: str | None) -> tuple[float, str]:
    if check_code in _FRAUD_CODES:
        return 1.00, "§74 (100%)"
    hay = f"{legal_provision or ''} {check_code or ''}".lower()
    for needle, rate in _PENALTY_BY_SECTION:
        if needle in hay:
            label = {1.00: "§74 (100%)", 0.10: "§73 (10%)", 0.15: "Rule 88C (15%)"}.get(
                rate, f"{int(rate * 100)}%")
            return rate, label
    return 0.15, "estimate (15%)"


def _days_outstanding(created_at) -> int:
    if not created_at:
        return 0
    ref = created_at
    if isinstance(ref, datetime):
        ref = ref.date()
    elif isinstance(ref, str):
        try:
            ref = datetime.fromisoformat(ref).date()
        except ValueError:
            return 0
    if not isinstance(ref, date):
        return 0
    return max((date.today() - ref).days, 0)


def compute(amount_at_risk: float, *, check_code: str | None = None,
            legal_provision: str | None = None, created_at=None) -> dict:
    """Return the recoverable breakdown for one exposure figure."""
    tax = round(max(amount_at_risk or 0.0, 0.0), 2)
    days = _days_outstanding(created_at)
    interest = round(tax * INTEREST_RATE * days / 365.0, 2)
    rate, rate_label = _penalty_rate(check_code, legal_provision)
    penalty = round(tax * rate, 2)
    total = round(tax + interest + penalty, 2)
    return {
        "tax": tax,
        "interest": interest,
        "penalty": penalty,
        "recoverable": total,
        "penalty_rate": rate,
        "penalty_basis": rate_label,
        "interest_days": days,
        "interest_rate": INTEREST_RATE,
    }
