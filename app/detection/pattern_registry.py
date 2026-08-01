"""The canonical scam-pattern library — one source of truth.

Every fraud pattern the system knows lives here: its name, family, the GST
provision it offends, and HOW it is detected (deterministic rule, learned
classifier, or both). The generator produces labelled examples for the
`classifier` patterns; the rules engine cites the `legal_basis`; the anomaly
layer catches anything NOT in this list and, once an officer confirms it,
`feedback` + `retrain` add it here in spirit (a new class the classifier learns).

`GET /api/agents/patterns` serves this so the panel can show the full library and
which patterns the current model has actually been trained on.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Pattern:
    key: str            # classifier label / stable id
    name: str           # human name
    family: str         # network | itc | hsn | output | filing
    method: str         # rule | classifier | rule+classifier | anomaly
    legal_basis: str
    description: str
    trained: bool = True  # is this a classifier typology the model learns?


# --- Network / relationship fraud (behavioural graph shapes) ---------------
_NETWORK = [
    Pattern("carousel", "Circular trading / carousel (MTIC)", "network",
            "rule+classifier", "§16 r/w §74",
            "Closed ring of near-equal high-value invoices to pass fake ITC and inflate turnover."),
    Pattern("bill_trader", "Fake invoicing / bill trading", "network",
            "rule+classifier", "§16(2)(b) r/w §74",
            "A shell issues invoices without any supply of goods and passes on bogus ITC."),
    Pattern("missing_trader", "Missing trader / disappearing supplier", "network",
            "rule+classifier", "§16(2)(a)/(b), §29",
            "Register, bill large, never file 3B, then vanish or get cancelled."),
    Pattern("turnover_inflation", "Turnover inflation ring", "network",
            "rule+classifier", "§16 r/w §74",
            "A small clique round-trips invoices to pad turnover for credit or tenders."),
    Pattern("fan_in_hub", "Fan-in ITC hub", "network",
            "classifier", "§16 r/w §74",
            "Many shells funnel fake ITC into one beneficiary that claims an outsized credit."),
    Pattern("layering", "Layering / pass-through conduit", "network",
            "classifier", "§16 r/w §74",
            "Conduits pass near-equal value straight through to break the audit trail."),
    Pattern("value_manipulation", "Invoice value manipulation", "network",
            "classifier", "§15 r/w §74",
            "Systematic over-billing (to inflate ITC) or under-billing (to dodge output tax)."),
    Pattern("itc_overclaim", "ITC overclaim vs 2B", "itc",
            "rule+classifier", "Rule 88C / §42 (DRC-01C)",
            "GSTR-3B ITC materially exceeds the GSTR-2B eligible amount."),
]

# --- ITC / document scams (single-entity, still fraudulent) ----------------
_ITC = [
    Pattern("blocked_credit", "Blocked credit §17(5)", "itc",
            "rule+classifier", "§17(5)",
            "ITC claimed on blocked categories — motor cars, food/beverage, construction."),
    Pattern("duplicate_itc", "Duplicate ITC", "itc",
            "rule+classifier", "§16 r/w Rule 36",
            "The same supplier + invoice number claimed for ITC more than once."),
    Pattern("timebar_itc", "Time-barred ITC §16(4)", "itc",
            "rule+classifier", "§16(4)",
            "ITC claimed after the 30-Nov-following-FY deadline."),
    Pattern("missing_irn", "ITC on invoice without mandatory IRN", "itc",
            "rule+classifier", "Rule 48(4)",
            "ITC on invoices from e-invoice-mandatory suppliers that carry no IRN."),
    Pattern("supplier_cancelled_itc", "ITC from cancelled/suspended GSTIN", "itc",
            "rule+classifier", "§16(2)(a)/(b)",
            "ITC claimed from a supplier whose registration is cancelled or suspended."),
]

# --- HSN / rate scams (goods side) -----------------------------------------
_HSN = [
    Pattern("hsn_misclassification", "HSN rate misclassification", "hsn",
            "rule+classifier", "§9 r/w §74",
            "Goods billed below the notified GST slab for their HSN (rate arbitrage)."),
    Pattern("hsn_suppression", "HSN suppression on high-value goods", "hsn",
            "rule+classifier", "Rule 46",
            "High-value goods invoiced with no HSN — undocumented, un-rateable movement."),
]

# --- Output-tax scams ------------------------------------------------------
_OUTPUT = [
    Pattern("output_suppression", "Output-tax suppression (GSTR-1 > 3B)", "output",
            "rule+classifier", "§37 / §39",
            "More output tax declared in GSTR-1 than paid in GSTR-3B."),
]

# --- Pure compliance risks (rule-only; listed, not classifier scams) -------
_COMPLIANCE = [
    Pattern("unpaid_180", "Rule 37 — 180-day non-payment", "filing", "rule",
            "Rule 37 r/w §16(2) proviso",
            "ITC taken but the supplier was not paid within 180 days.", trained=False),
    Pattern("exempt_apportionment", "Rule 42/43 apportionment", "filing", "rule",
            "Rule 42/43",
            "Full ITC claimed despite exempt supplies; proportional reversal due.", trained=False),
    Pattern("supplier_nonfiling", "Rule 37A — supplier GSTR-3B not filed", "filing", "rule",
            "Rule 37A",
            "Supplier filed GSTR-1 but not 3B; the (victim) buyer's ITC is at risk.", trained=False),
    Pattern("itc_spike", "ITC spike without turnover growth", "filing", "rule",
            "§16 r/w §74",
            "A sudden ITC jump with flat output tax — a fake-invoice inflow signal.", trained=False),
]

PATTERNS: list[Pattern] = _NETWORK + _ITC + _HSN + _OUTPUT + _COMPLIANCE
BY_KEY = {p.key: p for p in PATTERNS}

# The typologies the classifier is trained to name (everything marked trained).
CLASSIFIER_TYPOLOGIES = [p.key for p in PATTERNS if p.trained]

# Deterministic-rule check_code -> the pattern it evidences.
CHECK_TO_PATTERN = {
    "itc_overclaim": "itc_overclaim",
    "rule_37_180day": "unpaid_180",
    "rule_37a_supplier_nonfiling": "supplier_nonfiling",
    "blocked_itc_17_5": "blocked_credit",
    "gstr1_vs_3b_output": "output_suppression",
    "rule_42_exempt": "exempt_apportionment",
    "section_16_4_timebar": "timebar_itc",
    "duplicate_itc": "duplicate_itc",
    "missing_irn_einvoice": "missing_irn",
    "itc_spike": "itc_spike",
    "supplier_cancelled": "supplier_cancelled_itc",
    "hsn_rate_mismatch": "hsn_misclassification",
    "hsn_missing_on_goods": "hsn_suppression",
    "circular_trading": "carousel",
    "buyer_reported_fake": "bill_trader",
}


def pattern_for(check_code: str, typology: str | None = None) -> dict:
    """Resolve the scam pattern behind an alert. ML alerts carry an explicit
    typology; rules map through CHECK_TO_PATTERN."""
    key = typology or CHECK_TO_PATTERN.get(check_code)
    p = BY_KEY.get(key)
    if p:
        return asdict(p)
    return {"key": key or check_code, "name": (typology or check_code or "unknown"),
            "family": "other", "method": "", "legal_basis": "", "description": "",
            "trained": False}


def as_dicts() -> list[dict]:
    return [asdict(p) for p in PATTERNS]
