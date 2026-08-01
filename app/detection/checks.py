"""The full ITC / GST loophole check suite.

Each check is a pure function that takes a preloaded `Ctx` and returns a list of
`Finding` dicts. The engine writes them to `Alert` rows and aggregates risk.

Findings are grouped by priority so the UI can show one ranked feed:
  critical  — high fraud signal, detectable directly from return data
  medium    — compliance risk, detectable from filing patterns
  pattern   — needs cross-user / longitudinal signals

Every finding is explainable: `details` carries the exact numbers and the
invoice-level breakout behind it.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

from app import models

# ---------------------------------------------------------------------------
# Reference constants
# ---------------------------------------------------------------------------
AS_OF = date(2025, 12, 15)          # "today" for ageing / time-bar maths
INTEREST_RATE = 0.18                # Rule 88B annual interest
E_INVOICE_THRESHOLD = 50_000_000.0  # ₹5 crore turnover -> e-invoice mandatory
ABS_TOL = 1_000.0                   # ignore rounding noise
REL_TOL = 0.05

# §17(5) blocked-credit HSN/SAC prefixes -> reason
BLOCKED_HSN = {
    "8703": "Motor vehicle (car) — §17(5)(a)",
    "9963": "Food, beverage & restaurant — §17(5)(b)",
    "9954": "Works contract / construction — §17(5)(c),(d)",
    "9995": "Club / association membership — §17(5)(b)",
}

# Notified total GST rate (%) by HSN prefix. STARTER SET — replace/extend with
# the official CBIC rate schedule before production. Longest matching prefix
# wins. Used to catch goods billed *below* their notified slab (misclassification
# to a lower rate is a common evasion route).
HSN_RATE = {
    "2402": 28.0, "2403": 28.0,   # tobacco / cigarettes
    "8703": 28.0,                  # motor cars
    "8517": 18.0,                  # phones
    "8471": 18.0,                  # computers
    "6403": 18.0,                  # footwear
    "9403": 18.0,                  # furniture
    "3004": 12.0,                  # medicaments
    "1701": 5.0,                   # sugar
}
# Only flag a rate shortfall this much below the notified rate (absolute % pts).
HSN_RATE_TOL = 2.0
# Goods invoices at/above this taxable value must carry an HSN ("paperless" gap).
HSN_REQUIRED_VALUE = 50_000.0


def _expected_hsn_rate(hsn: str) -> float | None:
    """Longest-prefix lookup of the notified rate for an HSN, or None if unknown."""
    best = None
    for prefix, rate in HSN_RATE.items():
        if hsn.startswith(prefix) and (best is None or len(prefix) > best[0]):
            best = (len(prefix), rate)
    return best[1] if best else None

Finding = dict


@dataclass
class Ctx:
    taxpayers: dict[int, models.Taxpayer]
    invoices: list[models.Invoice]
    returns: list[models.GSTReturn]
    gstin: dict[int, str] = field(default_factory=dict)

    @classmethod
    def load(cls, db) -> "Ctx":
        taxpayers = {t.id: t for t in db.query(models.Taxpayer).all()}
        return cls(
            taxpayers=taxpayers,
            invoices=db.query(models.Invoice).all(),
            returns=db.query(models.GSTReturn).all(),
            gstin={tid: t.gstin for tid, t in taxpayers.items()},
        )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _period(d: date | None) -> str:
    return d.strftime("%Y-%m") if d else ""


def _sev_score(severity: str) -> float:
    return {"high": 85.0, "medium": 60.0, "low": 35.0}[severity]


def _inv_row(inv: models.Invoice, ctx: Ctx, extra: dict | None = None) -> dict:
    row = {
        "invoice_no": inv.invoice_no,
        "invoice_date": inv.invoice_date.isoformat() if inv.invoice_date else None,
        "supplier_gstin": ctx.gstin.get(inv.supplier_id, "?"),
        "supplier_name": ctx.taxpayers[inv.supplier_id].legal_name if inv.supplier_id in ctx.taxpayers else "?",
        "taxable_value": round(inv.taxable_value, 2),
        "tax_amount": round(inv.tax_amount, 2),
        "hsn_code": inv.hsn_code,
    }
    if extra:
        row.update(extra)
    return row


def _finding(check_code, priority, alert_type, severity, title, description,
             taxpayer_id, amount, details) -> Finding:
    return {
        "check_code": check_code,
        "priority": priority,
        "alert_type": alert_type,
        "severity": severity,
        "title": title,
        "description": description,
        "taxpayer_id": taxpayer_id,
        "score": _sev_score(severity),
        "amount_at_risk": round(amount, 2),
        "details": details,
    }


def _fy_nov30_deadline(d: date) -> date:
    """§16(4) deadline: 30 Nov of the FY *following* the invoice's FY."""
    fy_start = d.year if d.month >= 4 else d.year - 1
    return date(fy_start + 1, 11, 30)


# ---------------------------------------------------------------------------
# CRITICAL checks
# ---------------------------------------------------------------------------
def itc_overclaim(ctx: Ctx) -> list[Finding]:
    """1. ITC claimed in GSTR-3B exceeds GSTR-2B eligible amount."""
    out = []
    # index buyer purchases per period for the invoice-level breakout
    purchases: dict[tuple[int, str], list[models.Invoice]] = defaultdict(list)
    for inv in ctx.invoices:
        if inv.itc_claimed:
            purchases[(inv.recipient_id, _period(inv.invoice_date))].append(inv)

    for r in ctx.returns:
        gap = r.gstr3b_itc_claimed - r.gstr2b_itc_available
        if gap <= ABS_TOL or gap <= REL_TOL * max(r.gstr2b_itc_available, 1):
            continue
        t = ctx.taxpayers.get(r.taxpayer_id)
        sev = "high" if gap > 200_000 else "medium"
        invs = [_inv_row(i, ctx) for i in purchases.get((r.taxpayer_id, r.period), [])]
        out.append(_finding(
            "itc_overclaim", "critical", "ITC Overclaim", sev,
            f"ITC overclaim in {r.period} — DRC-01C risk",
            f"{t.gstin if t else r.taxpayer_id} claimed ₹{r.gstr3b_itc_claimed:,.0f} ITC vs "
            f"₹{r.gstr2b_itc_available:,.0f} available in 2B (excess ₹{gap:,.0f}).",
            r.taxpayer_id, gap,
            {"period": r.period, "itc_claimed_3b": round(r.gstr3b_itc_claimed, 2),
             "itc_available_2b": round(r.gstr2b_itc_available, 2), "excess": round(gap, 2),
             "invoices": invs, "note": "Excess ITC over 2B auto-triggers a DRC-01C notice."},
        ))
    return out


def rule_37_180day(ctx: Ctx) -> list[Finding]:
    """2. Payment to supplier not made within 180 days -> ITC reversal + interest."""
    by_buyer: dict[int, list[dict]] = defaultdict(list)
    for inv in ctx.invoices:
        if not inv.itc_claimed or inv.is_paid or not inv.invoice_date:
            continue
        days = (AS_OF - inv.invoice_date).days
        if days < 150:
            continue
        overdue = max(days - 180, 0)
        interest = inv.tax_amount * INTEREST_RATE * overdue / 365 if overdue else 0.0
        by_buyer[inv.recipient_id].append(_inv_row(inv, ctx, {
            "days_outstanding": days,
            "status": "reversal_due" if days >= 180 else "approaching",
            "interest_88b": round(interest, 2),
        }))

    out = []
    for buyer_id, rows in by_buyer.items():
        red = [r for r in rows if r["status"] == "reversal_due"]
        t = ctx.taxpayers.get(buyer_id)
        reversal_tax = sum(r["tax_amount"] for r in red)
        interest = sum(r["interest_88b"] for r in red)
        amount = reversal_tax + interest
        sev = "high" if red else "medium"
        title = ("Rule 37 — 180-day payment breach" if red
                 else "Rule 37 — payments approaching 180 days")
        desc = (f"{t.gstin if t else buyer_id}: {len(red)} invoice(s) unpaid past 180 days — "
                f"₹{reversal_tax:,.0f} ITC to reverse + ₹{interest:,.0f} interest (Rule 88B)."
                if red else
                f"{t.gstin if t else buyer_id}: {len(rows)} invoice(s) nearing the 180-day limit.")
        out.append(_finding(
            "rule_37_180day", "critical", "Rule 37 (180-day)", sev, title, desc,
            buyer_id, amount,
            {"reversal_tax": round(reversal_tax, 2), "interest_88b": round(interest, 2),
             "invoices": sorted(rows, key=lambda r: -r["days_outstanding"])},
        ))
    return out


def rule_37a_supplier_nonfiling(ctx: Ctx) -> list[Finding]:
    """3. Supplier filed GSTR-1 but not GSTR-3B for the period -> buyer must reverse."""
    # (supplier_id, period) where 3B was NOT filed
    non_filed: set[tuple[int, str]] = {
        (r.taxpayer_id, r.period) for r in ctx.returns if not r.gstr3b_filed
    }
    by_buyer: dict[int, list[dict]] = defaultdict(list)
    for inv in ctx.invoices:
        if not inv.itc_claimed:
            continue
        key = (inv.supplier_id, _period(inv.invoice_date))
        if key in non_filed:
            by_buyer[inv.recipient_id].append(_inv_row(inv, ctx, {
                "period": _period(inv.invoice_date),
                "supplier_3b_status": "not filed",
            }))

    out = []
    for buyer_id, rows in by_buyer.items():
        t = ctx.taxpayers.get(buyer_id)
        at_risk = sum(r["tax_amount"] for r in rows)
        suppliers = sorted({r["supplier_gstin"] for r in rows})
        out.append(_finding(
            "rule_37a_supplier_nonfiling", "critical", "Rule 37A", "high",
            "Rule 37A — supplier GSTR-3B not filed",
            f"{t.gstin if t else buyer_id}: {len(suppliers)} supplier(s) did not file GSTR-3B — "
            f"₹{at_risk:,.0f} ITC at risk. Reversal deadline 30 Nov following the FY.",
            buyer_id, at_risk,
            {"suppliers": suppliers, "itc_at_risk": round(at_risk, 2), "invoices": rows},
        ))
    return out


def blocked_itc_17_5(ctx: Ctx) -> list[Finding]:
    """4. ITC claimed on §17(5) blocked-credit categories (cars, food, construction…)."""
    by_buyer: dict[int, list[dict]] = defaultdict(list)
    for inv in ctx.invoices:
        if not inv.itc_claimed or not inv.hsn_code:
            continue
        for prefix, reason in BLOCKED_HSN.items():
            if inv.hsn_code.startswith(prefix):
                by_buyer[inv.recipient_id].append(_inv_row(inv, ctx, {"reason": reason}))
                break

    out = []
    for buyer_id, rows in by_buyer.items():
        t = ctx.taxpayers.get(buyer_id)
        amount = sum(r["tax_amount"] for r in rows)
        out.append(_finding(
            "blocked_itc_17_5", "critical", "Blocked ITC §17(5)", "high",
            "Wrongful ITC on §17(5) blocked credit",
            f"{t.gstin if t else buyer_id}: {len(rows)} invoice(s) claim ITC on blocked "
            f"categories — ₹{amount:,.0f} wrongful ITC.",
            buyer_id, amount,
            {"wrongful_itc": round(amount, 2), "invoices": rows},
        ))
    return out


def gstr1_vs_3b_output(ctx: Ctx) -> list[Finding]:
    """5. GSTR-1 outward tax exceeds GSTR-3B tax paid -> underreported / unpaid output."""
    out = []
    for r in ctx.returns:
        gap = r.gstr1_output_tax - r.gstr3b_output_tax
        if gap <= ABS_TOL or gap <= REL_TOL * max(r.gstr1_output_tax, 1):
            continue
        t = ctx.taxpayers.get(r.taxpayer_id)
        sev = "high" if gap > 200_000 else "medium"
        out.append(_finding(
            "gstr1_vs_3b_output", "critical", "Output Tax Shortfall", sev,
            f"GSTR-1 vs 3B output-tax shortfall — {r.period}",
            f"{t.gstin if t else r.taxpayer_id} declared ₹{r.gstr1_output_tax:,.0f} in GSTR-1 but "
            f"paid ₹{r.gstr3b_output_tax:,.0f} in 3B (short ₹{gap:,.0f}). Exposes buyers to Rule 37A.",
            r.taxpayer_id, gap,
            {"period": r.period, "gstr1": round(r.gstr1_output_tax, 2),
             "gstr3b": round(r.gstr3b_output_tax, 2), "shortfall": round(gap, 2)},
        ))
    return out


# ---------------------------------------------------------------------------
# MEDIUM checks
# ---------------------------------------------------------------------------
def rule_42_exempt(ctx: Ctx) -> list[Finding]:
    """6. Full ITC claimed despite exempt supplies -> proportional reversal (Rule 42/43)."""
    itc_by_tp: dict[int, float] = defaultdict(float)
    for r in ctx.returns:
        itc_by_tp[r.taxpayer_id] += r.gstr3b_itc_claimed

    out = []
    for tid, t in ctx.taxpayers.items():
        ratio = t.exempt_turnover_ratio or 0.0
        total_itc = itc_by_tp.get(tid, 0.0)
        if ratio <= 0.01 or total_itc <= ABS_TOL:
            continue
        reversal = total_itc * ratio
        if reversal <= ABS_TOL:
            continue
        out.append(_finding(
            "rule_42_exempt", "medium", "Rule 42/43 Apportionment", "medium",
            "ITC not apportioned for exempt supplies",
            f"{t.gstin}: {ratio*100:.0f}% of turnover is exempt but full ITC of "
            f"₹{total_itc:,.0f} claimed — ₹{reversal:,.0f} proportional reversal due.",
            tid, reversal,
            {"exempt_ratio": round(ratio, 3), "total_itc": round(total_itc, 2),
             "reversal_due": round(reversal, 2)},
        ))
    return out


def section_16_4_timebar(ctx: Ctx) -> list[Finding]:
    """7. ITC claimed after the §16(4) time bar (30 Nov of following FY)."""
    by_buyer: dict[int, list[dict]] = defaultdict(list)
    for inv in ctx.invoices:
        if not inv.itc_claimed or not inv.itc_claim_date or not inv.invoice_date:
            continue
        deadline = _fy_nov30_deadline(inv.invoice_date)
        if inv.itc_claim_date > deadline:
            by_buyer[inv.recipient_id].append(_inv_row(inv, ctx, {
                "claim_date": inv.itc_claim_date.isoformat(),
                "deadline": deadline.isoformat(),
            }))

    out = []
    for buyer_id, rows in by_buyer.items():
        t = ctx.taxpayers.get(buyer_id)
        amount = sum(r["tax_amount"] for r in rows)
        out.append(_finding(
            "section_16_4_timebar", "medium", "§16(4) Time Bar", "medium",
            "Time-barred ITC claimed",
            f"{t.gstin if t else buyer_id}: {len(rows)} invoice(s) claimed after the §16(4) "
            f"deadline — ₹{amount:,.0f} time-barred ITC.",
            buyer_id, amount,
            {"time_barred_itc": round(amount, 2), "invoices": rows},
        ))
    return out


def duplicate_itc(ctx: Ctx) -> list[Finding]:
    """8. Same invoice (supplier + invoice no) claimed for ITC more than once."""
    groups: dict[int, dict[tuple[int, str], list[models.Invoice]]] = defaultdict(lambda: defaultdict(list))
    for inv in ctx.invoices:
        if inv.itc_claimed:
            groups[inv.recipient_id][(inv.supplier_id, inv.invoice_no)].append(inv)

    out = []
    for buyer_id, bykey in groups.items():
        dup_rows, extra_amount = [], 0.0
        for (_sup, _no), invs in bykey.items():
            if len(invs) > 1:
                extra_amount += sum(i.tax_amount for i in invs[1:])
                for i in invs:
                    dup_rows.append(_inv_row(i, ctx, {"copies": len(invs)}))
        if not dup_rows:
            continue
        t = ctx.taxpayers.get(buyer_id)
        out.append(_finding(
            "duplicate_itc", "medium", "Duplicate ITC", "medium",
            "Duplicate ITC claim on same invoice",
            f"{t.gstin if t else buyer_id}: duplicate ITC entries detected — "
            f"₹{extra_amount:,.0f} double-counted credit.",
            buyer_id, extra_amount,
            {"double_counted_itc": round(extra_amount, 2), "invoices": dup_rows},
        ))
    return out


def missing_irn_einvoice(ctx: Ctx) -> list[Finding]:
    """9. ITC claimed on invoices lacking an IRN from e-invoice-mandatory suppliers."""
    by_buyer: dict[int, list[dict]] = defaultdict(list)
    for inv in ctx.invoices:
        if not inv.itc_claimed:
            continue
        sup = ctx.taxpayers.get(inv.supplier_id)
        if sup and (sup.annual_turnover or 0) > E_INVOICE_THRESHOLD and not inv.irn:
            by_buyer[inv.recipient_id].append(_inv_row(inv, ctx, {
                "supplier_turnover": round(sup.annual_turnover, 2), "irn": None,
            }))

    out = []
    for buyer_id, rows in by_buyer.items():
        t = ctx.taxpayers.get(buyer_id)
        amount = sum(r["tax_amount"] for r in rows)
        out.append(_finding(
            "missing_irn_einvoice", "medium", "Missing e-Invoice IRN", "medium",
            "ITC on invoice without mandatory IRN",
            f"{t.gstin if t else buyer_id}: {len(rows)} invoice(s) from e-invoice-mandatory "
            f"suppliers lack an IRN — ₹{amount:,.0f} ITC at risk.",
            buyer_id, amount,
            {"itc_at_risk": round(amount, 2), "invoices": rows},
        ))
    return out


# ---------------------------------------------------------------------------
# PATTERN checks
# ---------------------------------------------------------------------------
def itc_spike(ctx: Ctx) -> list[Finding]:
    """10. Sudden ITC jump with no matching turnover growth."""
    per_tp: dict[int, dict[str, models.GSTReturn]] = defaultdict(dict)
    for r in ctx.returns:
        per_tp[r.taxpayer_id][r.period] = r

    out = []
    for tid, byperiod in per_tp.items():
        periods = sorted(byperiod)
        for prev, cur in zip(periods, periods[1:]):
            a, b = byperiod[prev], byperiod[cur]
            if a.gstr3b_itc_claimed <= ABS_TOL:
                continue
            itc_growth = (b.gstr3b_itc_claimed - a.gstr3b_itc_claimed) / a.gstr3b_itc_claimed
            out_growth = ((b.gstr3b_output_tax - a.gstr3b_output_tax) /
                          a.gstr3b_output_tax) if a.gstr3b_output_tax > ABS_TOL else 0.0
            if itc_growth > 0.40 and out_growth < 0.10:
                t = ctx.taxpayers.get(tid)
                out.append(_finding(
                    "itc_spike", "pattern", "ITC Spike", "medium",
                    "ITC spike without turnover growth",
                    f"{t.gstin if t else tid}: ITC rose {itc_growth*100:.0f}% ({prev}→{cur}) "
                    f"while output tax moved {out_growth*100:.0f}%. Possible fake-invoice inflow.",
                    tid, b.gstr3b_itc_claimed - a.gstr3b_itc_claimed,
                    {"from": prev, "to": cur, "itc_growth_pct": round(itc_growth * 100, 1),
                     "output_growth_pct": round(out_growth * 100, 1),
                     "itc_prev": round(a.gstr3b_itc_claimed, 2),
                     "itc_now": round(b.gstr3b_itc_claimed, 2)},
                ))
    return out


def supplier_cancelled(ctx: Ctx) -> list[Finding]:
    """12. ITC claimed from a supplier whose GSTIN is cancelled/suspended."""
    by_buyer: dict[int, list[dict]] = defaultdict(list)
    for inv in ctx.invoices:
        if not inv.itc_claimed:
            continue
        sup = ctx.taxpayers.get(inv.supplier_id)
        if sup and sup.gstin_status in ("cancelled", "suspended"):
            by_buyer[inv.recipient_id].append(_inv_row(inv, ctx, {
                "supplier_status": sup.gstin_status,
                "cancellation_date": sup.cancellation_date.isoformat() if sup.cancellation_date else None,
            }))

    out = []
    for buyer_id, rows in by_buyer.items():
        t = ctx.taxpayers.get(buyer_id)
        amount = sum(r["tax_amount"] for r in rows)
        out.append(_finding(
            "supplier_cancelled", "pattern", "Cancelled Supplier", "high",
            "ITC from cancelled/suspended GSTIN",
            f"{t.gstin if t else buyer_id}: ITC claimed from cancelled/suspended supplier(s) — "
            f"₹{amount:,.0f} at serious risk (possible shell entity).",
            buyer_id, amount,
            {"itc_at_risk": round(amount, 2), "invoices": rows},
        ))
    return out


# ---------------------------------------------------------------------------
# HSN checks (goods-side)
# ---------------------------------------------------------------------------
def hsn_rate_mismatch(ctx: Ctx) -> list[Finding]:
    """13. Goods billed below the notified GST rate for their HSN — misclassification.

    The supplier sets the rate on the invoice, so this is attributed to the
    supplier. Implied rate = tax_amount / taxable_value; if it falls materially
    below the HSN's notified slab, the difference is under-collected output tax.
    """
    by_supplier: dict[int, list[dict]] = defaultdict(list)
    for inv in ctx.invoices:
        if not inv.hsn_code or (inv.taxable_value or 0) <= 0:
            continue
        expected = _expected_hsn_rate(inv.hsn_code)
        if expected is None:
            continue
        implied = inv.tax_amount / inv.taxable_value * 100.0
        if implied >= expected - HSN_RATE_TOL:
            continue
        shortfall = inv.taxable_value * (expected - implied) / 100.0
        by_supplier[inv.supplier_id].append(_inv_row(inv, ctx, {
            "expected_rate": expected,
            "implied_rate": round(implied, 1),
            "tax_shortfall": round(shortfall, 2),
        }))

    out = []
    for sup_id, rows in by_supplier.items():
        t = ctx.taxpayers.get(sup_id)
        amount = sum(r["tax_shortfall"] for r in rows)
        sev = "high" if amount > 200_000 else "medium"
        out.append(_finding(
            "hsn_rate_mismatch", "critical", "HSN Rate Mismatch", sev,
            "Goods billed below notified HSN rate",
            f"{t.gstin if t else sup_id}: {len(rows)} invoice(s) charged GST below the "
            f"notified HSN slab — ₹{amount:,.0f} under-collected output tax (possible "
            f"misclassification to a lower rate).",
            sup_id, amount,
            {"tax_shortfall": round(amount, 2), "invoices": rows},
        ))
    return out


def hsn_missing_on_goods(ctx: Ctx) -> list[Finding]:
    """14. High-value goods invoice with no HSN — the 'paperless goods' gap.

    Without an HSN the line can't be classified, rate-checked, or matched to an
    e-way bill, so undocumented goods movement hides here.
    """
    by_supplier: dict[int, list[dict]] = defaultdict(list)
    for inv in ctx.invoices:
        if (inv.taxable_value or 0) < HSN_REQUIRED_VALUE:
            continue
        if inv.hsn_code and inv.hsn_code.strip():
            continue
        by_supplier[inv.supplier_id].append(_inv_row(inv, ctx, {"hsn_code": None}))

    out = []
    for sup_id, rows in by_supplier.items():
        t = ctx.taxpayers.get(sup_id)
        amount = sum(r["taxable_value"] for r in rows)
        out.append(_finding(
            "hsn_missing_on_goods", "medium", "Missing HSN", "medium",
            "High-value goods invoice without HSN",
            f"{t.gstin if t else sup_id}: {len(rows)} invoice(s) ≥ ₹{HSN_REQUIRED_VALUE:,.0f} "
            f"carry no HSN — ₹{amount:,.0f} of unclassifiable ('paperless') supply.",
            sup_id, amount,
            {"unclassified_value": round(amount, 2), "invoices": rows},
        ))
    return out


# Ordered registry — engine iterates this.
ALL_CHECKS = [
    itc_overclaim,
    rule_37_180day,
    rule_37a_supplier_nonfiling,
    blocked_itc_17_5,
    gstr1_vs_3b_output,
    rule_42_exempt,
    section_16_4_timebar,
    duplicate_itc,
    missing_irn_einvoice,
    itc_spike,
    supplier_cancelled,
    hsn_rate_mismatch,
    hsn_missing_on_goods,
]
