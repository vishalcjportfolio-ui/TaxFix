"""ITC mismatch detection.

Two independent reconciliations per taxpayer per period:

1. ITC mismatch: GSTR-3B ITC *claimed* vs GSTR-2B ITC *available*.
   Claiming materially more than what suppliers reported is the classic
   fake-ITC signal.
2. Output-tax mismatch: GSTR-1 outward tax vs GSTR-3B outward tax.
   A gap means liability declared in one return but not paid in the other.
"""
from __future__ import annotations

# Ignore rounding noise below this rupee amount.
ABS_TOLERANCE = 1_000.0
# Relative gap above this fraction is treated as material.
REL_TOLERANCE = 0.05


def _severity(gap: float, base: float) -> str:
    rel = gap / base if base else 1.0
    if gap > 500_000 or rel > 0.25:
        return "high"
    if gap > 50_000 or rel > 0.10:
        return "medium"
    return "low"


def reconcile(returns) -> list[dict]:
    """returns: iterable of GSTReturn rows. Yields one finding per mismatch."""
    findings: list[dict] = []

    for r in returns:
        # 1. ITC claimed vs available
        itc_gap = r.gstr3b_itc_claimed - r.gstr2b_itc_available
        if itc_gap > ABS_TOLERANCE and itc_gap > REL_TOLERANCE * max(r.gstr2b_itc_available, 1):
            findings.append(
                {
                    "taxpayer_id": r.taxpayer_id,
                    "period": r.period,
                    "kind": "excess_itc_claimed",
                    "claimed": round(r.gstr3b_itc_claimed, 2),
                    "available": round(r.gstr2b_itc_available, 2),
                    "gap": round(itc_gap, 2),
                    "severity": _severity(itc_gap, r.gstr2b_itc_available),
                }
            )

        # 2. Output tax GSTR-1 vs GSTR-3B
        out_gap = abs(r.gstr1_output_tax - r.gstr3b_output_tax)
        if out_gap > ABS_TOLERANCE and out_gap > REL_TOLERANCE * max(r.gstr1_output_tax, 1):
            findings.append(
                {
                    "taxpayer_id": r.taxpayer_id,
                    "period": r.period,
                    "kind": "output_tax_mismatch",
                    "gstr1": round(r.gstr1_output_tax, 2),
                    "gstr3b": round(r.gstr3b_output_tax, 2),
                    "gap": round(out_gap, 2),
                    "severity": _severity(out_gap, r.gstr1_output_tax),
                }
            )

    return findings
