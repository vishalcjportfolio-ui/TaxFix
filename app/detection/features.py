"""Entity + ego-graph features shared by the classifier and the anomaly detector.

Every feature is derived only from Taxpayer / Invoice / GSTReturn — the same data
the deterministic rules see. The vector has two halves:

  * graph / behavioural  — degree, value symmetry, reciprocity, velocity, age;
    these separate the network typologies (carousel, layering, fan-in, ...).
  * scam-signal aggregates — per-entity summaries of each single-entity scam's
    trigger (blocked-HSN share, duplicate count, time-bar share, rate shortfall,
    ...). These let the ONE unified classifier also name the ITC / HSN / output
    scams the rules cite. They mirror rule triggers on purpose — the rules remain
    the legal evidence; the model gives a single scam label and a substrate the
    anomaly→learn loop extends.

Nothing here reads a ground-truth label.
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

from app import models
from app.detection.checks import (
    AS_OF, BLOCKED_HSN, E_INVOICE_THRESHOLD, HSN_REQUIRED_VALUE,
    _expected_hsn_rate, _fy_nov30_deadline,
)

_GRAPH = [
    "age_days", "recent_reg", "out_degree", "in_degree", "n_inv_out", "n_inv_in",
    "total_out", "total_in", "passthrough_ratio", "max_reciprocity",
    "turnover_velocity", "mean_edge_out", "itc_output_ratio", "overclaim_gap",
    "filing_gap", "unique_hsn", "counterparty_young_share",
]
_SCAM = [
    "blocked_hsn_share", "dup_invoice_share", "timebar_share", "unpaid_180_share",
    "missing_irn_share", "cancelled_supplier_share", "hsn_rate_shortfall_ratio",
    "hsn_missing_share", "output_shortfall_ratio", "exempt_ratio", "itc_spike_flag",
]
FEATURE_COLUMNS = _GRAPH + _SCAM


def _age_days(t: models.Taxpayer) -> int:
    if not t.registration_date:
        return 3650
    return max((AS_OF - t.registration_date).days, 1)


def entity_features(db) -> pd.DataFrame:
    taxpayers = {t.id: t for t in db.query(models.Taxpayer).all()}
    invoices = db.query(models.Invoice).all()
    returns = db.query(models.GSTReturn).all()

    young = {tid: (_age_days(t) < 365) for tid, t in taxpayers.items()}

    out_val = defaultdict(float); in_val = defaultdict(float)
    out_cnt = defaultdict(int); in_cnt = defaultdict(int)
    out_partners = defaultdict(set); in_partners = defaultdict(set)
    edge_val = defaultdict(float)
    hsns = defaultdict(set)
    # received-side scam accumulators (buyer commits/absorbs)
    recv_val = defaultdict(float)
    blocked_recv = defaultdict(float)
    dup_seen = defaultdict(lambda: defaultdict(int))   # buyer -> (sup,no) -> count
    timebar_cnt = defaultdict(int)
    unpaid180_val = defaultdict(float)
    missing_irn_val = defaultdict(float)
    cancelled_val = defaultdict(float)
    # sent-side scam accumulators (supplier commits)
    sent_val = defaultdict(float)
    hsn_shortfall_val = defaultdict(float)
    hsn_missing_val = defaultdict(float)

    for inv in invoices:
        s, r = inv.supplier_id, inv.recipient_id
        if s is None or r is None:
            continue
        v = inv.taxable_value or 0.0
        out_val[s] += v; in_val[r] += v
        out_cnt[s] += 1; in_cnt[r] += 1
        out_partners[s].add(r); in_partners[r].add(s)
        edge_val[(s, r)] += v
        if inv.hsn_code:
            hsns[s].add(inv.hsn_code); hsns[r].add(inv.hsn_code)

        # --- received side (buyer = r) ---
        recv_val[r] += v
        if inv.hsn_code and any(inv.hsn_code.startswith(p) for p in BLOCKED_HSN):
            blocked_recv[r] += v
        if inv.itc_claimed:
            dup_seen[r][(s, inv.invoice_no)] += 1
        if inv.itc_claimed and inv.itc_claim_date and inv.invoice_date:
            if inv.itc_claim_date > _fy_nov30_deadline(inv.invoice_date):
                timebar_cnt[r] += 1
        if inv.itc_claimed and not inv.is_paid and inv.invoice_date:
            if (AS_OF - inv.invoice_date).days >= 180:
                unpaid180_val[r] += v
        sup = taxpayers.get(s)
        if inv.itc_claimed and sup and (sup.annual_turnover or 0) > E_INVOICE_THRESHOLD and not inv.irn:
            missing_irn_val[r] += v
        if inv.itc_claimed and sup and sup.gstin_status in ("cancelled", "suspended"):
            cancelled_val[r] += v

        # --- sent side (supplier = s) ---
        sent_val[s] += v
        if inv.hsn_code and v > 0:
            exp = _expected_hsn_rate(inv.hsn_code)
            if exp is not None:
                implied = inv.tax_amount / v * 100.0
                if implied < exp:
                    hsn_shortfall_val[s] += v * (exp - implied) / 100.0
        if v >= HSN_REQUIRED_VALUE and not (inv.hsn_code and inv.hsn_code.strip()):
            hsn_missing_val[s] += v

    # returns-derived
    ret_itc = defaultdict(float); ret_out = defaultdict(float)
    overclaim = defaultdict(float); filing_gap = defaultdict(int)
    gstr1_sum = defaultdict(float); out_shortfall = defaultdict(float)
    per_period = defaultdict(dict)
    for r in returns:
        ret_itc[r.taxpayer_id] += r.gstr3b_itc_claimed or 0.0
        ret_out[r.taxpayer_id] += r.gstr3b_output_tax or 0.0
        overclaim[r.taxpayer_id] += max((r.gstr3b_itc_claimed or 0.0) - (r.gstr2b_itc_available or 0.0), 0.0)
        if not r.gstr3b_filed:
            filing_gap[r.taxpayer_id] += 1
        gstr1_sum[r.taxpayer_id] += r.gstr1_output_tax or 0.0
        out_shortfall[r.taxpayer_id] += max((r.gstr1_output_tax or 0.0) - (r.gstr3b_output_tax or 0.0), 0.0)
        per_period[r.taxpayer_id][r.period] = r

    def _spike(tid) -> float:
        byp = per_period.get(tid, {})
        periods = sorted(byp)
        for a, b in zip(periods, periods[1:]):
            pa, pb = byp[a], byp[b]
            if (pa.gstr3b_itc_claimed or 0) <= 1000:
                continue
            ig = ((pb.gstr3b_itc_claimed or 0) - (pa.gstr3b_itc_claimed or 0)) / pa.gstr3b_itc_claimed
            og = (((pb.gstr3b_output_tax or 0) - (pa.gstr3b_output_tax or 0)) / pa.gstr3b_output_tax
                  if (pa.gstr3b_output_tax or 0) > 1000 else 0.0)
            if ig > 0.40 and og < 0.10:
                return 1.0
        return 0.0

    rows = {}
    for tid, t in taxpayers.items():
        tot_out = out_val[tid]; tot_in = in_val[tid]
        hi, lo = max(tot_out, tot_in), min(tot_out, tot_in)
        passthrough = (lo / hi) if hi > 0 else 0.0
        max_recip = 0.0
        for r_ in out_partners[tid]:
            a = edge_val.get((tid, r_), 0.0); b = edge_val.get((r_, tid), 0.0)
            if a > 0 and b > 0:
                max_recip = max(max_recip, min(a, b) / max(a, b))
        partners = out_partners[tid] | in_partners[tid]
        young_share = (sum(1 for p in partners if young.get(p)) / len(partners)) if partners else 0.0
        age = _age_days(t)
        rv = recv_val[tid] or 1.0
        sv = sent_val[tid] or 1.0
        dup_extra = sum(c - 1 for c in dup_seen[tid].values() if c > 1)

        rows[t.gstin] = {
            "age_days": age,
            "recent_reg": 1.0 if age < 365 else 0.0,
            "out_degree": len(out_partners[tid]),
            "in_degree": len(in_partners[tid]),
            "n_inv_out": out_cnt[tid],
            "n_inv_in": in_cnt[tid],
            "total_out": tot_out,
            "total_in": tot_in,
            "passthrough_ratio": passthrough,
            "max_reciprocity": max_recip,
            "turnover_velocity": tot_out / age,
            "mean_edge_out": (tot_out / len(out_partners[tid])) if out_partners[tid] else 0.0,
            "itc_output_ratio": (ret_itc[tid] / ret_out[tid]) if ret_out[tid] > 0 else 0.0,
            "overclaim_gap": overclaim[tid],
            "filing_gap": filing_gap[tid],
            "unique_hsn": len(hsns[tid]),
            "counterparty_young_share": young_share,
            # scam-signal aggregates
            "blocked_hsn_share": blocked_recv[tid] / rv,
            "dup_invoice_share": dup_extra / max(in_cnt[tid], 1),
            "timebar_share": timebar_cnt[tid] / max(in_cnt[tid], 1),
            "unpaid_180_share": unpaid180_val[tid] / rv,
            "missing_irn_share": missing_irn_val[tid] / rv,
            "cancelled_supplier_share": cancelled_val[tid] / rv,
            "hsn_rate_shortfall_ratio": hsn_shortfall_val[tid] / sv,
            "hsn_missing_share": hsn_missing_val[tid] / sv,
            "output_shortfall_ratio": (out_shortfall[tid] / gstr1_sum[tid]) if gstr1_sum[tid] > 0 else 0.0,
            "exempt_ratio": t.exempt_turnover_ratio or 0.0,
            "itc_spike_flag": _spike(tid),
        }

    df = pd.DataFrame.from_dict(rows, orient="index")
    return df[FEATURE_COLUMNS]
