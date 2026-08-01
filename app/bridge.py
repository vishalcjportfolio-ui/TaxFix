"""Buyer-side bridge: TaxFix user app -> enforcement.

Pulls buyer-confirmed fake-invoice signals from the user app and materializes
them as `Alert` rows (check_code "buyer_reported_fake"). Those alerts then flow
through the normal agent loop into Investigations — so a taxpayer tapping
"No, I didn't receive these goods" becomes an enforcement case end-to-end.

Stdlib only (urllib) to avoid a new dependency. Failures are swallowed so an
offline user app never breaks the scheduler.
"""
from __future__ import annotations

import json
import urllib.request

from sqlalchemy.orm import Session

from app import models
from app.config import settings

CHECK_CODE = "buyer_reported_fake"


def _fetch_signals() -> list[dict]:
    base = (settings.user_app_base_url or "").rstrip("/")
    if not base:
        return []
    url = f"{base}/fraud-signals"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("signals", [])


def sync_buyer_signals(db: Session) -> dict:
    """Upsert buyer fraud-signals into Alerts. Idempotent on (check_code, title)."""
    try:
        signals = _fetch_signals()
    except Exception as e:
        return {"pulled": 0, "created": 0, "error": str(e)}

    # Index existing buyer alerts by title for idempotent upsert.
    existing = {
        a.title: a
        for a in db.query(models.Alert).filter(models.Alert.check_code == CHECK_CODE).all()
    }
    # Resolve supplier GSTIN -> taxpayer where possible (attribution).
    tp_by_gstin = {t.gstin: t.id for t in db.query(models.Taxpayer).all()}

    created = 0
    for s in signals:
        inv_no = s.get("invoice_number") or "?"
        supplier = s.get("supplier_name") or "UNKNOWN"
        gstin = s.get("supplier_gstin")
        tax = float(s.get("tax_amount") or 0)
        total = float(s.get("total_amount") or 0)
        title = f"Buyer-reported fake invoice {inv_no} — {supplier}"

        a = existing.get(title)
        if a is None:
            a = models.Alert(check_code=CHECK_CODE, title=title, status="open")
            db.add(a)
            existing[title] = a
            created += 1

        a.priority = "critical"
        a.alert_type = "Buyer-Reported Fake Invoice"
        a.severity = "high"
        a.taxpayer_id = tp_by_gstin.get(gstin)
        a.score = 90.0
        a.amount_at_risk = tax or total
        a.description = (
            f"Buyer confirmed goods were NOT received against invoice {inv_no} "
            f"from {supplier} ({gstin}). Supplier-reported supply with no real "
            f"movement — direct fake-ITC indicator."
        )
        a.details = json.dumps({
            "source": "taxfix_user_app",
            "supplier_gstin": gstin,
            "supplier_name": supplier,
            "invoice_number": inv_no,
            "invoice_date": s.get("invoice_date"),
            "tax_amount": tax,
            "total_amount": total,
            "signal": "buyer_confirmed_not_received",
        })

    db.commit()
    return {"pulled": len(signals), "created": created}
