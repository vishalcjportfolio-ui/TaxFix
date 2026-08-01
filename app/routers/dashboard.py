from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from app import models, schemas
from app.database import get_db
from app.detection.engine import run_all

router = APIRouter(prefix="/api", tags=["dashboard"])

_A = models.Alert


@router.get("/dashboard", response_model=schemas.DashboardStats)
def dashboard(db: Session = Depends(get_db)):
    total_taxpayers = db.query(func.count(models.Taxpayer.id)).scalar()
    flagged = db.query(func.count(models.Taxpayer.id)).filter(models.Taxpayer.is_flagged).scalar()
    total_invoices = db.query(func.count(models.Invoice.id)).scalar()
    total_alerts = db.query(func.count(_A.id)).scalar()
    open_alerts = db.query(func.count(_A.id)).filter(_A.status == "open").scalar()

    # Aggregate in SQL instead of loading every alert row into Python.
    _amt = func.coalesce(func.sum(_A.amount_at_risk), 0.0)
    type_rows = db.query(_A.alert_type, func.count(_A.id), _amt).group_by(_A.alert_type).all()
    by_type = {t: c for t, c, _ in type_rows}
    amount_by_type = {t: round(s, 2) for t, _, s in type_rows}
    by_priority = dict(db.query(_A.priority, func.count(_A.id)).group_by(_A.priority).all())
    cases_by_status = dict(db.query(_A.status, func.count(_A.id)).group_by(_A.status).all())
    amount_at_risk = db.query(_amt).scalar() or 0.0

    open_complaints = db.query(func.count(models.Complaint.id)).filter(
        models.Complaint.status == "open"
    ).scalar()

    top_risky = (
        db.query(models.Taxpayer)
        .order_by(models.Taxpayer.risk_score.desc())
        .limit(5)
        .all()
    )

    return schemas.DashboardStats(
        total_taxpayers=total_taxpayers,
        flagged_taxpayers=flagged,
        total_invoices=total_invoices,
        total_alerts=total_alerts,
        open_alerts=open_alerts,
        alerts_by_type=dict(by_type),
        alerts_by_priority=dict(by_priority),
        amount_by_type={k: round(v, 2) for k, v in amount_by_type.items()},
        cases_by_status=dict(cases_by_status),
        total_amount_at_risk=round(amount_at_risk, 2),
        open_complaints=open_complaints,
        top_risky=top_risky,
    )


# A few friendly names for common HSN chapters; anything else shows as "Ch NN".
_HSN_SECTORS = {
    "10": "Cereals", "15": "Fats & oils", "24": "Tobacco", "27": "Mineral fuels",
    "28": "Inorganic chemicals", "29": "Organic chemicals", "30": "Pharma",
    "39": "Plastics", "48": "Paper", "52": "Cotton", "61": "Apparel (knit)",
    "62": "Apparel (woven)", "71": "Gems & jewellery", "72": "Iron & steel",
    "73": "Steel articles", "84": "Machinery", "85": "Electronics",
    "87": "Vehicles", "90": "Instruments", "94": "Furniture",
}


def _sector(hsn: str | None) -> str:
    if not hsn:
        return "Unclassified"
    ch = str(hsn).strip()[:2]
    return _HSN_SECTORS.get(ch, f"Ch {ch}" if ch.isdigit() else "Unclassified")


@router.get("/dashboard/heatmap")
def heatmap(db: Session = Depends(get_db)):
    """Flagged ₹ exposure aggregated by jurisdiction (state) and by HSN sector
    (feature 6) — spots an emerging campaign before individual cases do."""
    taxpayers = {t.id: t for t in db.query(models.Taxpayer).all()}

    # Dominant HSN sector per taxpayer, weighted by the value they invoice out.
    sector_value: dict[int, dict[str, float]] = {}
    for inv in db.query(models.Invoice).all():
        d = sector_value.setdefault(inv.supplier_id, {})
        s = _sector(inv.hsn_code)
        d[s] = d.get(s, 0.0) + (inv.taxable_value or 0.0)
    dominant_sector = {
        tid: max(secs, key=secs.get) if secs else "Unclassified"
        for tid, secs in sector_value.items()
    }

    by_state: dict[str, dict] = {}
    by_sector: dict[str, dict] = {}
    for a in db.query(_A).filter(_A.amount_at_risk > 0).all():
        amt = a.amount_at_risk or 0.0
        tp = taxpayers.get(a.taxpayer_id) if a.taxpayer_id else None
        state = (tp.state if tp else None) or "Multi-state / network"
        sector = dominant_sector.get(a.taxpayer_id, "Network") if tp else "Network"

        gs = by_state.setdefault(state, {"key": state, "amount": 0.0, "alerts": 0})
        gs["amount"] += amt
        gs["alerts"] += 1
        se = by_sector.setdefault(sector, {"key": sector, "amount": 0.0, "alerts": 0})
        se["amount"] += amt
        se["alerts"] += 1

    def rows(d):
        out = [{**v, "amount": round(v["amount"], 2)} for v in d.values()]
        out.sort(key=lambda r: r["amount"], reverse=True)
        return out

    return {"by_state": rows(by_state), "by_sector": rows(by_sector)}


@router.post("/detection/run")
def run_detection(db: Session = Depends(get_db)):
    """Re-run the full detection engine on the current data."""
    return run_all(db)
