from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app import models, schemas
from app.database import get_db
from app.detection import circular_trading

router = APIRouter(prefix="/api/taxpayers", tags=["taxpayers"])


@router.get("", response_model=list[schemas.TaxpayerOut])
def list_taxpayers(
    flagged_only: bool = False,
    q: str | None = None,
    db: Session = Depends(get_db),
):
    query = db.query(models.Taxpayer)
    if flagged_only:
        query = query.filter(models.Taxpayer.is_flagged)
    if q:
        like = f"%{q}%"
        query = query.filter(
            models.Taxpayer.legal_name.ilike(like) | models.Taxpayer.gstin.ilike(like)
        )
    return query.order_by(models.Taxpayer.risk_score.desc()).all()


@router.get("/{taxpayer_id}")
def get_taxpayer(taxpayer_id: int, db: Session = Depends(get_db)):
    t = db.get(models.Taxpayer, taxpayer_id)
    if not t:
        raise HTTPException(404, "Taxpayer not found")
    alerts = db.query(models.Alert).filter(models.Alert.taxpayer_id == taxpayer_id).all()
    sales = sum(i.taxable_value for i in t.sent_invoices)
    purchases = sum(i.taxable_value for i in t.received_invoices)
    return {
        "taxpayer": schemas.TaxpayerOut.model_validate(t),
        "total_sales": round(sales, 2),
        "total_purchases": round(purchases, 2),
        "customer_count": len({i.recipient_id for i in t.sent_invoices}),
        "supplier_count": len({i.supplier_id for i in t.received_invoices}),
        "alerts": [schemas.AlertOut.model_validate(a) for a in alerts],
    }


@router.get("/graph/network")
def trade_network(db: Session = Depends(get_db)):
    """Nodes + edges for visualising the invoice graph in the UI."""
    taxpayers = {t.id: t for t in db.query(models.Taxpayer).all()}
    invoices = db.query(models.Invoice).all()
    g = circular_trading.build_graph(invoices)

    ring_members: set[int] = set()
    for ring in circular_trading.detect(invoices):
        ring_members.update(ring["members"])

    nodes = [
        {
            "id": tid,
            "label": taxpayers[tid].legal_name if tid in taxpayers else str(tid),
            "gstin": taxpayers[tid].gstin if tid in taxpayers else "",
            "risk": taxpayers[tid].risk_score if tid in taxpayers else 0,
            "in_ring": tid in ring_members,
        }
        for tid in g.nodes
    ]
    edges = [
        {"source": u, "target": v, "value": round(d["value"], 2), "count": d["count"]}
        for u, v, d in g.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}
