import json

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app import models, schemas
from app.database import get_db

router = APIRouter(prefix="/api/alerts", tags=["alerts"])

# critical first, then pattern, then medium; used for stable ranking
PRIORITY_RANK = {"critical": 0, "pattern": 1, "medium": 2}


def _serialize(a: models.Alert) -> schemas.AlertOut:
    out = schemas.AlertOut.model_validate(a)
    try:
        out.details = json.loads(a.details) if a.details else None
    except Exception:
        out.details = a.details
    return out


@router.get("", response_model=list[schemas.AlertOut])
def list_alerts(
    priority: str | None = None,
    check_code: str | None = None,
    status: str | None = None,
    db: Session = Depends(get_db),
):
    q = db.query(models.Alert)
    if priority:
        q = q.filter(models.Alert.priority == priority)
    if check_code:
        q = q.filter(models.Alert.check_code == check_code)
    if status:
        q = q.filter(models.Alert.status == status)
    alerts = q.all()
    # Rank: priority bucket, then score desc, then amount desc
    alerts.sort(key=lambda a: (PRIORITY_RANK.get(a.priority, 9), -a.score, -a.amount_at_risk))
    return [_serialize(a) for a in alerts]


@router.get("/{alert_id}", response_model=schemas.AlertDetail)
def get_alert(alert_id: int, db: Session = Depends(get_db)):
    a = db.get(models.Alert, alert_id)
    if not a:
        raise HTTPException(404, "Alert not found")

    detail = schemas.AlertDetail(**_serialize(a).model_dump())
    if a.taxpayer_id:
        t = db.get(models.Taxpayer, a.taxpayer_id)
        if t:
            detail.taxpayer = schemas.TaxpayerOut.model_validate(t)
            detail.taxpayer_sales = round(sum(i.taxable_value for i in t.sent_invoices), 2)
            detail.taxpayer_purchases = round(sum(i.taxable_value for i in t.received_invoices), 2)
            others = (
                db.query(models.Alert)
                .filter(models.Alert.taxpayer_id == t.id, models.Alert.id != a.id)
                .all()
            )
            detail.other_alerts = [_serialize(o) for o in others]
    return detail


class StatusUpdate(BaseModel):
    status: str


@router.patch("/{alert_id}", response_model=schemas.AlertOut)
def update_alert(alert_id: int, payload: StatusUpdate, db: Session = Depends(get_db)):
    a = db.get(models.Alert, alert_id)
    if not a:
        raise HTTPException(404, "Alert not found")
    a.status = payload.status
    db.commit()
    db.refresh(a)
    return _serialize(a)
