from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app import models, schemas
from app.database import get_db
from app.detection import complaint_triage

router = APIRouter(prefix="/api/complaints", tags=["complaints"])


@router.get("", response_model=list[schemas.ComplaintOut])
def list_complaints(status: str | None = None, db: Session = Depends(get_db)):
    q = db.query(models.Complaint)
    if status:
        q = q.filter(models.Complaint.status == status)
    return q.order_by(models.Complaint.created_at.desc()).all()


@router.post("", response_model=schemas.ComplaintOut)
def create_complaint(payload: schemas.ComplaintCreate, db: Session = Depends(get_db)):
    tri = complaint_triage.triage(payload.subject, payload.body)
    c = models.Complaint(
        complainant_gstin=payload.complainant_gstin,
        against_gstin=payload.against_gstin,
        subject=payload.subject,
        body=payload.body,
        category=tri["category"],
        severity=tri["severity"],
        triage_summary=tri["summary"],
    )
    db.add(c)
    db.commit()
    db.refresh(c)
    return c


class StatusUpdate(BaseModel):
    status: str


@router.patch("/{complaint_id}", response_model=schemas.ComplaintOut)
def update_complaint(complaint_id: int, payload: StatusUpdate, db: Session = Depends(get_db)):
    c = db.get(models.Complaint, complaint_id)
    if not c:
        raise HTTPException(404, "Complaint not found")
    c.status = payload.status
    db.commit()
    db.refresh(c)
    return c
