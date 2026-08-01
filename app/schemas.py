from datetime import datetime, date
from typing import Optional, Any

from pydantic import BaseModel


class TaxpayerOut(BaseModel):
    id: int
    gstin: str
    legal_name: str
    state: Optional[str] = None
    business_type: Optional[str] = None
    registration_date: Optional[date] = None
    annual_turnover: float = 0.0
    exempt_turnover_ratio: float = 0.0
    gstin_status: str = "active"
    risk_score: float
    is_flagged: bool

    class Config:
        from_attributes = True


class AlertOut(BaseModel):
    id: int
    created_at: datetime
    check_code: str
    priority: str
    alert_type: str
    severity: str
    title: str
    description: Optional[str] = None
    taxpayer_id: Optional[int] = None
    score: float
    amount_at_risk: float = 0.0
    details: Optional[Any] = None
    status: str

    class Config:
        from_attributes = True


class AlertDetail(AlertOut):
    taxpayer: Optional[TaxpayerOut] = None
    taxpayer_sales: float = 0.0
    taxpayer_purchases: float = 0.0
    other_alerts: list[AlertOut] = []


class ComplaintOut(BaseModel):
    id: int
    created_at: datetime
    complainant_gstin: Optional[str] = None
    against_gstin: Optional[str] = None
    subject: Optional[str] = None
    body: Optional[str] = None
    category: Optional[str] = None
    severity: str
    status: str
    triage_summary: Optional[str] = None

    class Config:
        from_attributes = True


class ComplaintCreate(BaseModel):
    complainant_gstin: Optional[str] = None
    against_gstin: str
    subject: str
    body: str


class InvestigationOut(BaseModel):
    id: int
    alert_id: int
    taxpayer_id: Optional[int] = None
    case_number: str
    title: str
    description: Optional[str] = None
    status: str
    priority: str
    severity: str
    alert_type: Optional[str] = None
    score: float = 0.0
    amount_at_risk: float = 0.0
    assigned_to: Optional[str] = None
    findings: Optional[str] = None
    recommended_action: Optional[str] = None
    legal_provision: Optional[str] = None
    remarks: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    escalated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class InvestigationUpdate(BaseModel):
    """Human officer edits / sign-off. All fields optional."""
    status: Optional[str] = None            # investigating / resolved / escalated / closed
    assigned_to: Optional[str] = None
    findings: Optional[str] = None
    recommended_action: Optional[str] = None
    remarks: Optional[str] = None


class LoopResult(BaseModel):
    reviewed: int
    cases_created: int
    already_open: int
    case_ids: list[int]


class NoticeAction(BaseModel):
    """Advance a notice through its lifecycle (feature 3)."""
    action: str                              # serve / respond / close / escalate / drop
    outcome: Optional[str] = None            # for close/escalate: dropped/demand_confirmed/escalated_drc07
    note: Optional[str] = None


class ReviewVerdict(BaseModel):
    """Officer verdict on a novel/uncertain finding (feature 9)."""
    verdict: str                             # confirm / reject
    note: Optional[str] = None


class DashboardStats(BaseModel):
    total_taxpayers: int
    flagged_taxpayers: int
    total_invoices: int
    total_alerts: int
    open_alerts: int
    alerts_by_type: dict
    alerts_by_priority: dict
    amount_by_type: dict
    cases_by_status: dict
    total_amount_at_risk: float
    open_complaints: int
    top_risky: list[TaxpayerOut]
