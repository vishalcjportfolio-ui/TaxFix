from datetime import datetime

from sqlalchemy import (
    Column, Integer, String, Float, Date, DateTime, ForeignKey, Text, Boolean
)
from sqlalchemy.orm import relationship

from app.database import Base


class Taxpayer(Base):
    __tablename__ = "taxpayers"

    id = Column(Integer, primary_key=True)
    gstin = Column(String(15), unique=True, index=True, nullable=False)
    legal_name = Column(String, nullable=False)
    state = Column(String)
    registration_date = Column(Date)
    business_type = Column(String)               # Trader, Manufacturer, Services
    annual_turnover = Column(Float, default=0.0)  # drives e-invoice threshold (>₹5cr)
    exempt_turnover_ratio = Column(Float, default=0.0)  # 0-1, drives Rule 42/43
    gstin_status = Column(String, default="active")     # active / suspended / cancelled
    cancellation_date = Column(Date, nullable=True)
    # Maintained by the detection engine
    risk_score = Column(Float, default=0.0)      # 0-100
    is_flagged = Column(Boolean, default=False)

    sent_invoices = relationship(
        "Invoice", back_populates="supplier", foreign_keys="Invoice.supplier_id"
    )
    received_invoices = relationship(
        "Invoice", back_populates="recipient", foreign_keys="Invoice.recipient_id"
    )


class Invoice(Base):
    __tablename__ = "invoices"

    id = Column(Integer, primary_key=True)
    invoice_no = Column(String, index=True)
    invoice_date = Column(Date, index=True)
    supplier_id = Column(Integer, ForeignKey("taxpayers.id"), index=True)
    recipient_id = Column(Integer, ForeignKey("taxpayers.id"), index=True)
    taxable_value = Column(Float, default=0.0)
    tax_amount = Column(Float, default=0.0)      # total GST on the invoice
    hsn_code = Column(String)                    # HSN/SAC — used for §17(5) blocked check
    irn = Column(String, nullable=True)          # e-invoice reference number (if any)

    # Buyer-side ITC facts
    itc_claimed = Column(Boolean, default=False)   # did the recipient claim ITC on this?
    itc_claim_date = Column(Date, nullable=True)   # when — used for §16(4) time bar

    # Payment facts (Rule 37 — 180-day rule)
    is_paid = Column(Boolean, default=True)
    payment_date = Column(Date, nullable=True)

    supplier = relationship("Taxpayer", back_populates="sent_invoices", foreign_keys=[supplier_id])
    recipient = relationship("Taxpayer", back_populates="received_invoices", foreign_keys=[recipient_id])


class GSTReturn(Base):
    """Monthly filing summary used for reconciliation checks."""
    __tablename__ = "gst_returns"

    id = Column(Integer, primary_key=True)
    taxpayer_id = Column(Integer, ForeignKey("taxpayers.id"), index=True)
    period = Column(String, index=True)          # 'YYYY-MM'
    gstr1_output_tax = Column(Float, default=0.0)
    gstr3b_output_tax = Column(Float, default=0.0)
    gstr3b_itc_claimed = Column(Float, default=0.0)
    gstr2b_itc_available = Column(Float, default=0.0)
    gstr1_filed = Column(Boolean, default=True)
    gstr3b_filed = Column(Boolean, default=True)  # Rule 37A hinges on this
    filed_late = Column(Boolean, default=False)

    taxpayer = relationship("Taxpayer")


class Complaint(Base):
    __tablename__ = "complaints"

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    complainant_gstin = Column(String)
    against_gstin = Column(String, index=True)
    subject = Column(String)
    body = Column(Text)
    category = Column(String)                    # fake_invoice / itc_denial / non_filing / other
    severity = Column(String, default="medium")
    status = Column(String, default="open")      # open / investigating / resolved
    triage_summary = Column(Text)


class Alert(Base):
    """A finding produced by the detection engine."""
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    check_code = Column(String, index=True)      # e.g. itc_overclaim, rule_37_180day
    priority = Column(String, index=True)        # critical / medium / pattern
    alert_type = Column(String, index=True)      # human category, mirrors check family
    severity = Column(String, default="medium")  # high / medium / low
    title = Column(String)
    description = Column(Text)
    taxpayer_id = Column(Integer, ForeignKey("taxpayers.id"), nullable=True)
    score = Column(Float, default=0.0)           # confidence / magnitude 0-100
    amount_at_risk = Column(Float, default=0.0)  # ₹ exposure this finding represents
    details = Column(Text)                       # JSON: numbers, invoices, entities
    status = Column(String, default="open")      # open / investigating / dismissed / resolved

    taxpayer = relationship("Taxpayer")

class Notice(Base):
    r"""A statutory notice drafted by the notice-drafting agent for a case.

    Lifecycle (feature 3 — notice tracker):
      draft -> served -> responded -> closed
                      \-> (overdue) -> escalated
      draft ------------------------> dropped
    `response_due` is stamped at serve time from the per-type statutory window;
    an SLA breach is (status == 'served' and response_due < today).
    """
    __tablename__ = "notices"

    id = Column(Integer, primary_key=True)
    investigation_id = Column(Integer, ForeignKey("investigations.id"), index=True)
    notice_type = Column(String)              # ASMT-10 / DRC-01C / DRC-01A (SCN §74)
    legal_provision = Column(String)
    body = Column(Text)
    status = Column(String, default="draft")  # draft/served/responded/closed/escalated/dropped
    created_at = Column(DateTime, default=datetime.utcnow)

    # Lifecycle timestamps + outcome
    sla_days = Column(Integer, nullable=True)        # statutory reply window, stamped at creation
    served_at = Column(DateTime, nullable=True)
    response_due = Column(DateTime, nullable=True)   # served_at + sla_days
    responded_at = Column(DateTime, nullable=True)
    closed_at = Column(DateTime, nullable=True)
    outcome = Column(String, nullable=True)          # dropped / demand_confirmed / escalated_drc07

    investigation = relationship("Investigation")


class AuditLog(Base):
    """Append-only, tamper-evident audit trail (feature 8).

    Each row is chained to the previous one via `prev_hash`/`entry_hash`
    (SHA-256 over the canonical payload + prev_hash), so any silent edit or
    deletion of history breaks the chain and is detectable at
    `GET /api/audit/verify`. Rows are never updated or deleted in normal use.
    """
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    actor = Column(String, index=True)         # officer username (or 'system'/'agent')
    action = Column(String, index=True)        # e.g. case.status_change, notice.served
    entity_type = Column(String, index=True)   # investigation / notice / model / detection
    entity_id = Column(Integer, nullable=True, index=True)
    summary = Column(String)                    # human-readable one-liner
    detail = Column(Text)                       # JSON blob of the before/after or params
    prev_hash = Column(String)
    entry_hash = Column(String, index=True)


class Investigation(Base):
    __tablename__ = "investigations"

    id = Column(Integer, primary_key=True)

    # Linked alert
    alert_id = Column(Integer, ForeignKey("alerts.id"), nullable=False, index=True)

    # Linked taxpayer
    taxpayer_id = Column(Integer, ForeignKey("taxpayers.id"), nullable=True, index=True)

    # Basic information
    case_number = Column(String, unique=True, index=True)
    title = Column(String, nullable=False)
    description = Column(Text)

    # Investigation workflow
    status = Column(
        String,
        default="investigating"
    )  # investigating / resolved / escalated / closed

    priority = Column(
        String,
        default="medium"
    )  # critical / high / medium / low

    severity = Column(
        String,
        default="medium"
    )  # critical / high / medium / low

    alert_type = Column(String)

    # Risk information
    score = Column(Float, default=0.0)
    amount_at_risk = Column(Float, default=0.0)

    # Officer handling the case
    assigned_to = Column(String)

    # Investigation notes
    findings = Column(Text)

    recommended_action = Column(Text)

    legal_provision = Column(String)

    remarks = Column(Text)

    # Timeline
    created_at = Column(DateTime, default=datetime.utcnow)

    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    resolved_at = Column(DateTime, nullable=True)

    escalated_at = Column(DateTime, nullable=True)

    # Relationships
    alert = relationship("Alert")

    taxpayer = relationship("Taxpayer")