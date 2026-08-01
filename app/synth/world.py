"""The builder every generator writes through.

`World` owns the DB session, the RNG, and the label store. Population and
campaigns call ``taxpayer`` / ``invoice`` / ``ret`` / ``ring_label``; the World
persists the operational row AND (when relevant) the ground-truth label, keeping
the two forever separate.
"""
from __future__ import annotations

import random
from datetime import date

from app import models
from app.synth.labels import LabelStore
from app.synth.util import STATES, STATE_NAME_TO_CODE, gen_gstin


class World:
    def __init__(self, db, rng: random.Random, labels: LabelStore, as_of: date) -> None:
        self.db = db
        self.rng = rng
        self.labels = labels
        self.as_of = as_of
        self._used: set[str] = set()
        self._inv = 0
        self._ring = 0

    # -- identifiers -------------------------------------------------------
    def _new_gstin(self, state_code: str | None) -> str:
        for _ in range(1000):
            g = gen_gstin(self.rng, state_code)
            if g not in self._used:
                self._used.add(g)
                return g
        raise RuntimeError("GSTIN space exhausted")

    def next_ring_id(self) -> str:
        self._ring += 1
        return f"RING-{self._ring:04d}"

    # -- entities ----------------------------------------------------------
    def taxpayer(
        self,
        legal_name: str,
        *,
        state: str | None = None,
        state_code: str | None = None,
        business_type: str = "Trader",
        annual_turnover: float = 2_000_000.0,
        exempt_turnover_ratio: float = 0.0,
        registration_date: date | None = None,
        gstin_status: str = "active",
        cancellation_date: date | None = None,
        gstin: str | None = None,
        # ground truth
        fraud: bool = False,
        typology: str | None = None,
        campaign_id: str | None = None,
        role: str = "legit",
        difficulty: float = 0.0,
        novel_holdout: bool = False,
    ) -> models.Taxpayer:
        if state is None:
            state_code, state = self.rng.choice(STATES)
        elif state_code is None:
            state_code = STATE_NAME_TO_CODE.get(state, "27")

        t = models.Taxpayer(
            gstin=gstin or self._new_gstin(state_code),
            legal_name=legal_name,
            state=state,
            registration_date=registration_date or self._rand_reg_date(),
            business_type=business_type,
            annual_turnover=annual_turnover,
            exempt_turnover_ratio=exempt_turnover_ratio,
            gstin_status=gstin_status,
            cancellation_date=cancellation_date,
        )
        self.db.add(t)
        self.db.flush()  # populate t.id for edge building
        if fraud or role != "legit":
            self.labels.add(
                kind="entity", ref=t.gstin, is_fraud=fraud, typology=typology,
                campaign_id=campaign_id, difficulty=difficulty,
                novel_holdout=novel_holdout, role=role,
            )
        return t

    def _rand_reg_date(self) -> date:
        y = self.rng.randint(2017, 2022)
        return date(y, self.rng.randint(1, 12), self.rng.randint(1, 27))

    # -- invoices ----------------------------------------------------------
    def invoice(
        self,
        supplier: models.Taxpayer,
        recipient: models.Taxpayer,
        taxable_value: float,
        *,
        invoice_date: date | None = None,
        hsn_code: str = "6203",
        tax_rate: float = 0.18,
        irn: str | None = "auto",
        itc_claimed: bool = True,
        itc_claim_date: date | str | None = "same",
        is_paid: bool = True,
        payment_date: date | str | None = "same",
        invoice_no: str | None = None,
        # ground truth
        fraud: bool = False,
        typology: str | None = None,
        campaign_id: str | None = None,
        difficulty: float = 0.0,
        novel_holdout: bool = False,
        role: str | None = None,
    ) -> models.Invoice:
        self._inv += 1
        i = self._inv
        d = invoice_date or date(2025, self.rng.randint(1, 10), self.rng.randint(1, 27))
        ino = invoice_no or f"INV-{i:06d}"
        inv = models.Invoice(
            invoice_no=ino,
            invoice_date=d,
            supplier_id=supplier.id,
            recipient_id=recipient.id,
            taxable_value=round(taxable_value, 2),
            tax_amount=round(taxable_value * tax_rate, 2),
            hsn_code=hsn_code,
            irn=(f"IRN{i:07d}" if irn == "auto" else irn),
            itc_claimed=itc_claimed,
            itc_claim_date=(d if itc_claim_date == "same" else itc_claim_date),
            is_paid=is_paid,
            payment_date=(d if payment_date == "same" else payment_date),
        )
        self.db.add(inv)
        if fraud:
            self.labels.add(
                kind="invoice", ref=ino, is_fraud=True, typology=typology,
                campaign_id=campaign_id, difficulty=difficulty,
                novel_holdout=novel_holdout, role=role or "fake_invoice",
            )
        return inv

    # -- returns -----------------------------------------------------------
    def ret(
        self,
        t: models.Taxpayer,
        period: str,
        *,
        gstr1_output: float,
        gstr3b_output: float,
        itc_claimed: float,
        itc_available: float,
        gstr1_filed: bool = True,
        gstr3b_filed: bool = True,
        filed_late: bool = False,
    ) -> None:
        self.db.add(models.GSTReturn(
            taxpayer_id=t.id, period=period,
            gstr1_output_tax=round(gstr1_output, 2),
            gstr3b_output_tax=round(gstr3b_output, 2),
            gstr3b_itc_claimed=round(itc_claimed, 2),
            gstr2b_itc_available=round(itc_available, 2),
            gstr1_filed=gstr1_filed, gstr3b_filed=gstr3b_filed, filed_late=filed_late,
        ))

    # -- ring ground truth -------------------------------------------------
    def ring_label(self, ring_id, typology, campaign_id, difficulty, novel_holdout=False):
        self.labels.add(
            kind="ring", ref=ring_id, is_fraud=True, typology=typology,
            campaign_id=campaign_id, difficulty=difficulty,
            novel_holdout=novel_holdout, role="ring",
        )
