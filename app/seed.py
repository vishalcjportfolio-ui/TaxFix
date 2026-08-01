"""Seed the database with a scenario for every one of the 12 checks.

Run:  python -m app.seed
"""
from __future__ import annotations

import random
from datetime import date

from app.database import Base, engine, SessionLocal
from app import models
from app.detection import complaint_triage

random.seed(11)

STATES = ["Maharashtra", "Karnataka", "Tamil Nadu", "Delhi", "Gujarat", "Telangana"]


def reset_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def seed():
    reset_db()
    db = SessionLocal()

    tp: dict[str, models.Taxpayer] = {}
    _n = [0]

    def taxpayer(key, name, **kw):
        _n[0] += 1
        i = _n[0]
        sc = kw.pop("sc", f"{27 + i % 6:02d}")
        defaults = dict(
            gstin=kw.pop("gstin", f"{sc}ABCDE{1000+i}F1Z{i%10}"),
            legal_name=name,
            state=kw.pop("state", random.choice(STATES)),
            registration_date=kw.pop("registration_date", date(2020, 1 + i % 12, 1 + i % 27)),
            business_type=kw.pop("business_type", "Trader"),
            annual_turnover=kw.pop("annual_turnover", 2_000_000.0),
            exempt_turnover_ratio=kw.pop("exempt_turnover_ratio", 0.0),
            gstin_status=kw.pop("gstin_status", "active"),
            cancellation_date=kw.pop("cancellation_date", None),
        )
        t = models.Taxpayer(**defaults)
        db.add(t)
        tp[key] = t
        return t

    # ---- Clean background businesses (tier-based, acyclic, compliant) ----
    legit_names = [
        "Sunrise Traders", "Meridian Textiles", "Coastal Foods Pvt Ltd", "Apex Electronics",
        "Green Valley Agro", "Nimbus Logistics", "Orient Steel Co", "Prime Pharma",
        "Vertex Auto Parts", "Zenith Chemicals",
    ]
    for i, name in enumerate(legit_names):
        taxpayer(f"legit{i}", name, business_type=["Manufacturer", "Wholesaler", "Trader"][i % 3])

    # ---- One entity per loophole ----
    taxpayer("overclaim", "Overclaim Traders")                                   # 1
    taxpayer("slowpay", "SlowPay Industries")                                    # 2
    taxpayer("nonfiler", "NonFiler Supplies")                                    # 3 (supplier)
    taxpayer("nonfiler_buyer", "Reliant Buyers Ltd")                             # 3 (buyer)
    taxpayer("blocked", "CarLease Corp")                                         # 4
    taxpayer("underreport", "UnderReport Mills")                                 # 5
    taxpayer("exempt", "MixedSupply Foods", exempt_turnover_ratio=0.40)          # 6
    taxpayer("lateclaim", "LateClaim Traders")                                   # 7
    taxpayer("duplicate", "DoubleEntry Ltd")                                     # 8
    taxpayer("bigvendor", "BigVendor Pvt Ltd", annual_turnover=80_000_000.0)     # 9 (supplier)
    taxpayer("irn_buyer", "Nova Retail")                                         # 9 (buyer)
    taxpayer("spike", "SpikeCo Distributors")                                    # 10
    taxpayer("ghost", "GhostShell Trading", gstin_status="cancelled",            # 12 (supplier)
             cancellation_date=date(2025, 6, 1))
    taxpayer("ghost_buyer", "Trustco Traders")                                   # 12 (buyer)

    # 4-entity circular ring (11)
    for i in range(4):
        taxpayer(f"shell{i}", f"Quicksilver Trading {i+1}", state="Delhi",
                 gstin=f"07SHELL{i+1:02d}00{i}Z{i}", registration_date=date(2024, 9, 1))
    # 2-party ring (11)
    taxpayer("ping", "PingPong Traders A", state="Delhi")
    taxpayer("pong", "PingPong Traders B", state="Delhi")

    db.flush()

    invoices: list[models.Invoice] = []
    n = [0]

    def inv(supplier, recipient, value, **kw):
        n[0] += 1
        i = n[0]
        d = kw.pop("invoice_date", date(2025, 5, 1 + i % 27))
        defaults = dict(
            invoice_no=kw.pop("invoice_no", f"INV-{i:05d}"),
            invoice_date=d,
            supplier_id=supplier.id, recipient_id=recipient.id,
            taxable_value=value, tax_amount=round(value * 0.18, 2),
            hsn_code=kw.pop("hsn_code", "6203"),
            irn=kw.pop("irn", f"IRN{i:06d}"),
            itc_claimed=kw.pop("itc_claimed", True),
            itc_claim_date=kw.pop("itc_claim_date", d),
            is_paid=kw.pop("is_paid", True),
            payment_date=kw.pop("payment_date", d),
        )
        defaults.update(kw)
        invoices.append(models.Invoice(**defaults))

    L = [tp[f"legit{i}"] for i in range(len(legit_names))]
    tiers = {t.id: i % 3 for i, t in enumerate(L)}

    # Clean legit trade — strictly downstream, so acyclic
    for _ in range(70):
        s, r = random.sample(L, 2)
        if tiers[s.id] >= tiers[r.id]:
            continue
        inv(s, r, round(random.uniform(50_000, 400_000), 2),
            invoice_date=date(2025, random.randint(1, 10), random.randint(1, 27)))

    # 2. Rule 37 — unpaid > 180 days (and one amber approaching)
    inv(L[0], tp["slowpay"], 900_000, invoice_date=date(2025, 5, 10), is_paid=False, payment_date=None)
    inv(L[1], tp["slowpay"], 650_000, invoice_date=date(2025, 6, 15), is_paid=False, payment_date=None)
    inv(L[2], tp["slowpay"], 300_000, invoice_date=date(2025, 7, 12), is_paid=False, payment_date=None)  # amber

    # 3. Rule 37A — supplier didn't file 3B; buyer claimed ITC
    inv(tp["nonfiler"], tp["nonfiler_buyer"], 500_000, invoice_date=date(2025, 5, 8))
    inv(tp["nonfiler"], tp["nonfiler_buyer"], 420_000, invoice_date=date(2025, 5, 20))

    # 4. §17(5) blocked ITC
    inv(L[3], tp["blocked"], 1_500_000, hsn_code="8703", invoice_no="CAR-01")       # car
    inv(L[4], tp["blocked"], 60_000, hsn_code="9963", invoice_no="REST-01")         # restaurant
    inv(L[5], tp["blocked"], 800_000, hsn_code="9954", invoice_no="CONS-01")        # construction

    # 7. §16(4) time-barred ITC (invoice FY23-24, claimed Apr-2025 > 30-Nov-2024)
    inv(L[6], tp["lateclaim"], 400_000, invoice_date=date(2023, 6, 15),
        itc_claim_date=date(2025, 4, 10), invoice_no="OLD-01")

    # 8. Duplicate ITC — same supplier + invoice_no twice
    inv(L[7], tp["duplicate"], 250_000, invoice_no="DUP-777")
    inv(L[7], tp["duplicate"], 250_000, invoice_no="DUP-777")

    # 9. Missing IRN from e-invoice-mandatory supplier
    inv(tp["bigvendor"], tp["irn_buyer"], 1_200_000, irn=None, invoice_no="NOIRN-01")
    inv(tp["bigvendor"], tp["irn_buyer"], 700_000, irn=None, invoice_no="NOIRN-02")

    # 12. ITC from cancelled supplier
    inv(tp["ghost"], tp["ghost_buyer"], 1_100_000, invoice_no="GHOST-01")
    inv(tp["ghost"], tp["ghost_buyer"], 900_000, invoice_no="GHOST-02")

    # 11a. Shell carousel
    shells = [tp[f"shell{i}"] for i in range(4)]
    for _ in range(3):
        for i in range(4):
            inv(shells[i], shells[(i + 1) % 4], round(2_400_000 * random.uniform(0.97, 1.03), 2))
    # 11b. Two-party ping-pong ring
    inv(tp["ping"], tp["pong"], 1_500_000, invoice_no="PP-1")
    inv(tp["pong"], tp["ping"], 1_480_000, invoice_no="PP-2")

    db.add_all(invoices)

    # ---- Returns ----
    def ret(t, period, **kw):
        out = kw.pop("out", round(random.uniform(120_000, 400_000), 2))
        avail = kw.pop("avail", round(out * random.uniform(0.5, 0.85), 2))
        db.add(models.GSTReturn(
            taxpayer_id=t.id, period=period,
            gstr1_output_tax=kw.pop("gstr1", out),
            gstr3b_output_tax=kw.pop("gstr3b", out),
            gstr3b_itc_claimed=kw.pop("claimed", round(avail * random.uniform(0.98, 1.01), 2)),
            gstr2b_itc_available=kw.pop("avail_val", avail),
            gstr1_filed=kw.pop("gstr1_filed", True),
            gstr3b_filed=kw.pop("gstr3b_filed", True),
            filed_late=kw.pop("filed_late", False),
        ))

    periods = ["2025-03", "2025-04", "2025-05"]
    special = {tp[k].id for k in ("overclaim", "underreport", "nonfiler", "spike")}
    for t in tp.values():
        if t.id in special:
            continue
        for p in periods:
            ret(t, p)

    # 1. ITC overclaim
    ret(tp["overclaim"], "2025-03")
    ret(tp["overclaim"], "2025-04", avail_val=120_000, claimed=500_000)
    ret(tp["overclaim"], "2025-05")

    # 5. GSTR-1 > GSTR-3B output shortfall
    ret(tp["underreport"], "2025-03")
    ret(tp["underreport"], "2025-04", gstr1=600_000, gstr3b=200_000)
    ret(tp["underreport"], "2025-05")

    # 3. Supplier non-filing of 3B for 2025-05
    ret(tp["nonfiler"], "2025-03")
    ret(tp["nonfiler"], "2025-04")
    ret(tp["nonfiler"], "2025-05", gstr3b_filed=False, gstr1=800_000, gstr3b=0)

    # 10. ITC spike (Apr jumps >40% vs Mar with flat output)
    ret(tp["spike"], "2025-03", out=90_000, claimed=100_000, avail_val=100_000)
    ret(tp["spike"], "2025-04", out=92_000, gstr1=92_000, gstr3b=92_000, claimed=320_000, avail_val=320_000)
    ret(tp["spike"], "2025-05", out=95_000, claimed=330_000, avail_val=330_000)

    # ---- Complaints ----
    sample_complaints = [
        ("Fake invoices without supply",
         "Quicksilver Trading 2 issued invoices for goods never delivered to claim bogus ITC.",
         tp["shell1"].gstin),
        ("Supplier not filing GSTR-3B",
         "NonFiler Supplies filed GSTR-1 but not 3B, so our ITC is now at risk of reversal.",
         tp["nonfiler"].gstin),
        ("Cancelled GSTIN still billing",
         "GhostShell Trading's registration appears cancelled but they raised invoices to us.",
         tp["ghost"].gstin),
        ("ITC credit denied wrongly",
         "Input tax credit reversed even though goods were received and payment was made.",
         tp["legit0"].gstin),
    ]
    for subj, body, against in sample_complaints:
        tri = complaint_triage.triage(subj, body)
        db.add(models.Complaint(
            complainant_gstin=tp["legit0"].gstin, against_gstin=against,
            subject=subj, body=body, category=tri["category"],
            severity=tri["severity"], triage_summary=tri["summary"],
        ))

    db.commit()
    print(f"Seeded {len(tp)} taxpayers, {len(invoices)} invoices.")

    from app.detection.engine import run_all
    print("Detection:", run_all(db))
    db.close()


if __name__ == "__main__":
    seed()
