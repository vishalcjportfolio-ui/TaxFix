"""Pure-compliance sprinkler (rule-only, NOT scam typologies).

The fraudulent single-entity scams (blocked credit, duplicate, time-bar, missing
IRN, cancelled-supplier ITC, HSN misclassification/suppression, output
suppression) are now first-class classifier typologies in scam_families.py. What
remains here are genuine COMPLIANCE RISKS where labelling the entity a fraudster
would be wrong — a late payment or an un-apportioned exempt ratio. They fire
their rules (keeping full parity) but stay labelled is_fraud=False.
"""
from __future__ import annotations

from datetime import date

from app.synth.world import World


def _mark(world: World, t, note: str):
    world.labels.add(
        kind="entity", ref=t.gstin, is_fraud=False, typology=None,
        campaign_id="compliance", difficulty=0.0, novel_holdout=False,
        role=f"compliance:{note}",
    )


def sprinkle(world: World, legits) -> None:
    rng = world.rng

    def legit():
        return rng.choice(legits)

    # Rule 37 — ITC claimed on invoices unpaid past 180 days (AS_OF 2025-12-15).
    slowpay = world.taxpayer("Ledger Delay Industries", business_type="Trader")
    _mark(world, slowpay, "rule_37")
    for d, v in [(date(2025, 5, 10), 900_000), (date(2025, 6, 15), 650_000)]:
        world.invoice(legit(), slowpay, v, invoice_date=d, is_paid=False,
                      payment_date=None, hsn_code="7308")

    # Rule 42/43 — full ITC despite exempt supplies (proportional reversal due).
    exempt = world.taxpayer("MixedSupply Foods", business_type="Manufacturer",
                            exempt_turnover_ratio=0.40)
    _mark(world, exempt, "rule_42")
    for p in ["2025-03", "2025-04"]:
        world.ret(exempt, p, gstr1_output=200_000, gstr3b_output=200_000,
                  itc_claimed=150_000, itc_available=160_000)
