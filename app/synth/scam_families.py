"""Labelled scam-family campaigns for the UNIFIED classifier.

Beyond the network typologies in campaigns.py, these produce many labelled
instances of the ITC / HSN / output scams (and the 3 new network patterns), each
tripping the corresponding deterministic rule AND tagged with its typology so the
one model can name them. Values are jittered by `difficulty`. Each entity also
gets some clean trade so its scam-signal feature is a share, not a giveaway of 1.
"""
from __future__ import annotations

from datetime import date

from app.synth.world import World

H = "6203"          # ordinary apparel HSN (rate-safe)
YOUNG = date(2025, 2, 1)


def _clean_recv(world: World, buyer, legits, n=2):
    for _ in range(n):
        world.invoice(world.rng.choice(legits), buyer,
                      round(world.rng.uniform(80_000, 300_000), 2), hsn_code=H)


def _ent(world, name, typ, cid, difficulty, role, **kw):
    return world.taxpayer(name, fraud=True, typology=typ, campaign_id=cid,
                          role=role, difficulty=difficulty, **kw)


# --- new NETWORK typologies -------------------------------------------------
def fan_in_hub(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        hub = _ent(world, f"Aggregator {cid}-{i}", "fan_in_hub", cid, difficulty,
                   "beneficiary", annual_turnover=rng.uniform(20e6, 60e6))
        n_feed = max(3, int(7 - difficulty * 3))
        for j in range(n_feed):
            feeder = _ent(world, f"Feeder {cid}-{i}-{j}", "bill_trader", cid, difficulty,
                          "shell", state="Delhi", registration_date=YOUNG,
                          annual_turnover=rng.uniform(8e6, 25e6))
            world.invoice(feeder, hub, round(rng.uniform(500_000, 900_000) * (1 - 0.2 * difficulty), 2),
                          hsn_code=H, fraud=True, typology="fan_in_hub", campaign_id=cid,
                          difficulty=difficulty, role="fake_invoice")


def value_manipulation(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        ent = _ent(world, f"Markup Trading {cid}-{i}", "value_manipulation", cid, difficulty,
                   "manipulator", annual_turnover=rng.uniform(10e6, 30e6))
        # a few grossly over-valued invoices to legit buyers (ITC inflation)
        for _ in range(rng.randint(2, 3)):
            world.invoice(ent, rng.choice(legits),
                          round(rng.uniform(4_000_000, 7_000_000) * (1 - 0.2 * difficulty), 2),
                          hsn_code=H, fraud=True, typology="value_manipulation",
                          campaign_id=cid, difficulty=difficulty, role="fake_invoice")


def layering(world: World, cid, difficulty, legits, count):
    """Promoted from the old dormant_passthrough holdout: old, clean-filing
    conduits passing near-equal value straight through."""
    rng = world.rng
    for i in range(count):
        src, sink = rng.sample(legits, 2)
        node = _ent(world, f"Conduit {cid}-{i}", "layering", cid, difficulty, "conduit",
                    annual_turnover=rng.uniform(3e6, 15e6),
                    registration_date=date(rng.randint(2017, 2019), rng.randint(1, 12), 1))
        val = 3_000_000.0 * (1 - 0.2 * difficulty * rng.random())
        world.invoice(src, node, round(val, 2), hsn_code=H, invoice_no=f"{cid}-in-{i}",
                      fraud=True, typology="layering", campaign_id=cid,
                      difficulty=difficulty, role="fake_invoice")
        world.invoice(node, sink, round(val * rng.uniform(0.995, 1.0), 2), hsn_code=H,
                      invoice_no=f"{cid}-out-{i}", fraud=True, typology="layering",
                      campaign_id=cid, difficulty=difficulty, role="fake_invoice")
        world.ret(node, "2025-03", gstr1_output=200_000, gstr3b_output=200_000,
                  itc_claimed=120_000, itc_available=130_000)


# --- ITC / document scams ---------------------------------------------------
def blocked_credit(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        buyer = _ent(world, f"BlockedClaim {cid}-{i}", "blocked_credit", cid, difficulty, "claimant")
        for hsn, val, no in [("8703", 1_200_000, "CAR"), ("9963", 80_000, "REST"),
                             ("9954", 600_000, "CONS")]:
            world.invoice(rng.choice(legits), buyer, round(val * (1 - 0.3 * difficulty), 2),
                          hsn_code=hsn, invoice_no=f"{cid}-{i}-{no}", fraud=True,
                          typology="blocked_credit", campaign_id=cid, difficulty=difficulty,
                          role="fake_invoice")
        _clean_recv(world, buyer, legits)


def duplicate_itc(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        buyer = _ent(world, f"DoubleEntry {cid}-{i}", "duplicate_itc", cid, difficulty, "claimant")
        sup = rng.choice(legits)
        for _ in range(2):
            world.invoice(sup, buyer, 250_000, invoice_no=f"{cid}-DUP-{i}", hsn_code="7326",
                          fraud=True, typology="duplicate_itc", campaign_id=cid,
                          difficulty=difficulty, role="fake_invoice")
        _clean_recv(world, buyer, legits)


def timebar_itc(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        buyer = _ent(world, f"LateClaim {cid}-{i}", "timebar_itc", cid, difficulty, "claimant")
        world.invoice(rng.choice(legits), buyer, 400_000, invoice_date=date(2023, 6, 15),
                      itc_claim_date=date(2025, 4, 10), invoice_no=f"{cid}-OLD-{i}",
                      hsn_code="7326", fraud=True, typology="timebar_itc", campaign_id=cid,
                      difficulty=difficulty, role="fake_invoice")
        _clean_recv(world, buyer, legits)


def missing_irn(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        buyer = _ent(world, f"NoIRN Buyer {cid}-{i}", "missing_irn", cid, difficulty, "claimant")
        bigsup = world.taxpayer(f"BigVendor {cid}-{i}", annual_turnover=80_000_000.0)
        for k in range(2):
            world.invoice(bigsup, buyer, 1_000_000, irn=None, invoice_no=f"{cid}-NOIRN-{i}-{k}",
                          hsn_code="7308", fraud=True, typology="missing_irn", campaign_id=cid,
                          difficulty=difficulty, role="fake_invoice")
        _clean_recv(world, buyer, legits)


def supplier_cancelled_itc(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        buyer = _ent(world, f"GhostBuyer {cid}-{i}", "supplier_cancelled_itc", cid, difficulty, "claimant")
        ghost = world.taxpayer(f"GhostShell {cid}-{i}", state="Delhi", registration_date=YOUNG,
                               gstin_status="cancelled", cancellation_date=date(2025, 6, 1))
        for k in range(2):
            world.invoice(ghost, buyer, round(1_000_000 * (1 - 0.2 * difficulty), 2),
                          invoice_no=f"{cid}-GHOST-{i}-{k}", hsn_code=H, fraud=True,
                          typology="supplier_cancelled_itc", campaign_id=cid,
                          difficulty=difficulty, role="fake_invoice")
        _clean_recv(world, buyer, legits)


# --- HSN scams (supplier side) ---------------------------------------------
def hsn_misclassification(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        sup = _ent(world, f"Underrate Electronics {cid}-{i}", "hsn_misclassification", cid,
                   difficulty, "supplier")
        world.invoice(sup, rng.choice(legits), 1_200_000, hsn_code="8517", tax_rate=0.12,
                      invoice_no=f"{cid}-RATE-{i}", fraud=True, typology="hsn_misclassification",
                      campaign_id=cid, difficulty=difficulty, role="fake_invoice")
        world.invoice(sup, rng.choice(legits), 300_000, hsn_code=H)  # some clean sales


def hsn_suppression(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        sup = _ent(world, f"NoDoc Movers {cid}-{i}", "hsn_suppression", cid, difficulty, "supplier")
        world.invoice(sup, rng.choice(legits), 600_000, hsn_code="",
                      invoice_no=f"{cid}-NOHSN-{i}", fraud=True, typology="hsn_suppression",
                      campaign_id=cid, difficulty=difficulty, role="fake_invoice")
        world.invoice(sup, rng.choice(legits), 250_000, hsn_code=H)


# --- Output-tax scam --------------------------------------------------------
def output_suppression(world: World, cid, difficulty, legits, count):
    rng = world.rng
    for i in range(count):
        ent = _ent(world, f"Suppress Mills {cid}-{i}", "output_suppression", cid, difficulty, "filer")
        world.ret(ent, "2025-03", gstr1_output=200_000, gstr3b_output=200_000,
                  itc_claimed=100_000, itc_available=110_000)
        world.ret(ent, "2025-04", gstr1_output=round(600_000 * (1 - 0.3 * difficulty)),
                  gstr3b_output=200_000, itc_claimed=100_000, itc_available=110_000)


SCAM_FAMILY_CAMPAIGNS = [
    ("fan_in_hub", fan_in_hub),
    ("value_manipulation", value_manipulation),
    ("layering", layering),
    ("blocked_credit", blocked_credit),
    ("duplicate_itc", duplicate_itc),
    ("timebar_itc", timebar_itc),
    ("missing_irn", missing_irn),
    ("supplier_cancelled_itc", supplier_cancelled_itc),
    ("hsn_misclassification", hsn_misclassification),
    ("hsn_suppression", hsn_suppression),
    ("output_suppression", output_suppression),
]
