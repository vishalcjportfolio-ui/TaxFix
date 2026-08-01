"""Fraud typology injectors.

Each campaign stitches a subgraph into the population and emits ground-truth
labels. Every campaign takes ``difficulty`` in [0,1]: at 0 the fraud is
textbook (rules catch it), toward 1 it is made evasive (values jittered, rings
loosened, activity thinned) so the deterministic rules start to miss and the
learned layers have to earn their place.

Fraud is injected through *mechanism* only — never a flag or a tell in an
identifier — so a model must learn behaviour, not a shortcut.
"""
from __future__ import annotations

from datetime import date

from app.synth.world import World

YOUNG_REG = date(2025, 2, 1)          # shells register just before the activity
SHELL_HSN = "6203"                    # ordinary apparel HSN — nothing suspicious


def _clean_returns(world: World, t, months, out, itc_ratio=0.6):
    """Give an entity compliant-looking returns so ONLY the intended check fires."""
    for p in months:
        claimed = out * itc_ratio
        world.ret(t, p, gstr1_output=out, gstr3b_output=out,
                  itc_claimed=claimed, itc_available=claimed * 1.1)


# ---------------------------------------------------------------------------
# 1. Carousel / MTIC — closed ring of near-equal high-value invoices
# ---------------------------------------------------------------------------
def carousel(world: World, cid: str, difficulty: float, legits, **_):
    rng = world.rng
    n = 4 if difficulty < 0.6 else 3
    shells = [
        world.taxpayer(
            f"Quicksilver Trading {cid}-{i+1}", state="Delhi",
            business_type="Trader", annual_turnover=rng.uniform(20e6, 60e6),
            registration_date=YOUNG_REG,
            fraud=True, typology="carousel", campaign_id=cid,
            role="shell", difficulty=difficulty,
        )
        for i in range(n)
    ]
    ring_id = world.next_ring_id()
    world.ring_label(ring_id, "carousel", cid, difficulty)

    base = 2_400_000.0
    rounds = 3 if difficulty < 0.5 else 2
    for _r in range(rounds):
        for i in range(n):
            # Higher difficulty -> looser balance (min/max drifts below the
            # detector's 0.5 threshold), so the rule may miss the tighter story.
            jitter = 1.0 - difficulty * 0.6 * rng.random()
            world.invoice(
                shells[i], shells[(i + 1) % n], round(base * jitter, 2),
                hsn_code=SHELL_HSN, invoice_no=f"{cid}-R{_r}-{i}",
                fraud=True, typology="carousel", campaign_id=cid,
                difficulty=difficulty, role="fake_invoice",
            )
    for s in shells:
        _clean_returns(world, s, ["2025-03", "2025-04"], out=rng.uniform(150_000, 250_000))


# ---------------------------------------------------------------------------
# 2. Bill trader — one shell fans fake invoices out to many buyers, no 3B
# ---------------------------------------------------------------------------
def bill_trader(world: World, cid: str, difficulty: float, legits, **_):
    rng = world.rng
    shell = world.taxpayer(
        f"Paperline Traders {cid}", state="Delhi", business_type="Trader",
        annual_turnover=rng.uniform(15e6, 40e6), registration_date=YOUNG_REG,
        fraud=True, typology="bill_trader", campaign_id=cid,
        role="beneficiary", difficulty=difficulty,
    )
    # supplier files GSTR-1 but NOT 3B -> buyers exposed under Rule 37A
    for p in ["2025-04", "2025-05"]:
        world.ret(shell, p, gstr1_output=1_200_000, gstr3b_output=0.0,
                  itc_claimed=0.0, itc_available=0.0, gstr3b_filed=False)

    n_buyers = max(3, int(8 - difficulty * 4))     # harder -> fewer victims/edges
    buyers = rng.sample(legits, k=min(n_buyers, len(legits)))
    for b in buyers:
        # a minority are complicit; the rest are genuine victims (not fraud)
        complicit = rng.random() < 0.25
        world.labels.add(
            kind="entity", ref=b.gstin, is_fraud=complicit,
            typology="bill_trader" if complicit else None, campaign_id=cid,
            difficulty=difficulty, novel_holdout=False,
            role="beneficiary" if complicit else "victim_buyer",
        )
        for _k in range(rng.randint(1, 2)):
            world.invoice(
                shell, b, round(rng.uniform(300_000, 900_000) * (1 - 0.3 * difficulty), 2),
                hsn_code=SHELL_HSN, invoice_date=date(2025, 4, rng.randint(1, 27)),
                fraud=True, typology="bill_trader", campaign_id=cid,
                difficulty=difficulty, role="fake_invoice",
            )


# ---------------------------------------------------------------------------
# 3. Missing trader — register, bill big, never file, vanish (cancelled)
# ---------------------------------------------------------------------------
def missing_trader(world: World, cid: str, difficulty: float, legits, **_):
    rng = world.rng
    # At low difficulty it is cancelled (obvious); at high it merely goes dark.
    cancelled = difficulty < 0.5
    shell = world.taxpayer(
        f"Vanish Supplies {cid}", state="Gujarat", business_type="Trader",
        annual_turnover=rng.uniform(10e6, 30e6), registration_date=YOUNG_REG,
        gstin_status="cancelled" if cancelled else "active",
        cancellation_date=date(2025, 6, 1) if cancelled else None,
        fraud=True, typology="missing_trader", campaign_id=cid,
        role="missing_trader", difficulty=difficulty,
    )
    # never files 3B
    for p in ["2025-04", "2025-05"]:
        world.ret(shell, p, gstr1_output=900_000, gstr3b_output=0.0,
                  itc_claimed=0.0, itc_available=0.0, gstr3b_filed=False)

    buyers = rng.sample(legits, k=min(rng.randint(2, 4), len(legits)))
    for b in buyers:
        world.labels.add(
            kind="entity", ref=b.gstin, is_fraud=False, typology=None,
            campaign_id=cid, difficulty=difficulty, novel_holdout=False,
            role="victim_buyer",
        )
        world.invoice(
            shell, b, round(rng.uniform(700_000, 1_400_000), 2),
            hsn_code=SHELL_HSN, invoice_date=date(2025, 4, rng.randint(1, 20)),
            fraud=True, typology="missing_trader", campaign_id=cid,
            difficulty=difficulty, role="fake_invoice",
        )


# ---------------------------------------------------------------------------
# 4. Turnover inflation — small clique round-trips to pad turnover (a cycle)
# ---------------------------------------------------------------------------
def turnover_inflation(world: World, cid: str, difficulty: float, legits, **_):
    rng = world.rng
    a = world.taxpayer(f"Mirage Mercantile {cid}-A", state="Karnataka",
                       annual_turnover=rng.uniform(20e6, 50e6), registration_date=YOUNG_REG,
                       fraud=True, typology="turnover_inflation", campaign_id=cid,
                       role="inflator", difficulty=difficulty)
    b = world.taxpayer(f"Mirage Mercantile {cid}-B", state="Karnataka",
                       annual_turnover=rng.uniform(20e6, 50e6), registration_date=YOUNG_REG,
                       fraud=True, typology="turnover_inflation", campaign_id=cid,
                       role="inflator", difficulty=difficulty)
    ring_id = world.next_ring_id()
    world.ring_label(ring_id, "turnover_inflation", cid, difficulty)

    val = 1_500_000.0
    for _r in range(2):
        j = 1.0 - difficulty * 0.5 * rng.random()
        world.invoice(a, b, round(val * j, 2), hsn_code=SHELL_HSN,
                      invoice_no=f"{cid}-AB{_r}", fraud=True, typology="turnover_inflation",
                      campaign_id=cid, difficulty=difficulty, role="fake_invoice")
        world.invoice(b, a, round(val * j * rng.uniform(0.97, 1.0), 2), hsn_code=SHELL_HSN,
                      invoice_no=f"{cid}-BA{_r}", fraud=True, typology="turnover_inflation",
                      campaign_id=cid, difficulty=difficulty, role="fake_invoice")
    for e in (a, b):
        _clean_returns(world, e, ["2025-03", "2025-04"], out=rng.uniform(200_000, 300_000))


# ---------------------------------------------------------------------------
# 5. ITC overclaim — 3B ITC far exceeds 2B available
# ---------------------------------------------------------------------------
def itc_overclaim(world: World, cid: str, difficulty: float, legits, **_):
    rng = world.rng
    t = world.taxpayer(
        f"Inflate Traders {cid}", annual_turnover=rng.uniform(5e6, 20e6),
        registration_date=date(2023, 6, 1),
        fraud=True, typology="itc_overclaim", campaign_id=cid,
        role="overclaimer", difficulty=difficulty,
    )
    # harder -> smaller excess, closer to the tolerance band
    excess = (500_000 * (1 - 0.7 * difficulty))
    avail = 120_000.0
    world.ret(t, "2025-03", gstr1_output=100_000, gstr3b_output=100_000,
              itc_claimed=avail, itc_available=avail)
    world.ret(t, "2025-04", gstr1_output=100_000, gstr3b_output=100_000,
              itc_claimed=avail + excess, itc_available=avail)   # overclaim + spike
    world.ret(t, "2025-05", gstr1_output=100_000, gstr3b_output=100_000,
              itc_claimed=avail + excess * 0.9, itc_available=avail)


# ---------------------------------------------------------------------------
# 6. NOVEL HYBRID (held out) — a carousel with the loop broken through legit
#    endpoints. No closed cycle => the deterministic ring detector is silent,
#    and it is withheld from the classifier. Only the anomaly detector, keying
#    on near-equal pass-through value through a cluster of brand-new entities,
#    should surface it. This is the fourth-quadrant proof.
# ---------------------------------------------------------------------------
def novel_hybrid(world: World, cid: str, difficulty: float, legits, **_):
    rng = world.rng
    src, sink = rng.sample(legits, 2)
    n = 4
    shells = [
        world.taxpayer(
            f"Layer Node {cid}-{i+1}", state="Telangana", business_type="Trader",
            annual_turnover=rng.uniform(25e6, 55e6), registration_date=YOUNG_REG,
            fraud=True, typology="novel_hybrid", campaign_id=cid,
            role="layerer", difficulty=difficulty, novel_holdout=True,
        )
        for i in range(n)
    ]
    # Linear pass-through chain: legit -> S0 -> S1 -> S2 -> S3 -> legit.
    # Near-equal values (layering), but NO edge returns to an earlier node.
    chain = [src, *shells, sink]
    val = 2_000_000.0
    for a, b in zip(chain, chain[1:]):
        j = 1.0 - difficulty * 0.3 * rng.random()
        world.invoice(
            a, b, round(val * j, 2), hsn_code=SHELL_HSN,
            invoice_no=f"{cid}-{a.id}-{b.id}",
            fraud=True, typology="novel_hybrid", campaign_id=cid,
            difficulty=difficulty, novel_holdout=True, role="fake_invoice",
        )
    for s in shells:
        _clean_returns(world, s, ["2025-03", "2025-04"], out=rng.uniform(200_000, 300_000))


# ---------------------------------------------------------------------------
# 7. FEATURE-NOVEL HOLDOUT — "dormant conduit" laundering.
#    OLD, established-looking entities (registered years ago, filing cleanly,
#    paying on time) that pass near-equal value straight through: buy X from one
#    legit, sell ~X to another. On the axes the classifier uses to separate KNOWN
#    fraud from legit (recent registration, young counterparties, filing gaps)
#    they look legit -> the classifier tends to MISS them. But pure pass-through
#    (in == out) at a value legit never trades, with degree (1,1) and a single
#    HSN, is a multivariate OUTLIER the legit-only anomaly detector catches.
#    This is the genuine fourth-quadrant: novel in FEATURE space, not just graph.
# ---------------------------------------------------------------------------
def dormant_passthrough(world: World, cid: str, difficulty: float, legits, **_):
    rng = world.rng
    n = 4
    for i in range(n):
        src, sink = rng.sample(legits, 2)
        node = world.taxpayer(
            f"Conduit Holdings {cid}-{i+1}", business_type="Trader",
            annual_turnover=rng.uniform(3e6, 15e6),
            registration_date=date(rng.randint(2017, 2019), rng.randint(1, 12), rng.randint(1, 27)),
            fraud=True, typology="dormant_passthrough", campaign_id=cid,
            role="conduit", difficulty=difficulty, novel_holdout=True,
        )
        val = 3_000_000.0 * (1 - 0.2 * difficulty * rng.random())
        world.invoice(
            src, node, round(val, 2), hsn_code=SHELL_HSN, invoice_no=f"{cid}-in-{i}",
            fraud=True, typology="dormant_passthrough", campaign_id=cid,
            difficulty=difficulty, novel_holdout=True, role="fake_invoice",
        )
        world.invoice(
            node, sink, round(val * rng.uniform(0.995, 1.0), 2), hsn_code=SHELL_HSN,
            invoice_no=f"{cid}-out-{i}", fraud=True, typology="dormant_passthrough",
            campaign_id=cid, difficulty=difficulty, novel_holdout=True, role="fake_invoice",
        )
        _clean_returns(world, node, ["2025-03", "2025-04"], out=rng.uniform(150_000, 250_000))


KNOWN_CAMPAIGNS = [
    ("carousel", carousel),
    ("bill_trader", bill_trader),
    ("missing_trader", missing_trader),
    ("turnover_inflation", turnover_inflation),
    ("itc_overclaim", itc_overclaim),
]
# Held out from the classifier so the anomaly layer has a genuine unknown to
# catch. (dormant_passthrough was promoted to a named 'layering' pattern in
# scam_families.py, per the "one model for all scams" decision.)
HOLDOUT_CAMPAIGNS = [
    ("novel_hybrid", novel_hybrid),               # novel in graph topology
]
