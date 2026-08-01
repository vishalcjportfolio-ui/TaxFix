"""The legit economy.

Acyclic *by construction*: trade flows strictly down a tier ladder
(raw -> manufacturer -> wholesaler -> retailer), so any cycle in the final
graph is provably injected — clean ground truth for the ring detector. Returns
are compliant (no overclaim, no output shortfall, no spike). A slice of legit
firms is pushed toward the boundary (high but legal ITC ratio, recent
registration) to give the ML layers meaningful hard negatives.
"""
from __future__ import annotations

from datetime import date

from app.synth.world import World

# Sector -> HSN codes chosen to be rate-safe: none prefix-match the notified-rate
# table or the §17(5) blocked list in checks.py, so legit goods never trip the
# HSN checks. All billed at a clean 18%.
SECTORS = {
    "textiles": ["6203", "5208", "6109"],
    "steel": ["7308", "7326"],
    "plastics": ["3923", "4819"],
    "electricals": ["8544", "8536"],
    "food": ["1905", "2106"],
}
_ALL_HSN = [(s, h) for s, hs in SECTORS.items() for h in hs]

TIER_TYPE = ["Manufacturer", "Wholesaler", "Trader"]
LEGIT_PREFIXES = [
    "Sunrise", "Meridian", "Coastal", "Apex", "Green Valley", "Nimbus", "Orient",
    "Prime", "Vertex", "Zenith", "Summit", "Harbour", "Crest", "Pioneer", "Unity",
    "Delta", "Falcon", "Granite", "Ivory", "Keystone", "Lotus", "Monsoon", "Nova",
    "Opal", "Pearl", "Quartz", "Regal", "Sterling", "Titan", "Umbra",
]
LEGIT_SUFFIX = ["Traders", "Industries", "Enterprises", "Pvt Ltd", "& Co", "Mills",
                "Exports", "Distributors", "Agro", "Supplies"]

PERIODS = ["2025-03", "2025-04", "2025-05", "2025-06"]


def _name(world: World, i: int) -> str:
    p = LEGIT_PREFIXES[i % len(LEGIT_PREFIXES)]
    s = LEGIT_SUFFIX[(i // len(LEGIT_PREFIXES)) % len(LEGIT_SUFFIX)]
    return f"{p} {s}"


def populate(world: World, n_legit: int = 60):
    """Create legit taxpayers, acyclic trade, and clean returns.

    Returns (legits, tiers) where tiers[gstin_obj.id] in {0,1,2}.
    """
    rng = world.rng
    legits: list = []
    tiers: dict[int, int] = {}
    sector_of: dict[int, str] = {}

    for i in range(n_legit):
        tier = i % 3
        turnover = rng.uniform(3_000_000, 120_000_000)
        t = world.taxpayer(
            _name(world, i),
            business_type=TIER_TYPE[tier],
            annual_turnover=round(turnover, 2),
        )
        legits.append(t)
        tiers[t.id] = tier
        sector_of[t.id] = rng.choice(list(SECTORS))

    # ---- Acyclic trade: only lower tier -> higher tier ----
    n_edges = n_legit * 3
    made = 0
    attempts = 0
    while made < n_edges and attempts < n_edges * 6:
        attempts += 1
        s, r = rng.sample(legits, 2)
        if tiers[s.id] >= tiers[r.id]:
            continue
        sec = sector_of[s.id]
        hsn = rng.choice(SECTORS[sec])
        world.invoice(
            s, r,
            round(rng.uniform(40_000, 700_000), 2),
            hsn_code=hsn,
            invoice_date=date(2025, rng.randint(1, 6), rng.randint(1, 27)),
        )
        made += 1

    # ---- Clean returns ----
    # ~20% pushed toward the boundary: high (but legal) ITC ratio + recent reg.
    boundary = set(rng.sample([t.id for t in legits], k=max(1, n_legit // 5)))
    for t in legits:
        base_out = max(t.annual_turnover * 0.18 / 12.0, 40_000)
        prev_itc = None
        for p in PERIODS:
            out = base_out * rng.uniform(0.85, 1.15)
            if t.id in boundary:
                ratio = rng.uniform(0.80, 0.92)        # near, never over, 2B
            else:
                ratio = rng.uniform(0.40, 0.70)
            claimed = out * ratio
            # random-walk ITC but keep month-over-month < 40% (no false spike)
            if prev_itc is not None:
                claimed = min(claimed, prev_itc * 1.35)
            avail = claimed * rng.uniform(1.02, 1.20)   # 2B >= claimed: no overclaim
            world.ret(
                t, p,
                gstr1_output=out, gstr3b_output=out,   # no output shortfall
                itc_claimed=claimed, itc_available=avail,
                filed_late=(rng.random() < 0.08),       # benign late filing (noise)
            )
            prev_itc = claimed

        if t.id in boundary:
            world.labels.add(  # mark boundary negatives so eval can report FP on them
                kind="entity", ref=t.gstin, is_fraud=False, typology=None,
                campaign_id="boundary", difficulty=0.0, novel_holdout=False,
                role="boundary_legit",
            )
    return legits, tiers
