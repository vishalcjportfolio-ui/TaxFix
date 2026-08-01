"""Orchestrate population + campaigns into a corpus + labels sidecar.

CLI:
    python -m app.synth.generator                 # -> gst_admin.db + labels.jsonl, parity report
    python -m app.synth.generator --db sqlite:///./_x.db --seed 23
"""
from __future__ import annotations

import argparse
import random
from datetime import date

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import models
from app.database import Base
from app.synth import campaigns, compliance, population, scam_families
from app.synth.labels import LabelStore
from app.synth.world import World

AS_OF = date(2025, 12, 15)          # matches checks.AS_OF for ageing maths
DIFFICULTY_SWEEP = [0.15, 0.5, 0.85]


def make_session(url: str):
    """Fresh session bound to a given DB url, schema reset."""
    eng = create_engine(
        url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {}
    )
    Base.metadata.drop_all(eng)
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


def generate(
    db,
    *,
    seed: int = 11,
    n_legit: int = 60,
    per_campaign: int = 3,
    include_holdout: bool = True,
    exclude: set[str] | None = None,
    noise: float = 0.0,
) -> LabelStore:
    """`exclude` skips campaigns of the given typologies — lets an evaluation hold
    a family out of TRAINING to prove the anomaly layer still catches it, even
    though the production model knows it.

    `noise` (0..~0.6) jitters monetary values so class distributions OVERLAP,
    instead of the pristine, trivially-separable synthetic data that invites
    overfitting. This is the dataset-realism dial — see app/detection/diagnostics.py.
    """
    exclude = exclude or set()
    rng = random.Random(seed)
    labels = LabelStore()
    world = World(db, rng, labels, AS_OF)

    legits, _tiers = population.populate(world, n_legit)
    compliance.sprinkle(world, legits)

    # Network typologies (+ the anomaly holdout).
    campaign_defs = list(campaigns.KNOWN_CAMPAIGNS)
    if include_holdout:
        campaign_defs += campaigns.HOLDOUT_CAMPAIGNS
    for typ, fn in campaign_defs:
        if typ in exclude:
            continue
        for k in range(per_campaign):
            difficulty = DIFFICULTY_SWEEP[k % len(DIFFICULTY_SWEEP)]
            fn(world, f"{typ}_{k:02d}", difficulty, legits=legits)

    # ITC / HSN / output scam families — many labelled instances each, so the one
    # unified classifier can name every scam type (not just the network shapes).
    for typ, fn in scam_families.SCAM_FAMILY_CAMPAIGNS:
        if typ in exclude:
            continue
        for k in range(per_campaign):
            difficulty = DIFFICULTY_SWEEP[k % len(DIFFICULTY_SWEEP)]
            fn(world, f"{typ}_{k:02d}", difficulty, legits=legits,
               count=max(2, per_campaign - 1))

    db.commit()

    if noise > 0:
        _apply_noise(db, rng, noise)
        db.commit()
    return labels


def _apply_noise(db, rng: random.Random, noise: float) -> None:
    """Jitter invoice + return amounts (lognormal) so feature distributions of
    different classes overlap — a realistic, non-separable dataset."""
    import math
    for inv in db.query(models.Invoice).all():
        f = math.exp(rng.gauss(0.0, noise * 0.5))
        inv.taxable_value = round((inv.taxable_value or 0.0) * f, 2)
        inv.tax_amount = round((inv.tax_amount or 0.0) * f, 2)
    for r in db.query(models.GSTReturn).all():
        for attr in ("gstr1_output_tax", "gstr3b_output_tax",
                     "gstr3b_itc_claimed", "gstr2b_itc_available"):
            v = getattr(r, attr) or 0.0
            setattr(r, attr, round(v * math.exp(rng.gauss(0.0, noise * 0.5)), 2))


# ---------------------------------------------------------------------------
# CLI / parity report
# ---------------------------------------------------------------------------
def _parity_report(db) -> None:
    """Run the existing engine and show every check family fired — proves the
    generative corpus is at least as rich as the hand-written seed."""
    from app.detection import circular_trading
    from app.detection.checks import ALL_CHECKS, Ctx

    ctx = Ctx.load(db)
    fired = {}
    for check in ALL_CHECKS:
        fired[check.__name__] = len(check(ctx))
    rings = circular_trading.detect(ctx.invoices)

    n_tp = db.query(models.Taxpayer).count()
    n_inv = db.query(models.Invoice).count()
    print(f"\nCorpus: {n_tp} taxpayers, {n_inv} invoices")
    print("Check families fired:")
    for name, cnt in fired.items():
        mark = "OK " if cnt else "-- "
        print(f"  [{mark}] {name:32s} {cnt}")
    print(f"  [{'OK ' if rings else '-- '}] circular_trading (graph)        {len(rings)}")
    missed = [n for n, c in fired.items() if not c]
    print(f"\nParity: {len(ALL_CHECKS) - len(missed)}/{len(ALL_CHECKS)} rule checks fire"
          f" + {'ring' if rings else 'NO ring'}.")
    if missed:
        print("  MISSED:", ", ".join(missed))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="sqlite:///./gst_admin.db")
    ap.add_argument("--labels", default="./labels.jsonl")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n-legit", type=int, default=60)
    ap.add_argument("--no-holdout", action="store_true")
    args = ap.parse_args()

    db = make_session(args.db)
    labels = generate(db, seed=args.seed, n_legit=args.n_legit,
                      include_holdout=not args.no_holdout)
    labels.write_jsonl(args.labels)

    fraud = labels.fraud_gstins()
    holdout = labels.holdout_gstins()
    print(f"Generated -> {args.db}")
    print(f"Labels    -> {args.labels}  ({len(labels.rows)} rows, "
          f"{len(fraud)} fraud entities, {len(holdout)} novel-holdout)")
    _parity_report(db)
    db.close()


if __name__ == "__main__":
    main()
