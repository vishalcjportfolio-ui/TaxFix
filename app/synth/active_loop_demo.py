"""Active-learning loop, end to end and honest.

Story in five phases:
  1. Train a NAIVE model on KNOWN typologies only. It has never seen the
     'dormant_passthrough' family.
  2. A fresh corpus arrives that CONTAINS that new family. The anomaly layer
     flags those entities as suspicious/novel; the classifier cannot name them.
  3. An officer confirms the flags (simulated).
  4. Those confirmations become labelled examples and the model is RETRAINED.
  5. On yet another fresh corpus, the classifier now NAMES the family by itself.

Run:  python -m app.synth.active_loop_demo
"""
from __future__ import annotations

from app.detection import train
from app.detection.features import entity_features
from app.detection.model_store import Bundle
from app.synth.generator import generate, make_session

# Stand-in for "the next unseen scam": a family the model is trained WITHOUT.
NEW_FAMILY = "layering"


def _corpus(url: str, seed: int):
    # Isolate ONE unknown family: no other holdout competes for the review budget.
    db = make_session(url)
    labels = generate(db, seed=seed, n_legit=400, per_campaign=4, include_holdout=False)
    feats = entity_features(db)
    fam = {r.ref for r in labels.rows
           if r.kind == "entity" and r.is_fraud and r.typology == NEW_FAMILY}
    return db, feats, fam


def _bundle(seed, extra_feedback=None, exclude=None) -> Bundle:
    clf, det, thr, meta = train.train_models(
        seed=seed, per_campaign=6, use_feedback=False, extra_feedback=extra_feedback,
        exclude=exclude,
    )
    return Bundle(clf=clf, det=det, threshold=thr, meta=meta)


ANOM_BUDGET = 0.08   # top-k% by anomaly score (bounded review) — matches evaluator


def _residual_flagged(bundle: Bundle, feats) -> set:
    """Anomaly triages the RESIDUAL — what the classifier did NOT already flag —
    then takes the top ANOM_BUDGET of that by score (same rule as the evaluator)."""
    preds = bundle.clf.predict(feats)
    scores = bundle.det.score(feats)
    residual = [g for g in feats.index if preds.loc[g, "fraud_prob"] <= 0.6]
    k = max(1, int(round(ANOM_BUDGET * len(residual))))
    return set(scores.loc[residual].sort_values(ascending=False).head(k).index)


def _metrics(bundle: Bundle, feats, fam):
    preds = bundle.clf.predict(feats)
    flagged = _residual_flagged(bundle, feats)
    dfam = [g for g in fam if g in feats.index]
    n = len(dfam) or 1
    named = sum(1 for g in dfam if preds.loc[g, "typology"] == NEW_FAMILY) / n
    any_fraud = sum(1 for g in dfam if preds.loc[g, "typology"] != "legit"
                    and preds.loc[g, "fraud_prob"] > 0.6) / n
    anom = len(set(dfam) & flagged) / n
    return named, any_fraud, anom, dfam


def main() -> None:
    # 1. naive model — trained on every scam family EXCEPT the new one
    naive = _bundle(seed=11, exclude={NEW_FAMILY})
    print(f"Naive model knows {len(naive.meta['classes'])} classes; "
          f"'{NEW_FAMILY}' is NOT among them.\n")

    # 2. new corpus containing the unseen family
    db2, F2, fam2 = _corpus("sqlite:///./_loop_arrive.db", seed=23)
    named0, fraud0, anom0, dfam2 = _metrics(naive, F2, fam2)
    print(f"NEW family '{NEW_FAMILY}' arrives ({len(dfam2)} entities). Naive model:")
    print(f"  classifier names it:     {named0:>5.0%}   (cannot — no such class)")
    print(f"  classifier flags fraud:  {fraud0:>5.0%}")
    print(f"  anomaly flags suspicious:{anom0:>5.0%}   <-- the 'encountered something new' signal\n")

    # 3. officer confirms the anomaly-flagged entities that are truly the new family
    flagged = [g for g in dfam2 if g in _residual_flagged(naive, F2)]
    confirmations = [
        {"gstin": g, "features": F2.loc[g].to_dict(), "label": NEW_FAMILY,
         "source_layer": "anomaly"}
        for g in flagged
    ]
    print(f"Officer confirms {len(confirmations)} flagged entities as '{NEW_FAMILY}'.")
    print("  -> each becomes a labelled training example (feedback).\n")

    # 4. retrain, still WITHOUT the family in the bootstrap — the only way it can
    # learn 'layering' is from the officer's confirmations
    learned = _bundle(seed=11, extra_feedback=confirmations, exclude={NEW_FAMILY})
    print(f"Retrained. Model now knows: {learned.meta['classes']}\n")

    # 5. brand-new corpus — does the classifier name the family unaided now?
    db3, F3, fam3 = _corpus("sqlite:///./_loop_verify.db", seed=41)
    named1, fraud1, anom1, dfam3 = _metrics(learned, F3, fam3)
    print(f"Fresh corpus ({len(dfam3)} '{NEW_FAMILY}' entities). Retrained model:")
    print(f"  classifier names it:     {named1:>5.0%}   (learned from confirmations)")
    print(f"  classifier flags fraud:  {fraud1:>5.0%}")
    print(f"  anomaly flags suspicious:{anom1:>5.0%}\n")

    print("=" * 60)
    print(f"BEFORE -> AFTER  (classifier names '{NEW_FAMILY}' unaided):")
    print(f"   {named0:>4.0%}  ->  {named1:>4.0%}")
    print("The loop closed: novelty detected -> confirmed -> learned.")
    db2.close()
    db3.close()


if __name__ == "__main__":
    main()
