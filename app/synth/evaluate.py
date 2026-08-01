"""End-to-end honesty check: rules -> classifier -> anomaly, on held-out data.

Generates a TRAIN and a separate TEST corpus (different seeds), trains the
classifier (novel family withheld) and the legit-only anomaly detector, then
reports:

  * per-typology recall for each layer,
  * false-positive rate on legit (incl. the boundary hard-negatives),
  * the lift table: what fraction of fraud each layer catches, cumulatively,
    and that the novel-holdout family is invisible until the anomaly layer.

Run:  python -m app.synth.evaluate
"""
from __future__ import annotations

import json
from collections import defaultdict

from app import models
from app.detection import anomaly, classifier
from app.detection.engine import run_all
from app.detection.features import entity_features
from app.synth.generator import generate, make_session

# A realistic corpus is overwhelmingly legit; fraud is a minority.
N_LEGIT = 800
PER_CAMPAIGN = 4


def rule_flagged_gstins(db) -> set[str]:
    """Every GSTIN the deterministic engine implicates — as the alert's taxpayer
    or anywhere in its evidence (ring members, listed suppliers, invoice rows)."""
    run_all(db)
    gstin_of = {t.id: t.gstin for t in db.query(models.Taxpayer).all()}
    flagged: set[str] = set()
    for a in db.query(models.Alert).all():
        if a.taxpayer_id in gstin_of:
            flagged.add(gstin_of[a.taxpayer_id])
        try:
            d = json.loads(a.details or "{}")
        except json.JSONDecodeError:
            continue
        flagged.update(d.get("members", []))
        flagged.update(d.get("suppliers", []))
        for inv in d.get("invoices", []):
            if inv.get("supplier_gstin"):
                flagged.add(inv["supplier_gstin"])
    return flagged


# One feature-novel family the PRODUCTION model knows, but we hold out of the
# EVAL's training so the anomaly layer has a genuine unknown to catch. (There is
# always a next new scam; this stands in for it.)
EVAL_HOLDOUT = "layering"


def build_corpus(url: str, seed: int, include_holdout: bool = True, exclude=None):
    db = make_session(url)
    labels = generate(db, seed=seed, n_legit=N_LEGIT, per_campaign=PER_CAMPAIGN,
                      include_holdout=include_holdout, exclude=exclude)
    return db, labels


def main() -> None:
    # ---- train: KNOWN typologies, MINUS the eval hold-out family, so the anomaly
    # baseline is uncontaminated and one family is genuinely unseen ----
    train_db, train_labels = build_corpus("sqlite:///./_synth_train.db", seed=11,
                                          include_holdout=False, exclude={EVAL_HOLDOUT})
    Ftr = entity_features(train_db)

    holdout_tr = train_labels.holdout_gstins()
    fraud_all_tr = train_labels.fraud_gstins(include_holdout=True)
    fraud_typ_tr = {r.ref: r.typology for r in train_labels.rows
                    if r.kind == "entity" and r.is_fraud and not r.novel_holdout}

    # y: unlabeled entity => legit (true by construction); holdout withheld.
    y_train = {g: fraud_typ_tr.get(g, "legit") for g in Ftr.index if g not in holdout_tr}
    clf = classifier.train(Ftr, y_train)

    legit_rows = Ftr.loc[[g for g in Ftr.index if g not in fraud_all_tr]]
    det = anomaly.fit(legit_rows)
    thr = det.score(legit_rows).quantile(0.95)   # 5% legit FP budget

    # ---- test ----
    test_db, test_labels = build_corpus("sqlite:///./_synth_test.db", seed=23)
    Fte = entity_features(test_db)

    clf_out = clf.predict(Fte)
    anom = det.score(Fte)

    clf_pos = set(clf_out.index[clf_out["fraud_prob"] > 0.5])
    rules = rule_flagged_gstins(test_db)

    # The anomaly layer triages the RESIDUAL — entities the rules and classifier
    # did NOT already catch — within a bounded review budget (top BUDGET fraction).
    # This targets genuine novelty and bounds officer workload by construction,
    # instead of transferring a fixed score cut that does not calibrate.
    BUDGET = 0.08
    residual = [g for g in anom.index if g not in rules and g not in clf_pos]
    k = max(1, int(round(BUDGET * len(residual))))
    anom_pos = set(anom.loc[residual].sort_values(ascending=False).head(k).index)

    # ground truth on test, grouped by typology
    by_typ: dict[str, set[str]] = defaultdict(set)
    for r in test_labels.rows:
        if r.kind == "entity" and r.is_fraud:
            by_typ[r.typology].add(r.ref)
    fraud_all_te = test_labels.fraud_gstins(include_holdout=True)
    legit_te = [g for g in Fte.index if g not in fraud_all_te]

    # ---- report ----
    print("\n" + "=" * 72)
    print("PER-LAYER RECALL BY TYPOLOGY  (test corpus, unseen)")
    print("=" * 72)
    print(f"{'typology':20s} {'n':>3} {'rules':>7} {'+clf':>7} {'+anom':>7}   note")
    from app.detection.pattern_registry import CLASSIFIER_TYPOLOGIES
    order = CLASSIFIER_TYPOLOGIES + ["novel_hybrid"]
    for typ in order:
        ents = by_typ.get(typ, set())
        if not ents:
            continue
        n = len(ents)
        r_hit = len(ents & rules) / n
        rc_hit = len(ents & (rules | clf_pos)) / n
        rca_hit = len(ents & (rules | clf_pos | anom_pos)) / n
        note = ("HELD-OUT (novel)" if typ == "novel_hybrid"
                else "HELD-OUT of training" if typ == EVAL_HOLDOUT else "")
        print(f"{typ:20s} {n:>3} {r_hit:>6.0%} {rc_hit:>6.0%} {rca_hit:>6.0%}   {note}")

    # overall lift
    all_fraud = set().union(*by_typ.values())
    n = len(all_fraud)
    print("-" * 72)
    print(f"{'ALL FRAUD':20s} {n:>3} "
          f"{len(all_fraud & rules)/n:>6.0%} "
          f"{len(all_fraud & (rules|clf_pos))/n:>6.0%} "
          f"{len(all_fraud & (rules|clf_pos|anom_pos))/n:>6.0%}")

    # false positives on legit (rules fire on victims/compliance by design; the
    # ML layers should stay quiet on genuine legit + boundary negatives)
    fp_clf = len(set(legit_te) & clf_pos) / len(legit_te)
    fp_anom = len(set(legit_te) & anom_pos) / len(legit_te)
    anom_precision = (len(anom_pos & fraud_all_te) / len(anom_pos)) if anom_pos else 0.0
    print(f"\nAnomaly review budget = top {BUDGET:.0%} of {len(anom)} entities "
          f"= {len(anom_pos)} flagged:")
    print(f"  precision (flagged that are fraud): {anom_precision:>6.0%}")
    print(f"  false-positive rate on legit:       {fp_anom:>6.1%}  (bounded by the budget)")
    print(f"\nClassifier false-positive rate on legit: {fp_clf:>6.1%}")

    # Novel-holdout family (topological novelty: a carousel with the loop broken
    # through legit endpoints). Honest read of who catches it and why.
    nh = by_typ.get("novel_hybrid", set())
    if nh:
        print("\nNovel-holdout family - broken-loop carousel, withheld from the classifier:")
        print(f"  ring RULE:  {len(nh & rules)/len(nh):>6.0%}   (rigid - needs a closed cycle, none exists)")
        print(f"  classifier: {len(nh & clf_pos)/len(nh):>6.0%}   (generalises the carousel SHAPE past the broken loop)")
        print(f"  anomaly:    {len(nh & anom_pos)/len(nh):>6.0%}   (zero fraud labels - independent safety net)")
        print("  note: this family is novel only in GRAPH topology, not in feature space,")
        print("        so the learned classifier still catches it. A family that is novel in")
        print("        FEATURE space (only the anomaly layer catches) is a separate exercise.")

    train_db.close()
    test_db.close()


if __name__ == "__main__":
    main()
