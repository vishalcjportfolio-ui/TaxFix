"""Train + persist the ML layers.

Training data = a synthetic bootstrap corpus (the generator's labelled economy)
PLUS the human-feedback store (real confirmed/rejected verdicts). The classifier
learns KNOWN typologies; the anomaly detector is fitted on legit rows only. Held-
out families are excluded from the bootstrap so novelty detection has something
genuine to catch — real novelty then arrives through feedback and is folded in on
the next retrain.

CLI:
    python -m app.detection.train            # train on synthetic + feedback, persist
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from app.detection import anomaly, classifier, feedback, model_store
from app.detection.features import FEATURE_COLUMNS, entity_features


# Legit must dominate so the anomaly detector's baseline reflects a real economy
# (fraud is a minority). A tiny legit pool poisons the IsolationForest.
BOOTSTRAP_N_LEGIT = 900
# Enough instances PER typology to close the overfitting gap (see diagnostics.py:
# per_campaign 4 -> CV F1 0.75 / gap 0.22; 12 -> 0.95 / gap 0.04).
BOOTSTRAP_PER_CAMPAIGN = 12
# Overlapping (realistic) distributions so the model can't memorise clean tells.
BOOTSTRAP_NOISE = 0.25


def _bootstrap(seed: int, per_campaign: int, exclude=None, n_legit: int = BOOTSTRAP_N_LEGIT):
    """Generate a synthetic corpus (KNOWN typologies only) and return
    (features_df, y_map, legit_gstins)."""
    from app.synth.generator import generate, make_session

    db = make_session(f"sqlite:///./_train_boot_{seed}.db")
    labels = generate(db, seed=seed, n_legit=n_legit, per_campaign=per_campaign,
                      include_holdout=False, exclude=exclude, noise=BOOTSTRAP_NOISE)
    feats = entity_features(db)

    fraud_typ = {r.ref: r.typology for r in labels.rows
                 if r.kind == "entity" and r.is_fraud}
    y = {g: fraud_typ.get(g, "legit") for g in feats.index}
    legit = [g for g in feats.index if g not in labels.fraud_gstins(include_holdout=True)]
    db.close()
    return feats, y, legit


def _fold_feedback(feats: pd.DataFrame, y: dict, legit: list[str], extra=None):
    """Append feedback rows (feature vectors + verdict labels) supplied in `extra`.

    The caller decides what goes in `extra` (on-disk store, injected demo rows,
    or both), so this stays a pure transform.
    """
    fb = list(extra or [])
    if not fb:
        return feats, y, legit, 0
    rows, idx = [], []
    for i, r in enumerate(fb):
        f = r.get("features") or {}
        if not all(c in f for c in FEATURE_COLUMNS):
            continue
        key = f"fb::{i}::{r.get('gstin','?')}"
        rows.append({c: f[c] for c in FEATURE_COLUMNS})
        idx.append(key)
        y[key] = r["label"]
        if r["label"] == "legit":
            legit.append(key)
    if rows:
        fb_df = pd.DataFrame(rows, index=idx)[FEATURE_COLUMNS]
        feats = pd.concat([feats, fb_df])
    return feats, y, legit, len(rows)


def train_models(seed: int = 11, per_campaign: int = BOOTSTRAP_PER_CAMPAIGN,
                 use_feedback: bool = True, extra_feedback=None, exclude=None):
    """Return (clf, det, threshold, meta).

    use_feedback  -> fold the on-disk feedback store.
    extra_feedback-> additionally fold caller-supplied rows (demo / isolation),
                     without touching disk.
    exclude       -> typologies to leave out of the synthetic bootstrap (eval /
                     loop demo hold-out).
    """
    feats, y, legit = _bootstrap(seed, per_campaign, exclude=exclude)
    n_fb = 0
    if use_feedback or extra_feedback:
        disk = feedback.load() if use_feedback else []
        combined = list(disk) + list(extra_feedback or [])
        feats, y, legit, n_fb = _fold_feedback(feats, y, legit, extra=combined)

    clf = classifier.train(feats, y)
    legit_rows = feats.loc[[g for g in feats.index if g in set(legit)]]
    det = anomaly.fit(legit_rows)
    threshold = float(det.score(legit_rows).quantile(0.95))

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(feats)),
        "n_feedback": int(n_fb),
        "classes": sorted(set(y.values())),
    }
    return clf, det, threshold, meta


def train_and_persist(seed: int = 11, per_campaign: int = BOOTSTRAP_PER_CAMPAIGN,
                      use_feedback: bool = True) -> dict:
    clf, det, threshold, meta = train_models(seed, per_campaign, use_feedback)
    model_store.save(clf, det, threshold, meta)
    return meta


def main() -> None:
    meta = train_and_persist()
    print("Trained + persisted ->", model_store.dir_path())
    for k, v in meta.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
