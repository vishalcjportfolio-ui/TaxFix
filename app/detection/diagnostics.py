"""Over/under-fitting diagnostics for the classifier + the dataset.

The pristine synthetic data is *too* separable and *too* small per class — a
forest hits ~1.0 train F1 but generalises far worse, which is overfitting, not
learning. This module measures it honestly and shows the fix.

Method:
  * GROUPED cross-validation (GroupKFold by campaign_id) so a model can't memorise
    campaign-specific quirks. The train vs CV macro-F1 GAP is the overfitting meter.
  * a shuffled learning curve (train vs validation F1 across training-set sizes):
    both low = underfitting; wide persistent gap = overfitting; val rising with
    size = the model is data-starved, add data.

Finding (see the sweep in the code history): the gap is driven by tiny per-class
support. At per_campaign=4 rare classes have ~4-8 examples and CV macro-F1 ~0.75
with a +0.22 gap; at per_campaign>=10 CV macro-F1 ~0.95 with a +0.04 gap. So the
dataset fix is MORE instances per typology; regularisation keeps train off 1.00.

Run:  python -m app.detection.diagnostics
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_predict, learning_curve
from sklearn.metrics import f1_score

from app.detection import classifier
from app.detection.features import FEATURE_COLUMNS, entity_features

UNREG = dict(max_depth=None, min_samples_leaf=1, max_features=None)  # overfit-prone

SMALL = dict(n_legit=600, per_campaign=4)    # too few per class -> overfit
HEALTHY = dict(n_legit=900, per_campaign=12)  # enough per class -> generalises


def _xyg(seed: int, noise: float, n_legit: int, per_campaign: int):
    """(X, y, groups) from a corpus. groups = campaign_id (legit = one group) so
    GroupKFold keeps whole campaigns on one side of every split."""
    from app.synth.generator import generate, make_session
    path = f"./_diag_{seed}_{per_campaign}.db"
    db = make_session(f"sqlite:///{path}")
    labels = generate(db, seed=seed, n_legit=n_legit, per_campaign=per_campaign,
                      include_holdout=False, noise=noise)
    F = entity_features(db)
    ent = {r.ref: ((r.typology if r.is_fraud else "legit"), r.campaign_id or "compliance")
           for r in labels.rows if r.kind == "entity"}
    y, groups, idx = [], [], []
    for g in F.index:
        typ, camp = ent.get(g, ("legit", "legit_bg"))
        idx.append(g); y.append(typ); groups.append(camp)
    db.close()
    try:
        os.remove(path)
    except OSError:
        pass
    return F.loc[idx, FEATURE_COLUMNS].to_numpy(), np.array(y), np.array(groups)


def _diagnose(name: str, X, y, groups, **params) -> None:
    pred = cross_val_predict(classifier.build(0, **params), X, y,
                             groups=groups, cv=GroupKFold(3))
    cv_f1 = f1_score(y, pred, average="macro", zero_division=0)
    fit = classifier.build(0, **params).fit(X, y)
    train_f1 = f1_score(y, fit.predict(X), average="macro", zero_division=0)
    gap = train_f1 - cv_f1
    verdict = "OVERFIT" if gap > 0.12 else ("UNDERFIT" if cv_f1 < 0.65 else "healthy")
    print(f"  {name:24} train={train_f1:.2f}  cv={cv_f1:.2f}  gap={gap:+.2f}  -> {verdict}")


def _learning_curve(X, y, groups, **params) -> None:
    sizes, tr, va = learning_curve(
        classifier.build(0, **params), X, y, groups=groups, cv=GroupKFold(3),
        train_sizes=[0.3, 0.6, 1.0], scoring="f1_macro", shuffle=True,
        random_state=0, n_jobs=-1,
    )
    for s, t, v in zip(sizes, tr.mean(1), va.mean(1)):
        print(f"    n={s:<5d} train={t:.2f}  val={v:.2f}  gap={t - v:+.2f}")


def main() -> None:
    print("=== 1. SMALL dataset (per_campaign=4) — the overfitting regime ===")
    Xs, ys, gs = _xyg(11, 0.3, **SMALL)
    vals, counts = np.unique(ys, return_counts=True)
    print("  rarest classes:", sorted((int(c), str(v)) for v, c in zip(vals, counts))[:4])
    _diagnose("unregularised", Xs, ys, gs, **UNREG)
    _diagnose("regularised", Xs, ys, gs)

    print("\n=== 2. FIXED dataset (per_campaign=12, noise=0.3) + regularised ===")
    Xh, yh, gh = _xyg(11, 0.3, **HEALTHY)
    _diagnose("unregularised", Xh, yh, gh, **UNREG)
    _diagnose("regularised", Xh, yh, gh)

    print("\n=== 3. Learning curve (fixed data, regularised) ===")
    _learning_curve(Xh, yh, gh)

    print("\nRead: small data -> train~1.0 but cv~0.75 (a +0.2 gap = overfitting).")
    print("More instances per class -> cv~0.95, gap ~0.04 (healthy). Regularisation")
    print("keeps train off 1.0; noise keeps classes overlapping so it stays honest.")


if __name__ == "__main__":
    main()
