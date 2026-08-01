"""Pattern classifier — recognises KNOWN fraud typologies from the ego-graph.

Supervised, multiclass over {legit, carousel, bill_trader, missing_trader,
turnover_inflation, itc_overclaim}. Trained only on labelled campaigns, with the
novel-holdout family excluded so it genuinely has never seen it. Outputs a
typology and a probability — it ranks and routes, it never writes the charge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from app.detection.features import FEATURE_COLUMNS


@dataclass
class FraudClassifier:
    model: RandomForestClassifier
    classes_: list[str]

    def predict(self, feats: pd.DataFrame) -> pd.DataFrame:
        X = feats[FEATURE_COLUMNS].to_numpy()
        proba = self.model.predict_proba(X)
        pred = self.model.classes_[proba.argmax(axis=1)]
        legit_idx = list(self.model.classes_).index("legit") if "legit" in self.model.classes_ else None
        fraud_p = 1.0 - proba[:, legit_idx] if legit_idx is not None else proba.max(axis=1)
        return pd.DataFrame(
            {"typology": pred, "fraud_prob": fraud_p},
            index=feats.index,
        )


# Regularised defaults: bounded depth + a floor on leaf size + feature subsampling
# keep the forest from memorising synthetic tells (the overfitting fix). Tune via
# app/detection/diagnostics.py.
DEFAULTS = dict(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=3,
    max_features="sqrt",
)


def build(seed: int = 0, **overrides) -> RandomForestClassifier:
    params = {**DEFAULTS, **overrides}
    return RandomForestClassifier(
        class_weight="balanced_subsample", random_state=seed, n_jobs=-1, **params
    )


def train(feats: pd.DataFrame, y: dict[str, str], *, seed: int = 0, **params) -> FraudClassifier:
    """feats indexed by gstin; y maps gstin -> typology or 'legit'.

    Rows without a label are dropped (e.g. novel-holdout excluded upstream).
    `params` override the regularised DEFAULTS (used by the diagnostics sweep).
    """
    rows = [g for g in feats.index if g in y]
    X = feats.loc[rows, FEATURE_COLUMNS].to_numpy()
    labels = np.array([y[g] for g in rows])
    clf = build(seed, **params)
    clf.fit(X, labels)
    return FraudClassifier(model=clf, classes_=list(clf.classes_))
