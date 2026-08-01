"""Anomaly detector — flags NOVEL fraud the classifier has never seen.

Fitted on the legit population ONLY (IsolationForest over standardised
features). It has no notion of typology; it simply answers "is this unlike
anything legit?" That is what catches a fraud family absent from the training
labels — the layering / broken-carousel holdout the rules and classifier miss.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.detection.features import FEATURE_COLUMNS


@dataclass
class AnomalyDetector:
    scaler: StandardScaler
    model: IsolationForest

    def score(self, feats: pd.DataFrame) -> pd.Series:
        """Higher = more anomalous (in [0,1]-ish, sign-flipped IsolationForest)."""
        X = self.scaler.transform(feats[FEATURE_COLUMNS].to_numpy())
        # decision_function: higher = more normal. Flip so higher = more anomalous.
        raw = -self.model.decision_function(X)
        return pd.Series(raw, index=feats.index, name="anomaly_score")


def fit(legit_feats: pd.DataFrame, *, contamination: float = 0.02, seed: int = 0) -> AnomalyDetector:
    """Fit on legit rows only. `legit_feats` must contain no fraud entities."""
    scaler = StandardScaler().fit(legit_feats[FEATURE_COLUMNS].to_numpy())
    X = scaler.transform(legit_feats[FEATURE_COLUMNS].to_numpy())
    model = IsolationForest(
        n_estimators=300, contamination=contamination, random_state=seed, n_jobs=-1,
    )
    model.fit(X)
    return AnomalyDetector(scaler=scaler, model=model)
