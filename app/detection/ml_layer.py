"""ML detection layer — the learned half of the engine.

Loads the persisted classifier + anomaly detector and turns their outputs into
Alert-shaped findings with explicit provenance (`source_layer`, `confidence`).
Two finding kinds:

  * ml_pattern  — the classifier matched a KNOWN fraud typology (ranks/routes).
  * ml_anomaly  — the anomaly detector flags an entity as unlike anything legit;
                  this is the "encountered something new -> flag it as suspicious"
                  signal. If an officer later confirms it, feedback.record() turns
                  it into a labelled example and the next retrain learns it.

Neither writes a charge — both open a case for a human, exactly like the rules.
If no model is on disk, run_ml returns [] and the engine is unaffected.
"""
from __future__ import annotations

from app import models
from app.config import settings
from app.detection import model_store
from app.detection.features import entity_features

CLF_MIN_PROB = 0.60          # only surface confident typology matches
ANOM_BUDGET = 0.05           # flag at most the top 5% most-anomalous per cycle
                             # (bounds review workload; a fixed score cut alone
                             #  does not calibrate across data draws)
_TOP_FEATURES = ["passthrough_ratio", "max_reciprocity", "turnover_velocity",
                 "recent_reg", "counterparty_young_share", "mean_edge_out",
                 "overclaim_gap", "itc_output_ratio"]


def _evidence(feat_row) -> dict:
    return {k: round(float(feat_row[k]), 3) for k in _TOP_FEATURES if k in feat_row}


def run_ml(db, bundle: model_store.Bundle | None = None) -> list[dict]:
    # Gated: off by default so the live engine stays rules-only until enabled,
    # even when trained models are present on disk. An explicitly-passed bundle
    # (offline eval / demos) bypasses the flag.
    if bundle is None and not settings.ml_layer_enabled:
        return []
    bundle = bundle or model_store.load()
    if bundle is None:
        return []
    feats = entity_features(db)
    if feats.empty:
        return []

    preds = bundle.clf.predict(feats)
    scores = bundle.det.score(feats)
    thr = bundle.threshold
    id_of = {t.gstin: t.id for t in db.query(models.Taxpayer).all()}

    # Anomaly is flagged only if it clears the trained floor AND lands in the top
    # ANOM_BUDGET of this cycle's population — bounds officer workload.
    k = max(1, int(round(ANOM_BUDGET * len(scores))))
    budget_gstins = set(scores.sort_values(ascending=False).head(k).index)

    findings: list[dict] = []
    for gstin in feats.index:
        tid = id_of.get(gstin)
        typ = preds.loc[gstin, "typology"]
        prob = float(preds.loc[gstin, "fraud_prob"])
        score = float(scores.loc[gstin])
        exposure = float(feats.loc[gstin, "total_in"] or 0.0)
        ev = _evidence(feats.loc[gstin])

        # Classifier: confident KNOWN-typology match.
        if typ != "legit" and prob >= CLF_MIN_PROB:
            findings.append({
                "check_code": "ml_pattern",
                "priority": "pattern",
                "alert_type": f"ML Pattern — {typ}",
                "severity": "high" if prob >= 0.8 else "medium",
                "title": f"Pattern match: {typ} — {gstin}",
                "description": (
                    f"Classifier matched {gstin} to known typology '{typ}' "
                    f"(confidence {prob:.0%}). Learned from labelled precedent; "
                    f"open for officer confirmation."
                ),
                "taxpayer_id": tid,
                "score": round(prob * 100, 1),
                "amount_at_risk": round(exposure, 2),
                "details": {"source_layer": "classifier", "confidence": round(prob, 3),
                            "typology": typ, "features": ev},
            })

        # Anomaly: novel / suspicious — unlike anything legit, within budget.
        if score > thr and gstin in budget_gstins:
            margin = score - thr
            findings.append({
                "check_code": "ml_anomaly",
                "priority": "pattern",
                "alert_type": "Anomaly — novel pattern",
                "severity": "high",
                "title": f"Suspicious / novel pattern — {gstin}",
                "description": (
                    f"{gstin} is a statistical outlier versus the legitimate "
                    f"population (anomaly score {score:.3f} > {thr:.3f}). No known "
                    f"typology asserted — flagged as NEW for officer review; a "
                    f"confirmation teaches the classifier this pattern."
                ),
                "taxpayer_id": tid,
                "score": round(min(100.0, 70.0 + margin * 30.0), 1),
                "amount_at_risk": round(exposure, 2),
                "details": {"source_layer": "anomaly", "confidence": round(score, 3),
                            "threshold": round(thr, 3),
                            "typology_hint": (typ if typ != "legit" else None),
                            "features": ev},
            })
    return findings
