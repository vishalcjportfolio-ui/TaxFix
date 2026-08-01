"""Persist / load the trained ML layers.

The live engine calls ``load()`` each cycle; if nothing is on disk it returns
None and the ML layer is simply skipped, so detection keeps working before any
model has been trained. ``train.py`` writes the artifacts.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import joblib

_DIR = os.path.join(os.path.dirname(__file__), "_models")
_CLF = os.path.join(_DIR, "classifier.joblib")
_ANOM = os.path.join(_DIR, "anomaly.joblib")
_META = os.path.join(_DIR, "meta.joblib")


@dataclass
class Bundle:
    clf: object          # classifier.FraudClassifier
    det: object          # anomaly.AnomalyDetector
    threshold: float     # anomaly cut (95th legit pct)
    meta: dict           # {"trained_at", "n_train", "n_feedback", "classes"}


def dir_path() -> str:
    return _DIR


def exists() -> bool:
    return os.path.exists(_CLF) and os.path.exists(_ANOM)


# In-process cache: the engine calls load() every cycle and every feedback check,
# but the artifacts change only on save(). Cache the deserialised Bundle and
# re-read only when the files' mtimes change.
_cache: dict = {"key": None, "bundle": None}


def _mtime_key():
    try:
        return (
            os.path.getmtime(_CLF),
            os.path.getmtime(_ANOM),
            os.path.getmtime(_META) if os.path.exists(_META) else 0.0,
        )
    except OSError:
        return None


def save(clf, det, threshold: float, meta: dict) -> None:
    os.makedirs(_DIR, exist_ok=True)
    joblib.dump(clf, _CLF)
    joblib.dump(det, _ANOM)
    joblib.dump({"threshold": threshold, **meta}, _META)
    _cache["bundle"] = None  # invalidate; next load() re-reads the fresh artifacts


def load() -> Bundle | None:
    if not exists():
        return None
    key = _mtime_key()
    if _cache["bundle"] is not None and _cache["key"] == key:
        return _cache["bundle"]
    meta = joblib.load(_META) if os.path.exists(_META) else {"threshold": 0.0}
    bundle = Bundle(
        clf=joblib.load(_CLF),
        det=joblib.load(_ANOM),
        threshold=float(meta.get("threshold", 0.0)),
        meta=meta,
    )
    _cache["key"], _cache["bundle"] = key, bundle
    return bundle
