"""Human-review feedback store — the loop that lets the ML learn on the job.

When an officer confirms or rejects an ML-sourced alert, we persist the flagged
entity's feature vector plus the verdict as a new labelled example. Retraining
folds these real labels into the training set, so a pattern the system first met
as merely "suspicious/novel" becomes a KNOWN typology the classifier can name.

Stored as JSONL so it is append-only and auditable — every training signal has a
timestamp and the case it came from.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from app.detection.model_store import dir_path

_PATH = os.path.join(dir_path(), "feedback.jsonl")


def path() -> str:
    return _PATH


def record(gstin: str, features: dict, label: str, *, source_layer: str,
           case_id: int | None = None) -> None:
    """Append one labelled example. `label` is a typology or 'legit'."""
    os.makedirs(dir_path(), exist_ok=True)
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "gstin": gstin,
        "features": features,
        "label": label,
        "source_layer": source_layer,
        "case_id": case_id,
    }
    with open(_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def load() -> list[dict]:
    if not os.path.exists(_PATH):
        return []
    out = []
    with open(_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def count() -> int:
    return len(load())
