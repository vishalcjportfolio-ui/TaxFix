"""Ground-truth labels — the honest half of the dataset.

Labels live here, NOT in a DB column, so the detection layers can never read
them. They exist only to (a) train the supervised classifier, (b) hold out
novel fraud families from it, and (c) score every layer.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass
class Label:
    kind: str              # "entity" | "invoice" | "ring"
    ref: str               # gstin | invoice_no | ring_id
    is_fraud: bool
    typology: str | None   # carousel | bill_trader | ... | None for victims
    campaign_id: str | None
    difficulty: float      # 0..1 — how evasive this instance was made
    novel_holdout: bool    # true => withheld from classifier training
    role: str              # shell | mule | beneficiary | victim_buyer | ring | legit


class LabelStore:
    def __init__(self) -> None:
        self.rows: list[Label] = []

    def add(self, **kw) -> None:
        self.rows.append(Label(**kw))

    # -- convenience views -------------------------------------------------
    def entities(self) -> dict[str, Label]:
        """gstin -> entity label (last write wins if an entity is relabeled)."""
        return {r.ref: r for r in self.rows if r.kind == "entity"}

    def typology_map(self, include_holdout: bool = True) -> dict[str, str]:
        """gstin -> typology for fraud entities, else 'legit'. Used as y."""
        out: dict[str, str] = {}
        for r in self.rows:
            if r.kind != "entity":
                continue
            if r.novel_holdout and not include_holdout:
                continue
            out[r.ref] = r.typology if r.is_fraud else "legit"
        return out

    def fraud_gstins(self, include_holdout: bool = True) -> set[str]:
        return {
            r.ref for r in self.rows
            if r.kind == "entity" and r.is_fraud
            and (include_holdout or not r.novel_holdout)
        }

    def holdout_gstins(self) -> set[str]:
        return {r.ref for r in self.rows
                if r.kind == "entity" and r.is_fraud and r.novel_holdout}

    def write_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for r in self.rows:
                fh.write(json.dumps(asdict(r)) + "\n")
