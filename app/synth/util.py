"""GSTIN synthesis with no semantic tells.

The old seed tagged shells with GSTINs like ``07SHELL0100Z0`` — the string
*is* the label. Here every GSTIN, legit or fraudulent, is drawn from the same
structurally-valid distribution so nothing about the identifier leaks fraud.
"""
from __future__ import annotations

import random
import string

# (state_code, state_name) — first two GSTIN digits encode the state.
STATES: list[tuple[str, str]] = [
    ("27", "Maharashtra"),
    ("29", "Karnataka"),
    ("33", "Tamil Nadu"),
    ("07", "Delhi"),
    ("24", "Gujarat"),
    ("36", "Telangana"),
]
STATE_NAME_TO_CODE = {name: code for code, name in STATES}

_ALNUM = string.ascii_uppercase + string.digits


def gen_gstin(rng: random.Random, state_code: str | None = None) -> str:
    """A format-valid 15-char GSTIN: SS + PAN(10) + entity(1) + 'Z' + check(1).

    PAN block is 5 letters + 4 digits + 1 letter. Values are random, so the
    string carries no signal a model could exploit.
    """
    sc = state_code or rng.choice(STATES)[0]
    pan = (
        "".join(rng.choice(string.ascii_uppercase) for _ in range(5))
        + "".join(rng.choice(string.digits) for _ in range(4))
        + rng.choice(string.ascii_uppercase)
    )
    entity = rng.randint(1, 9)
    check = rng.choice(_ALNUM)
    return f"{sc}{pan}{entity}Z{check}"
