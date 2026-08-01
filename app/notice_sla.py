"""Statutory reply windows for notices — one source of truth.

Shared by the drafting agent (which stamps `sla_days` onto each notice at
creation) and the notice-lifecycle router (which falls back to this for legacy
rows drafted before the column existed).
"""
from __future__ import annotations

# Reply window (days) by notice type, matched as a substring so the stored
# "DRC-01A (§74 show-cause)" resolves correctly. Order = most specific first.
SLA_DAYS = [("DRC-01C", 7), ("ASMT-10", 30), ("DRC-01A", 30), ("§74", 30)]
DEFAULT_SLA = 15


def sla_days(notice_type: str | None) -> int:
    nt = notice_type or ""
    for needle, days in SLA_DAYS:
        if needle in nt:
            return days
    return DEFAULT_SLA
