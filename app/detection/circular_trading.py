"""Circular-trading / bill-trading (carousel fraud) detection.

We model the invoice book as a directed graph: an edge A -> B means A billed
(sold to) B. Genuine supply chains flow one direction; circular trading creates
*cycles* (A -> B -> C -> A) whose only purpose is to inflate turnover and pass
on fake Input Tax Credit. We surface those cycles and score them.
"""
from __future__ import annotations

import networkx as nx

# Cycles longer than this are rarely meaningful trading rings and blow up runtime.
MAX_CYCLE_LEN = 6
# A real carousel round-trips large sums; ignore small incidental loops.
MIN_RING_VALUE = 1_000_000.0
# Carousel edges carry near-equal value; genuine two-way trade does not.
MIN_BALANCE = 0.5
# Don't emit weak findings.
MIN_SCORE = 40.0


def build_graph(invoices) -> nx.DiGraph:
    """invoices: iterable of objects with supplier_id, recipient_id, taxable_value, tax_amount."""
    g = nx.DiGraph()
    for inv in invoices:
        if inv.supplier_id is None or inv.recipient_id is None:
            continue
        if inv.supplier_id == inv.recipient_id:
            continue
        if g.has_edge(inv.supplier_id, inv.recipient_id):
            g[inv.supplier_id][inv.recipient_id]["value"] += inv.taxable_value
            g[inv.supplier_id][inv.recipient_id]["tax"] += inv.tax_amount
            g[inv.supplier_id][inv.recipient_id]["count"] += 1
        else:
            g.add_edge(
                inv.supplier_id,
                inv.recipient_id,
                value=inv.taxable_value,
                tax=inv.tax_amount,
                count=1,
            )
    return g


def _cycle_value(g: nx.DiGraph, cycle: list[int]) -> tuple[float, float]:
    """Total taxable value and the 'balance ratio' of a cycle.

    A tight carousel moves roughly the same money around the loop, so the min
    edge value / max edge value is close to 1. That ratio is a strong signal.
    """
    edges = list(zip(cycle, cycle[1:] + cycle[:1]))
    values = [g[u][v]["value"] for u, v in edges]
    total = sum(values)
    balance = (min(values) / max(values)) if max(values) > 0 else 0.0
    return total, balance


def detect(invoices) -> list[dict]:
    """Return a list of suspected trading rings, each with members and a score."""
    g = build_graph(invoices)
    rings: list[dict] = []
    seen: set[frozenset[int]] = set()

    for cycle in nx.simple_cycles(g, length_bound=MAX_CYCLE_LEN):
        if len(cycle) < 2:
            continue
        key = frozenset(cycle)
        if key in seen:
            continue
        seen.add(key)

        total, balance = _cycle_value(g, cycle)
        # Filter incidental loops: a carousel is high-value AND tightly balanced.
        if total < MIN_RING_VALUE or balance < MIN_BALANCE:
            continue

        # Score: longer, tighter, higher-value rings score higher.
        length_factor = min(len(cycle) / MAX_CYCLE_LEN, 1.0)
        value_factor = min(total / 5_000_000, 1.0)  # cap at ₹50L round-trip
        score = round(100 * (0.5 * balance + 0.3 * value_factor + 0.2 * length_factor), 1)
        if score < MIN_SCORE:
            continue

        rings.append(
            {
                "members": cycle,
                "length": len(cycle),
                "total_value": round(total, 2),
                "balance_ratio": round(balance, 3),
                "score": score,
            }
        )

    rings.sort(key=lambda r: r["score"], reverse=True)
    return rings
