"""Three enforcement agents that ride on the four-layer detection engine.

  detection — rules + trained classifier (KNOWN scams) -> opens cases.
  novelty   — anomaly layer (NOVEL scams) -> opens review cases and runs the
              confirm->learn loop that grows the pattern library.
  drafting  — turns confirmed cases into statutory notices.

`orchestrator.run_cycle` runs all three; the scheduler calls it every interval.
"""
