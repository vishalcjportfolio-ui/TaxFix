# GST Admin API — AI Compliance Monitoring

FastAPI backend that monitors GST filings for fraud. It combines **deterministic,
auditable detection** (graph algorithms + reconciliation) with **ML** (anomaly
detection) and **LLM** language work (complaint triage).

## Detection engine — 12 checks

All non-graph checks live in `detection/checks.py`; each is a pure function
returning explainable findings. `detection/engine.py` runs them plus circular
trading, writes `Alert` rows (with `priority`, `check_code`, `amount_at_risk`,
and a `details` JSON breakout), and updates per-taxpayer risk scores.

**Critical** (high fraud signal, from return data)
1. `itc_overclaim` — GSTR-3B ITC > GSTR-2B available (DRC-01C trigger)
2. `rule_37_180day` — supplier unpaid > 180 days → reversal + Rule 88B interest
3. `rule_37a_supplier_nonfiling` — supplier filed GSTR-1 but not 3B → buyer reverses
4. `blocked_itc_17_5` — ITC on §17(5) blocked items (cars, food, construction…)
5. `gstr1_vs_3b_output` — GSTR-1 output tax > GSTR-3B paid (underreporting)

**Medium** (compliance risk, from filing patterns)
6. `rule_42_exempt` — full ITC despite exempt supplies → apportionment reversal
7. `section_16_4_timebar` — ITC claimed after the 30-Nov deadline
8. `duplicate_itc` — same invoice claimed twice
9. `missing_irn_einvoice` — ITC without IRN from e-invoice-mandatory supplier

**Pattern-based** (cross-user / longitudinal)
10. `itc_spike` — ITC jump with no matching turnover growth
11. `circular_trading` — carousel rings via NetworkX cycle detection (`circular_trading.py`)
12. `supplier_cancelled` — ITC from a cancelled/suspended GSTIN

`detection/complaint_triage.py` classifies complaints with Claude (rule-based
fallback). Every alert stores the exact figures + invoice list behind it.

## Auth

Login is gated by an HMAC bearer token. `POST /api/auth/login` with
`ADMIN_USERNAME` / `ADMIN_PASSWORD` (default `admin` / `admin123`) returns a
token; all data routes require `Authorization: Bearer <token>`. Not production
IAM — swap for OAuth/JWT before real use.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (use source .venv/bin/activate on *nix)
pip install -r requirements.txt
copy .env.example .env            # SQLite by default — zero setup

python -m app.seed                # seed sample data + run detection
uvicorn app.main:app --reload --port 8010
```

Open http://127.0.0.1:8010/docs for the interactive API.

### Postgres (production data store)

```bash
docker compose up -d              # starts postgres + redis
# then set in .env:
# DATABASE_URL=postgresql+psycopg2://gstadmin:gstadmin@localhost:5432/gst_admin
python -m app.seed
```

### Claude-powered triage (optional)

Set `ANTHROPIC_API_KEY` in `.env`. Without it, complaint triage falls back to a
transparent keyword classifier, so the system runs fully offline.

## Key endpoints

- `POST /api/auth/login` — returns a bearer token (open)
- `GET  /api/dashboard` — headline stats + top-risk taxpayers
- `GET  /api/alerts?priority=critical&check_code=itc_overclaim` — ranked findings
- `GET  /api/alerts/{id}` — full case: alert + taxpayer profile + other alerts
- `PATCH /api/alerts/{id}` — set status (investigating / dismissed / resolved)
- `GET  /api/taxpayers` — registry with risk scores (`?flagged_only=true`, `?q=`)
- `GET  /api/taxpayers/graph/network` — nodes + edges for the trade-graph view
- `GET/POST /api/complaints` — list / file complaints (POST auto-triages)
- `POST /api/detection/run` — re-run the full engine

All except `/api/auth/login` require `Authorization: Bearer <token>`.

## What's mocked vs real

The **algorithms are real** and run on real data structures. The **data is
seeded** (`app/seed.py`) — swap the seed for a GSTN data ingestion pipeline to go
live. The seed deliberately plants a 4-entity carousel, several ITC mismatches,
and one anomalous high-turnover entity so every detector demonstrably fires.
