# Synthetic Fraud-Network Generator + 4-Layer Detection

**Goal:** replace the hand-placed `app/seed.py` fixture with a *generative* fraud
economy that (a) looks like a real GSTN filing corpus, (b) carries honest
ground-truth labels, and (c) feeds four independently-auditable detection layers.
This is the piece that makes the demo defensible: no single black box makes an
accusation — statute charges, humans decide, models only rank.

---

## Three enforcement agents (app/agents/)

The four-layer engine is driven by three agents (scheduler runs all three each
cycle via `agents/orchestrator.py`):

- **detection** (`agents/detection.py`) — rules + trained classifier (KNOWN
  scams). Owns every high-risk alert except the anomaly layer's; opens a case per
  flag citing the provision.
- **novelty** (`agents/novelty.py`) — the anomaly layer (NOVEL scams). Opens a
  review case per `ml_anomaly` flag and runs the confirm→learn loop: once
  `LEARN_THRESHOLD` new officer verdicts accrue it retrains so the pattern
  becomes a named typology. Dormant while `ml_layer_enabled` is false (no anomaly
  alerts exist to review).
- **drafting** (`agents/drafting.py`) — turns high-priority / escalated cases
  into statutory notices (ASMT-10 / DRC-01C / §74 DRC-01A), LLM or template,
  stored in the new `notices` table.

Endpoints: `GET /api/agents` (the three + last-run), `POST /api/agents/{key}/run-now`,
`GET /api/agents/notices`. Scheduler `last_agents` carries each agent's last result.

---

## Unified pattern library (all scams as one model)

Per the "one model for all scams" decision, the classifier is trained to NAME
every scam family, not just the network shapes. The canonical catalog lives in
`app/detection/pattern_registry.py` and is served at `GET /api/agents/patterns`.
**20 patterns**, 16 of them trainable classifier typologies:

- **network**: carousel, bill_trader (fake invoicing), missing_trader,
  turnover_inflation, fan_in_hub, layering, value_manipulation, itc_overclaim
- **itc**: blocked_credit, duplicate_itc, timebar_itc, missing_irn,
  supplier_cancelled_itc
- **hsn**: hsn_misclassification, hsn_suppression
- **output**: output_suppression
- **filing** (rule-only, listed not trained): unpaid_180, exempt_apportionment,
  supplier_nonfiling, itc_spike

The **deterministic rules stay in place** as the legal-evidence layer (an HSN
mismatch is a fact you cite; the ML gives a unified scam label on top and is the
substrate the anomaly→learn loop extends). Scam-family training data comes from
`app/synth/scam_families.py`; features carry per-entity scam-signal aggregates
(`app/detection/features.py`) so one model can discriminate them.

Measured (train excludes one family — `layering` — to prove the anomaly layer;
the deployed model knows all 16):

| layer | fraud caught | notes |
|---|---|---|
| rules | 55% | |
| + classifier | 95% | every KNOWN typology at ~100% recall, 0% legit FP |
| + anomaly | 100% | catches the held-out `layering` (rules 0 / clf 0 / anomaly 100) |

Anomaly triages the residual at an 8% budget: ~21% precision, ~6% bounded legit
FP. Active-loop demo (`app/synth/active_loop_demo.py`): a model that never saw
`layering` → anomaly surfaces ~33% of it → officer confirms → retrain →
classifier names it **0% → 100%**.

Two more honest findings from this pass:
- **Base rate matters**: the bootstrap must be legit-dominated (`BOOTSTRAP_N_LEGIT
  = 800`) or the anomaly detector's baseline is poisoned by a fraud-heavy corpus.
- **Budget contention**: with two unknown families in the residual, the more
  anomalous one crowds the budget; the loop demo isolates one unknown at a time.

---

## Status — implemented (full four-layer loop, live)

Built and runnable (`.venv`):

```
app/synth/     util.py labels.py world.py population.py campaigns.py
               compliance.py generator.py evaluate.py active_loop_demo.py
app/detection/ features.py classifier.py anomaly.py model_store.py
               train.py ml_layer.py feedback.py   + engine.py fusion
app/routers/   agents.py  (/api/agents/ml, /api/agents/retrain)
               investigations.py  (feedback capture on case verdict)
```

Commands:
- `python -m app.synth.generator` → corpus + `labels.jsonl`, **13/13 rule parity**.
- `python -m app.detection.train` → trains classifier + legit-only anomaly
  detector on a synthetic bootstrap **+ the human-feedback store**, persists to
  `app/detection/_models/`.
- `python -m app.synth.evaluate` → per-layer recall on an unseen TEST corpus.
- `python -m app.synth.active_loop_demo` → the confirm→learn loop, before/after.

**Measured (realistic base rate: ~800 legit, fraud a minority):**

| layer added | fraud caught (all typologies) |
|---|---|
| rules only | 56% |
| + classifier | 78% |
| + anomaly | 100% |

- Classifier legit false-positive: **0.0%**.
- Anomaly triages the **residual** (what rules+classifier missed) within an **8%
  review budget**: **5.7% legit FP (bounded)**, 26% precision — 1-in-4 of the
  hardest unseen cases is real novel fraud, and every dismissal feeds the loop.

**The genuine fourth quadrant.** `dormant_passthrough` (old, clean-filing
conduits doing pure pass-through) is caught by **rules 0% / classifier 0% /
anomaly 100%** — a family *only* the anomaly layer sees, novel in feature space,
not just topology. (`novel_hybrid`, novel only in graph topology, is still caught
by the classifier at 100% — reported honestly, not as an anomaly-only win.)

**Closed loop (active learning), verified end to end:** a naive model that never
saw `dormant_passthrough` → anomaly flags it 100% as *suspicious/novel* →
officer confirms → `feedback.record()` → retrain → the classifier now **names it
unaided, 0% → 100%**.

### Over/under-fitting — measured and fixed (`app/detection/diagnostics.py`)

The pristine per-typology "100%" was a red flag: too-clean, too-small data.
`diagnostics.py` measures it with GroupKFold-by-campaign CV (so a model can't
memorise campaign quirks) + a shuffled learning curve:

| dataset | train macro-F1 | grouped-CV macro-F1 | gap |
|---|---|---|---|
| per_campaign=4 (rare classes ~4-8 samples) | 1.00 | 0.75 | +0.25 OVERFIT |
| per_campaign=12 + noise 0.3 + regularised | 1.00 | **0.95** | +0.05 healthy |

Root cause = **too few instances per class** (data scarcity), not model spec —
the learning curve's val F1 *rises* with data (0.88→0.92). Fixes, now the
production defaults: `train.BOOTSTRAP_PER_CAMPAIGN=12` (+`BOOTSTRAP_NOISE=0.25`
so class distributions overlap) and a **regularised** forest
(`classifier.DEFAULTS`: max_depth=12, min_samples_leaf=3, max_features="sqrt")
that keeps train off 1.00. `generator.generate(noise=…)` jitters money amounts;
`classifier.build/train(**params)` exposes the knobs the sweep tunes.

### Honest calibration findings (kept, not smoothed over)

1. A **fixed anomaly score threshold does not transfer** across data draws — a
   95th-pct cut from the train corpus gave **27% FP** on a fresh corpus. Fix: a
   **bounded review budget** (top-k% of the batch) everywhere — deployable and
   bounds officer workload by construction. Live layer uses `ANOM_BUDGET`.
2. The anomaly layer is pointed at the **residual** (entities rules+classifier
   did not already flag), which is its actual job and keeps precision meaningful.
3. An early guess that FP was driven by legit *endpoints of fraud chains* was
   **checked and falsified** (0 adjacent) — dropped rather than shipped.

### Live wiring

- `engine.run_all` fuses `ml_layer.run_ml` after the rules. **Gated by
  `ml_layer_enabled` (config, default `false`)**: even with trained models on
  disk the engine stays rules-only until the flag is set in `.env` — same opt-in
  pattern as the LLM backend. Also guarded: no model ⇒ no findings. Offline eval
  / demos pass an explicit `bundle`, which bypasses the flag. ML alerts carry
  `check_code ∈ {ml_pattern, ml_anomaly}` and `details.source_layer`/`confidence`.
  `GET /api/agents/ml` reports `enabled` alongside model + feedback status.
- `PATCH /api/investigations/{id}` to resolved/escalated (confirm) or closed
  (reject) on an ML-sourced case records a labelled example; `POST
  /api/agents/retrain` folds it in. `GET /api/agents/ml` shows model + pending
  feedback.

---

## 1. Why the current seed can't survive a jury

`seed.py` hand-places one entity per loophole and tags shells with GSTINs like
`07SHELL0100Z0`. Two fatal problems for a real demo:

1. **Label leakage.** `"SHELL"` in the GSTIN *is* the label. Any classifier
   trained on this learns "the string SHELL means fraud," not fraud behaviour.
2. **No negatives near the boundary.** Legit firms never do anything
   fraud-*adjacent* (a legit late payment, a legit two-way trade), so precision
   and recall are meaningless — everything separates trivially.

An honest dataset injects fraud through **mechanisms**, never through a tell,
and lets legit behaviour brush up against the boundary.

---

## 2. The four layers and what each consumes

| Layer | Question it answers | Trained/defined on | Output |
|-------|--------------------|--------------------|--------|
| **Rules** (deterministic) | "Which statute is broken?" | `checks.py` — 12 checks, cite CGST provisions | Alert + legal_provision, 100% explainable |
| **Pattern classifier** (known fraud) | "Does this entity's ego-graph match a *known* typology?" | Labeled campaigns (carousel, bill-trader, missing-trader…) | typology + probability |
| **Anomaly detector** (novel fraud) | "Is this unlike anything legit?" | **legit population only** | novelty score, no typology |
| **Agent** (explanation) | "Explain this in English an officer can act on" | Outputs of the three above + statute text | Draft notice, plain-language rationale |

Design rule: **the classifier and anomaly detector never write the charge.**
They *rank and route*. A case only becomes actionable when a rule fires or a
human confirms. That is the line that survives cross-examination.

The generator must therefore emit, per run:
- a realistic operational corpus (writes to the existing `Taxpayer` / `Invoice`
  / `GSTReturn` tables — detectors see exactly what production sees), **and**
- a **labels sidecar** (`labels.jsonl`) that the detectors never read, used only
  for training the classifier, holding out novel families, and scoring.

---

## 3. Module layout

```
app/synth/
  population.py    # legit background: sectors, tiers, acyclic supply DAG, filings
  campaigns.py     # one injector class per fraud typology
  generator.py     # orchestrates population + campaigns -> DB + labels sidecar
  labels.py        # ground-truth schema + writer (NOT a DB column)
  features.py      # entity + ego-graph feature extraction (shared by both models)
app/detection/
  classifier.py    # supervised known-fraud model
  anomaly.py       # legit-only novelty detector (IsolationForest / LOF)
  engine.py        # fuses rules + classifier + anomaly, tags provenance on each Alert
```

`features.py` is shared on purpose: the classifier and the anomaly detector must
see the **same** feature vector so their disagreement is meaningful ("known-clean
but highly anomalous" = the novel-fraud quadrant).

---

## 4. Population model (`population.py`)

Produce a legit economy that is **acyclic by construction** so that any cycle in
the final graph is provably injected (clean ground truth for the ring detector).

- **Sectors** with characteristic HSN sets, margin bands, and turnover
  distributions (log-normal). e.g. textiles (HSN 62xx), auto-parts, pharma.
- **Tiers**: raw → manufacturer → wholesaler → retailer. Edges only flow
  down-tier ⇒ DAG. (The current seed already does this with `tiers`; formalize it.)
- **Turnover** drives the e-invoice threshold (>₹5cr ⇒ IRN mandatory) exactly as
  `models.Taxpayer.annual_turnover` implies — so legit big vendors *do* carry IRNs.
- **Filing behaviour** per entity drawn from a regularity parameter: most file
  GSTR-1/3B on time; a realistic minority file late or skip a month **without
  being fraudulent** (these are the hard negatives).
- **GSTINs** generated with a valid structural format (state code + PAN block +
  entity + checksum-shaped char). No semantic tells, ever.

Knob: `n_legit`, `sector_mix`, `noise_level` (how many legit firms wander toward
the boundary).

---

## 5. Campaign injectors (`campaigns.py`)

Each campaign is a class that stitches a subgraph into the population and returns
label records. Every campaign takes a **difficulty ∈ [0,1]** knob — this is the
demo's most important dial (see §7).

| Campaign | Mechanism it simulates | Maps to rule | Difficulty affects |
|----------|-----------------------|--------------|--------------------|
| `Carousel` (MTIC) | N shells round-trip near-equal value A→B→C→A | `circular_trading` | ring size, balance tightness, value jitter, split across periods |
| `BillTrader` | one shell fan-outs fake invoices (no goods) to many buyers, claims/ passes ITC | itc_overclaim, no-supply | buyer count, mixing real trades in |
| `MissingTrader` | register → bill large → never file 3B → cancel/disappear | rule_37A, cancelled-supplier | dormancy gap, how fast it vanishes |
| `TurnoverInflation` | mutual invoicing to inflate turnover for credit/tender eligibility | circular / spike | reciprocity, value symmetry |
| `ITCOverclaim` | 3B ITC ≫ 2B available | itc_overclaim | overclaim ratio |
| `NovelHybrid` | **held out** — e.g. carousel that breaks the loop through a legit mule mid-ring so no single cycle closes | *nothing by design* | this is the anomaly detector's exam |

`NovelHybrid` is the linchpin: it is **never shown to the classifier** and is
constructed so the deterministic cycle check does **not** fire (the loop is
broken by routing one leg through a genuine firm across two months). If your
anomaly detector catches it and rules+classifier miss it, you have *proven* the
fourth quadrant is real — that's the slide that wins the room.

---

## 6. Ground-truth schema (`labels.py`)

Written to `labels.jsonl`, one row per labeled object, **outside the DB tables**:

```json
{
  "kind": "entity" | "invoice" | "ring",
  "ref": "<gstin | invoice_no | ring_id>",
  "is_fraud": true,
  "typology": "carousel",
  "campaign_id": "carousel_003",
  "difficulty": 0.7,
  "novel_holdout": false,
  "role": "shell" | "mule" | "beneficiary" | "victim_buyer"
}
```

`role` matters: a **victim buyer** who unknowingly claimed ITC from a fraudulent
supplier is *not* fraud — the label lets you measure that your system doesn't
punish victims, which is a real fairness argument in front of a tribunal.

---

## 7. The difficulty dial (why the demo is honest)

Run the generator across a difficulty sweep and plot detection by layer:

- **difficulty ≈ 0.1** (textbook): rules alone catch almost everything. Shows the
  deterministic engine is sound.
- **difficulty ≈ 0.5** (evasive): jittered values, loose balance, rings split
  across periods. Rules start missing; the **classifier** holds because it learned
  the *shape* of the typology, not the threshold.
- **difficulty ≈ 0.9** + `NovelHybrid`: classifier misses (never saw it); the
  **anomaly detector** flags it as "unlike anything legit."

That monotone story — each layer earns its place on a harder slice — is what
survives scrutiny. If one layer caught everything, the other three would be
theatre.

---

## 8. Feature contract (`features.py`)

Entity-level + ego-graph features, all derivable from the three tables, **none
leaking the label**:

- in/out degree, unique counterparties, counterparty churn
- value symmetry / reciprocity ratio with each counterparty
- turnover velocity (₹ billed per week since registration)
- ITC-claimed ÷ output-tax ratio; 3B-vs-2B gap
- filing-gap count, days-since-last-3B
- age at first large invoice (missing-trader tell)
- HSN diversity, share of blocked-HSN (§17(5)) invoices
- fraction of counterparties that are themselves flagged (1-hop risk)

Same vector feeds both models. The anomaly detector fits on the **legit rows
only**; the classifier fits on **labeled campaign rows**.

---

## 9. Train / eval protocol

- **Split by `campaign_id`, never by row** — a whole ring goes entirely to train
  or entirely to test, else features leak across the split.
- **Anomaly detector**: fit on legit-only; primary metric = recall on the
  `novel_holdout` family + false-positive rate on held-out legit.
- **Classifier**: per-typology recall + precision; confusion across typologies.
- **Rules**: precision/recall vs ground truth per check (you finally get to *say*
  how good the deterministic engine is).
- Report **lift**: % of fraud caught by rules alone vs rules+classifier vs all
  three. This table is the deck.

---

## 10. Human-review loop

1. Every finding becomes an `Alert` tagged with **provenance** (`rule` /
   `classifier` / `anomaly`) and a confidence. (Add `source_layer` + `confidence`
   to the Alert schema, or fold into `details` JSON to avoid a migration.)
2. Officer verdict (confirm / dismiss / reclassify) is captured on the
   `Investigation`.
3. Each verdict writes back as a **new labeled example**, and a periodic job
   retrains the classifier and refits the anomaly baseline.
4. **Demo trick:** because synthetic data has ground truth, you can simulate a
   *noisy* reviewer (say 90% accurate) to show the loop closing — precision
   climbing over review rounds — without needing real officers in the room.

The agent layer sits on top: it reads the fused alert + statute text and drafts
the notice, but **every sentence it emits traces to a rule hit or a named
feature**. No free-floating accusation. That traceability is the whole defense.

---

## 11. Build order (suggested)

1. `population.py` + `generator.py` writing the existing tables → confirm the 12
   rules still fire (parity with today's seed).
2. `labels.py` sidecar + `features.py`.
3. `anomaly.py` on legit-only; validate FP rate on held-out legit.
4. `campaigns.py` difficulty sweep + `classifier.py`.
5. Fuse in `engine.py` with provenance tags; wire the review write-back.
