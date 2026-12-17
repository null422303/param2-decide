# param2-decide

**A typed decision model built entirely on Param 2 Embedding — no LLM, no
training, no weights.**

**Source:** https://github.com/null422303/param2-decide · **Landing:** https://param2-decide.pages.dev

Live demo: **https://param2-decide.mdproject.workers.dev** — a neumorphic soft-UI page
(extruded surfaces, inset inputs, a dark readout screen) where you type your own state
and your own questions — `choice`, `noul`, `score` — as JSON. Placeholder text shows the
shape; the page prints the exact curl for what you typed. You can also paste your
own Param 2 API key in the page (optional, kept in your browser only — or send it
as the `x-param-key` header). The results table, the 11-language table, the method
list and honest limits are on the same page.

```bash
curl -s https://param2-decide.mdproject.workers.dev/api/decide \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice for the same order and I want my money back.",
       "questions":{"team":{"type":"choice","instructions":"Which team should handle this?",
                    "criteria":{"billing":"payments and invoices","refund":"money back","shipping":"deliveries"}},
                    "angry":{"type":"noul","instructions":"Is the customer angry?"}}}'
# -> {"team":{"choice":"refund","confidence":0.73,...}, "angry":{"noul":0.42,...}}
```

You send a `state` (any text) and typed questions, and get calibrated
probabilities for every option — plus, when an answer is factual, the exact
span it was verified against.

---

## The one rule, and how this satisfies it

> *"Param 2 Embedding is the only AI model your product may use. No LLMs, other
> embedding models or re-rankers may run inside it."*

**Every call to a model the product makes:**

| # | call | from | purpose |
|---|---|---|---|
| 1 | `POST https://api-3cf4b59f.bharatgen.com/v1/embeddings` with `model: param2-embedding` | `embedder.py` (server) and the Cloudflare Worker `/api/decide` (live demo) | embed the state text; option descriptions / templates / exemplars (cached at startup) |

**One call, one model, nothing else.** No LLM, no other embedding model, no
re-ranker, no hidden call. The API key never reaches the browser (it is a
Cloudflare Worker secret). The full audit is in `RULES.md`.

---

## What it does

| primitive | question | answer |
|---|---|---|
| `choice` | which of these options fits? | probability per option, pick, confidence |
| `noul` | is this statement true? | p(yes), confidence |
| `score` | rate this on an ordered rubric | expected level + distribution (monotone) |

Every answer optionally carries `evidence`: the verbatim span it was checked
against (`confirmed` / `unconfirmed` / `absent`), with Indic digits folded
(`४७,५००` = `47500`).

### Who it's for

Developers and enterprises that run high-volume decision pipelines and don't want
an LLM in the loop: support routing and triage, moderation and abuse checks,
prompt-injection guardrails, eligibility checks on policy documents, agent-run
judging, answer-quality scoring, form and intent classification. Built for teams
shipping in India (BFSI, e-commerce, edtech, public services): 11 Indian languages
with the same English option descriptions, self-hostable on open Param 2 weights.

### Why it matters for India

- **11 Indian languages measured** — hi, bn, kn, ml, ta, te, ur (MASSIVE), mr, gu
  (inltkh news), pa, ori (IndicNLPNews), as (Assamese sentiment). No hosted
  decision model publishes an Indic evaluation.
- **Cross-lingual by construction** — a Hindi, Bengali, Tamil or Hinglish
  message against English criteria routes correctly (10/10 in `usecases.py`):
  the embedding space is shared, so options are written once in English.
- **On-prem possible** — Param 2 is open-weight; the engine is pure numpy.
- **Auditable** — every decision shows the sentence it came from.

---

## How it works

```
state text ──► embed once (Param 2 API, 1 call)
                    │
      question + criteria ──► option vectors
        zero-shot: 7-phrase template ensemble, averaged
        with examples: exemplar vectors per option
                    │
      readout chosen by 3-fold cross-validation on the bank:
        centroid  |  max-exemplar  |  shrinkage-LDA + kNN  |  hybrid lexical
                    │
      ┌── long state (>120 sentence units): BM25 prefilter → top 64, MaxSim
      │
      ▼
   calibration: per-(question × language) temperature, conformal τ,
                isotonic readout for `score`
                    │
   verify: factual claims checked against the verbatim span
                    │
   choice / noul / score  ──►  JSON, with confidence, τ, evidence
```

**Context window.** Param 2 Embedding takes **2,048 tokens per call** (the API truncates
silently beyond that) and returns 2,048-d vectors, MRL-truncated to 512 per call at no
cost. Longer states are chunked at sentence boundaries, BM25-prefiltered to the top 64
units and scored with MaxSim late interaction — a 20k-token document scores 0.875 with
the decisive clause quoted verbatim (40k tested). Option texts are embedded once at
startup and cached.

| stage | idea | source |
|---|---|---|
| chunk-level MaxSim over sentences | late interaction | 2004.12832 ColBERT |
| BM25 prefilter for >120-unit documents | sparse→dense | Robertson & Zaragoza |
| template ensembling for zero-shot labels | prompt ensembling | 2305.02239 |
| conformal τ per (question × language) | risk-coverage | 1705.08500 |
| isotonic readout for ordered levels | monotone calibration | PAH |
| CV-selected readout (centroid / max / LDA+kNN) | shrinkage LDA | 1311.0851 |
| binary bias (threshold moving) | imbalanced decision | 2409.19751 |
| feedback refit of τ from corrections | self-evolving harness | 2610.18813 |
| segment-minimising prefilter / semantic cache | caching | 2607.00394 |

Every module docstring cites the paper it implements; the full ledger with
numbers is in `DI_ALL.md`, `RESULTS.md`, `COST.md`, `RULES.md`.

---

## Results (held-out, live Param 2 API, no training)

| benchmark | metric | ours | reference |
|---|---|---|---|
| **BANKING77** (77 options, 128 examples/class) | chance-corrected skill | **93.3** | Jev 1.14 79.7 · Prism 89.2 |
| **CLINC150** (150 options) | skill | **94.6** | Jev 89.9 · Prism 93.6 |
| **MASSIVE** en / hi / bn (60 options) | accuracy | 0.820 / 0.752 / 0.725 | **Prism 0.93** (en) |
| **SST-2** (`noul`) | acc / ECE | **0.81** / 0.05 | — |
| **SST-5** (`score`, 5 levels) | MAE / ±1 | **0.654** / **0.847** | — |
| **SMS spam** (bank + CV bias) | F1 | **0.863** | TF-IDF+LR 0.796 |
| **HoVer** (claim verification) | skill | 58.0 | Jev 1.14 53.8 · **Prism 79.2** |
| **Amazon ESCI** | skill | 32.7 | Jev 45.6 · **Prism 52.0** |
| **FinEntity** | skill | 27.8 | Jev 82.0 · **Prism 90.1** |
| **ContractNLI** | skill | 12.3 | **Jev 57.5** · Prism 48.7 |
| **20k-token document** | acc + span | **0.875**, clause quoted verbatim | whole-doc vector 0.50 |
| **10 real jobs** (routing, triage, moderation, injection, eligibility, scoring, multilingual, escalation, language-id) | pass | **10/10** | — |
| **guardrail zero-shot** | jailbreak acc / F1 | **0.79** / **0.81** | — |

*Bold = best score in each row.*

Latency & cost:

| | |
|---|---|
| decision, warm connection | **215 ms** |
| repeat state — semantic cache | **0.02 ms** |
| 700-sentence document (BM25 prefilter) | **0.2 s** (was 8.6 s) |
| tokens per decision | 13.5 (options cached at startup) |
| cost per 1k decisions | **1.35 units** (cost = tokens × 0.0001) |
| 128-example bank fit (one-off, 3-fold CV) | ~100 ms |

### What it cannot do (measured, not hidden)

- **Knowledge & reasoning tasks are at chance**: WinoGrande 14.0, ANLI 8.5,
  MMLU 9.3, HellaSwag −1.3, ARC-Challenge 6.8 skill. A frozen encoder cannot do
  coreference, entailment or world knowledge — 7 rounds of attempts recorded
  in `DI_ALL.md`.
- **Zero-shot classification: 73.4 skill** (templates + adapt); the rest of
  the gap needs trained weights.
- **Language identification is impossible by construction** (Param2 maps all
  languages into one space).
- Full Decision Index: 12 of 44 tasks measured (the rest need a 17 GB kit
  rebuild or gated datasets).

---

## Run it

```bash
pip install numpy scipy scikit-learn fastapi uvicorn httpx pydantic
export PARAM_API_KEY=...

# 1 · plain-language CLI
python3 src/decide.py "I was charged twice and I am furious." \
  --pick  "team: billing=payments, refund=money back, shipping=deliveries" \
  --yesno "angry: the customer is angry or upset" \
  --rate  "urgency: routine,normal,high,critical"

# 2 · teach it your own examples (128/class → 93.3 skill on BANKING77)
python3 src/teach.py --examples examples.jsonl --out runs/teach/intent.json
python3 src/decide.py "..." --examples runs/teach/intent.json

# 3 · HTTP server (Decoice-compatible wire format) + demo page at /
(cd src && python3 -m serve --mode geometry --embedder http --config ../configs/bharatgen.toml)

# 4 · tests (34 checks, no network)
python3 src/tests/smoke.py
```

### HTTP API

| | |
|---|---|
| `POST /v1/decisions` | `{state, questions}` → answers with probabilities, confidence, τ, evidence |
| `POST /v1/adapt` | `{states:[...]}` — transductive refinement on a batch of unlabelled states |
| `POST /v1/feedback` | `{qid, state, correct, lang}` — records a correction; refits τ at ≥20 |
| `GET /v1/usage`, `/v1/models`, `/health/live`, `/health/ready`, `/` | usage, model info, health, demo page |

The wire format is Decoice 1.0.0's, so a caller can switch between this service
and `api.decoice.com` without code changes. `criteria` may be a dict, a list,
an object list, or a list of exemplars per option.

---

## Repository layout

```
src/           all code
src/engine.py  geometry decision engine (zero-training)
embedder.py    HTTP embedder, SQLite + semantic cache, MRL, hubness
geometry.py    operators: center, centroid, maxsim, project_out, axis, kNN …
verify.py      propose-then-verify: span check, Indic digit folding
bank.py        typed questions (choice / noul / score), bank JSON
serve.py       FastAPI server, demo page, /v1/decisions /v1/adapt /v1/feedback
decide.py      plain-language CLI
teach.py       build an example bank from a JSONL
search.py      Wikipedia search tool (optional evidence)
feedback.py    correction log → conformal τ refit (persisted)
calibrate_geometry.py  τ per (question × language) from a labelled split
prefilter.py   BM25 prefilter benchmark
src/cloudflare/worker/   the live demo Worker (HTML + /api/decide)
src/tests/smoke.py   34 checks, no network, no key
configs/       bharatgen.toml · qwen3.toml · param2.toml · stub.toml
evaluation/    test queries, outputs, results (queries.jsonl · summary.json · results.md)
extra/         screenshots
.env.example   variable names only (PARAM_API_KEY=)
```

Results documents: `DI_ALL.md` · `DI_RESULTS.md` · `ALLBENCH.md` · `LANG22.md` ·
`RESULTS.md` · `COST.md` · `DECOICE.md` · `USECASES.md` · `GUARDRAILS.md` ·
`RADICAL.md` · `SEARCH.md` · `CONSTRAINTS.md` · `RULES.md` · `TODO.md`.

## Credits

MASSIVE (Apache-2.0) · BANKING77 (CC-BY-4.0) · CLINC150 (CC-BY-3.0) · SST
(CC-BY-4.0) · BoolQ (CC-BY-SA-3.0) · Wikipedia text (CC-BY-SA-4.0) · HoVer ·
FinEntity · ContractNLI · ESCI · IndicGLUE · IndicNLPNewsClassification ·
IndicSentiment · sms_spam (UCI) · ConceptNet (CC-BY).

The live demo holds the API key as a Cloudflare Worker secret — it is never sent
to the browser.
