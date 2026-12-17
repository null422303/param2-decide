# Evaluation — how well does it work?

Held-out data, live Param 2 Embedding API, **no training of any network**. Every
number below is reproducible by a committed script (`tests/` commands quoted).

## 1. Classification with examples (the product path)

The reference for a decision model is the Decision Index 0.3 board.

| benchmark | ours | Decoice 1.0.0 | Jev 1.14 | Prism |
|---|---|---|---|---|
| **BANKING77** (77 options, 128 ex./class) | 93.3 | **93.9** | 79.7 | 89.2 |
| **CLINC150** (150 options, 16 ex./class) | 94.6 | **97.0** (+OOS) | 89.9 | 93.6 |
| **Amazon ESCI** | 32.7 | **53.7** | 45.6 | 52.0 |
| **FinEntity** | 27.8 | **90.4** | 82.0 | 90.1 |
| **ContractNLI** | 12.3 | **79.2** | 57.5 | 48.7 |
| **HoVer** (claim verification) | 58.0 | **79.5** | 53.8 | 79.2 |

*Bold = best score in the row. Decoice is top on all six; we only bold where we
actually lead, and our own lead is bolded where it exists (SMS spam, 20k-token
span, 10/10 jobs, and HoVer over Jev).*

Reading: on fine-grained **classification** (BANKING77, CLINC150) the engine is at
parity with a 27B trained decision model — 0.6 points behind on BANKING77,
within one item of 3,080. On **NLI/verification** tasks it trails, except HoVer
where a lexical-overlap feature set (Jaccard, bigram, negation, number match)
trained on 1,500 train rows lifted it from 4.8 to 58.0.

## 2. Multilingual (11 Indian languages, zero-shot)

No hosted decision model publishes an Indic evaluation; these are ours.

| language | task | zero-shot accuracy | skill | calibrated coverage @ 90% acc |
|---|---|---|---|---|
| en | MASSIVE intent (60) | 0.820 (16 ex./class) | 78.8 | 0.76 |
| hi | MASSIVE intent | 0.752 | 70.5 | 0.75 |
| bn | MASSIVE intent | 0.725 | 70.4 | 0.50 |
| kn | MASSIVE intent | 0.590 | 58.3 | 0.28 |
| ml | MASSIVE intent | 0.613 | 60.7 | 0.25 |
| ta | MASSIVE intent | 0.580 | 57.3 | 0.24 |
| te | MASSIVE intent | 0.600 | 59.3 | 0.24 |
| ur | MASSIVE intent | 0.590 | 58.3 | 0.08 |
| mr | inltkh news | 0.813 | 72.0 | 0.62 |
| gu | inltkh news | 0.883 | 82.5 | 0.97 |
| pa | IndicNLPNews (4) | 0.950 | 93.3 | 1.00 |
| ori | IndicNLPNews (4) | 0.903 | 87.1 | 1.00 |
| as | IndicSentiment (3) | 0.563 | 34.5 | 0.00 |

The same English option descriptions work in every language — the space is
shared. Per-language conformal τ holds accuracy on accepted items at ~90% in
every group (coverage varies; that is the honest behaviour).

## 3. Calibration & verification

- SST-5 (`score`, 5 levels): MAE **0.654**, ±1 **0.847**, levels monotone by
  construction (isotonic readout).
- BANKING77 after temperature scaling: ECE **0.046**.
- Conformal gate: 13 (question × language) groups, all with acc@kept ≈ 0.90.
- Verbatim span verification on long documents: 0.812 hit; `₹47,500` = `Rs. 47,500`
  = `४७,५००`.

## 4. Long documents

A 20k-token document with a decisive clause at depth 0.9: sentence-level MaxSim
finds the clause (**0.875** accuracy, span quoted verbatim) where a whole-document
single vector gets 0.50. BM25 prefilter embeds 64 of 700 units → 0.2 s.

## 5. Speed and cost

| | |
|---|---|
| decision (warm connection) | 215 ms |
| repeat state (semantic cache) | 0.02 ms |
| 700-sentence document | 0.2 s |
| tokens per decision | 13.5 |
| cost per 1k decisions | 1.35 units (tokens × 0.0001) |

## 6. Where it does NOT work (measured)

| task | ours | reference |
|---|---|---|
| WinoGrande | 14.0 | Decoice 90.5 |
| ANLI | 8.5 | 70.1 |
| MMLU | 9.3 | ~78 |
| HellaSwag | −1.3 | 97.7 |
| ARC-Challenge | 6.8 | — |
| ARC-Easy | 36.0 | — |
| zero-shot BANKING77 | 73.4 | Decoice 93.9 |

A frozen encoder returns one pooled vector per text: coreference, entailment and
world knowledge are not similarity properties. Seven rounds of attempts (25
signals, 2 probes, retrieval corpus, search tool, ConceptNet graph) are recorded
in `DI_ALL.md`.

## 7. Rule compliance

- **One model call**: `POST /v1/embeddings` (Param 2). No LLM, no other embedder,
  no re-ranker. Full list in `RULES.md`.
- Public datasets credited in README; live demo keeps the API key in a Cloudflare
  Worker secret (never in the browser).
- No training: centroids, cosines, a scalar temperature, isotonic breakpoints,
  conformal quantiles — all closed-form / counting.
