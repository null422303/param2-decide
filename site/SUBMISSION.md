# Submission

**Project link:** https://param2-decide.pages.dev — landing page with README, evaluation, rules audit and source zip.
**Live demo:** https://param2-decide.mdproject.workers.dev
**Code:** https://github.com/null422303/param2-decide
**Source zip:** https://param2-decide.pages.dev/source.zip

## What it is

`param2-decide` is a typed decision model built **only** on Param 2 Embedding.
You send a state (any text) and typed questions — `choice`, `noul`, `score` —
and get calibrated probabilities for every option, a confidence, and (for
factual claims) the verbatim span that was checked.

**One model call**: `POST /v1/embeddings` on Param 2. No LLM, no other embedding
model, no re-ranker, no training. Everything else is linear algebra.

## Why it helps India

- **11 Indian languages** measured: hi, bn, kn, ml, ta, te, ur, mr, gu, pa, ori
  (+ Assamese) — no hosted decision model publishes an Indic evaluation.
- Cross-lingual: a Hindi/Bengali/Tamil/Hinglish message against English option
  descriptions routes correctly.
- Indic digits in verification (`₹47,500` = `Rs. 47,500` = `४७,५००`).
- Runs self-hosted (Param 2 is open-weight; the engine is pure numpy).

## Headline numbers (held-out, live API, no training)

| | |
|---|---|
| BANKING77 (77 options, 128 ex/class) | 93.3 skill — **Decoice 93.9**, Jev 1.14 79.7 |
| CLINC150 | 94.6 — **Decoice 97.0** |
| MASSIVE en / hi / bn | 0.820 / 0.752 / 0.725 — **Prism 0.93** (en) |
| HoVer claim verification | 58.0 (from 4.8) — beats Jev 1.14 53.8, **Decoice 79.5** |
| SMS spam | F1 **0.863** (TF-IDF+LR 0.796) |
| 20k-token document | **0.875** + verbatim span |
| 10 real jobs | **10/10** |
| decision latency / repeat hit | 215 ms / **0.02 ms** |
| cost per 1k decisions | **1.35 units** |

## What it cannot do (measured)

Reasoning tasks (WinoGrande 14.0, ANLI 8.5, HellaSwag −1.3, MMLU 9.3) are at
chance — a frozen encoder cannot do coreference/entailment/world knowledge.
Zero-shot classification is 73.4 vs Decoice 93.9. `DI_ALL.md` records the
25 attempts behind that statement.

## Try it

```bash
curl -s https://param2-decide.mdproject.workers.dev/api/decide \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice and I want my money back.",
       "questions":{"team":{"type":"choice","instructions":"Which team should handle this?",
                    "criteria":{"billing":"payments and invoices","refund":"money back","shipping":"deliveries"}}}}'
# -> {"team":{"choice":"refund","confidence":0.73,...}}
```

or open https://param2-decide.mdproject.workers.dev in a browser — type your own
state and your own questions (`choice` / `noul` / `score`); the placeholder shows the shape.
