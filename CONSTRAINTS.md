# Constraints

Written before measuring, so results cannot be reinterpreted afterwards.
Every number in `RESULTS.md` must be reproducible by a command in `TODO.md`.

## 1. Rule constraints (Embeddathon, quoted from bharatgen.com/events/embeddathon)

> "Param 2 Embedding is the only AI model the product may use. No LLMs, other
> embedding models or re-rankers may run inside it."
> "The README must list every call the product makes to a model. A hidden model
> call leads to disqualification."
> "You may use open-source libraries and public datasets, with credit."

**Consequence:** the product path may contain no trained neural network, no
gradient updates, no second encoder. Interpreted strictly: also no MLP, no SVM,
no gradient-boosted trees, no fine-tuned anything. Linear algebra, sorting,
counting, quantiles, and deterministic parsing are permitted; they are how
numpy and scikit-learn are normally used and they are explicitly allowed.

The trained head from earlier work survives only as `--mode learned`, off by
default, documented as out-of-scope for the Embeddathon.

## 2. Technical constraints (measured, not assumed)

| constraint | value | source |
|---|---|---|
| context window | 2048 tokens | model card |
| native dim | 2048, MRL-truncatable | `probe.py` |
| dim 256 | no separation loss (gap 0.276→0.291) | `probe.py` [5] |
| anisotropy | mean unrelated cosine **0.597** raw, **−0.021** centered | `probe.py` [1] |
| threshold validity | raw ranges **overlap** (unrelated p99 0.718 vs same min 0.657) | `probe.py` [9] |
| instruction field | accepted, cos 0.83 similarity to no-instruction | `probe.py` [4] |
| ordinal axis | −0.43 / −0.20 / −0.07 / +0.43 across 4 levels | `probe.py` [7] |
| no token outputs | pooled vectors only | API |
| no weights | cannot fine-tune | API |

## 3. Institutional constraints

- Python 3.14.5, numpy 2.4.6, scipy 1.17.1, sklearn 1.9.0. **No torch.**
- Determinism: identical input → identical output. No unseeded randomness at serve time.
- Every constant that affects a decision is printed by the README.
- Cost: state is embedded once per request; anchors are cached forever.

## 4. Evidence standard

A claim is "verified" only if all three hold:

1. It has a number produced by a committed script.
2. That script runs offline against a cached artifact (no network at report time).
3. The number is on **held-out** data that was not used to choose any constant.

Numbers from the mock embedder are labelled `MOCK` everywhere and may not be
used to support a quality claim.

## 5. Pre-registered hypotheses

Fixed before any of the new engine is run.

| id | hypothesis | success threshold |
|---|---|---|
| H1 | centering improves accuracy over raw cosine | ≥ +10 pts absolute |
| H2 | multi-prototype centroids beat single-anchor | ≥ +3 pts absolute |
| H3 | MaxSim over clause chunks beats whole-document vector on long docs | ≥ +10 pts |
| H4 | document-grounded verification keeps justification-hit-rate | ≥ 0.90 with ≤ 0.10 abstain |
| H5 | per-language conformal coverage holds | within ±2 pts of nominal, every language |
| H6 | option-order invariance | exactly 0 flip, 1e-6 tolerance |
| H7 | engine beats MASSIVE majority-class baseline in en/hi/bn | ≥ +25 pts, every language |

H1–H3, H6 are falsifiable on data we already have. H7 needs external labels.

## 6. The Jev claim — what can and cannot be proven today

**Cannot:** a head-to-head accuracy comparison. Reason: no Jev 1.14 credential
is reachable from this environment (`TYPESAFE_API_KEY` absent, OpenRouter key
absent, Decoice is waitlist-only). Any "we beat Jev" statement asserting
same-benchmark superiority would be fabricated.

**Can, and will:**
- J1. Coverage Jev does not offer: measured accuracy per language on human-annotated
  **hi/bn** data. Jev 1.14 publishes English-only benchmarks.
- J2. Auditability: every decision carries the verbatim span; measured as
  justification-hit-rate. Jev returns numbers with no provenance.
- J3. Calibration per language, with a finite-sample guarantee. Jev publishes no
  per-language ECE.
- J4. Cost per 1k decisions, measured.

**Protocol for the day a key exists:** `eval3.py --teacher jev` is already
wired; it sends the identical states/questions to Jev and to this engine and
reports paired accuracy with a bootstrap CI. Until then, every results table
carries the header `NO-JEV-CREDENTIAL`.

## 7. Standing research rule

Before implementing any fix to a struggle, search arXiv/HF for the established
name of the problem. Record the identifier in `TODO.md` → PAPERS. If a method
exists, implement the named method rather than inventing an unnamed one; if none
exists, say so explicitly.
