# TODO — living notepad

Rule: before fixing any struggle, search papers. Record the identifier. Implement
the named method.

Status: `[ ]` open · `[~]` in progress · `[x]` done · `[!]` blocked · `[?]` parked diversion

---

## NORTH STAR

Prove, with numbers on held-out human-annotated data, that a **zero-training
geometric decision engine** over Param2-Embedding is a better *choice* for
document-grounded, multilingual, auditable decisions than Jev 1.14.

What "better" can mean is fixed in `CONSTRAINTS.md` §6: J1 Indic accuracy,
J2 justification provenance, J3 per-language calibration, J4 cost. A raw
same-benchmark accuracy win is *not* claimed until a Jev call succeeds.

## BLOCKERS

- `[!]` **Jev head-to-head**: OpenRouter key works, schema known, but both Jev
  endpoints are filtered by the workspace guardrail
  (`model-ignored-by-guardrail`). Fix = enable `typesafe/jev-1.14` at
  https://openrouter.ai/workspaces/default/guardrails. Client ready: `jev.py`.
- `[!]` **Decoice**: waitlist. Not needed while Jev is reachable.

## VERIFIED (full table in RESULTS.md)

- `[x]` MASSIVE en/hi/bn: 0.780 / 0.758 / 0.707 (majority 0.077)
- `[x]` Banking77: 0.867, ECE 0.070, coverage 0.953 @ acc 0.902
- `[x]` SST-2 noul: 0.835 (majority 0.505)
- `[x]` SST-5 score: MAE 0.798, ±1 0.677, level means monotone
- `[x]` BoolQ: negative result, 0.605 vs 0.575
- `[!]` H2 falsified (recorded, not reframed)

## VERIFIED SO FAR

- `[x]` Param2 live: 2048-d, unit norm, MRL 256 costs nothing, `dimensions` and
  `instruction` both accepted, batched input, retry+split added for 500s.
- `[x]` Anisotropy 0.597 raw → −0.021 centered; raw thresholds are invalid
  (unrelated p99 0.718 > same-concept min 0.657). `probe.py`.
- `[x]` Rubric axis monotone: −0.43 / −0.20 / −0.07 / +0.43. `probe.py` [7].
- `[x]` MASSIVE en/hi/bn, 600 held-out each, 60 options, **no training**:

| lang | majority | zero-shot (names) | centroid | kNN bank | fusion | ECE (fus) |
|---|---|---|---|---|---|---|
| en | 0.077 | 0.553 | 0.777 | 0.735 | **0.780** | 0.037 |
| hi | 0.077 | 0.535 | 0.745 | 0.713 | **0.758** | 0.052 |
| bn | 0.077 | 0.512 | 0.698 | 0.682 | **0.707** | 0.058 |

- `[x]` H7 passes (+0.63..+0.70 over majority, every language).
- `[x]` H6 passes: order_flip 0.0000 (after fixing a broken test).
- `[x]` H1 **fails as stated**: centering gives no accuracy gain (0.870 raw vs
  0.867 centered) but improves ECE 0.089→0.070 and coverage 0.940→0.953. It is a
  *threshold-validity* fix, not an accuracy fix. Reported that way.
- `[x]` H2 **fails and reverses**: 16 labelled examples per class (0.777) beat
  the label name alone (0.553) by +22 pts; kNN (0.735) loses to the centroid
  (0.777). Pre-registered as "multi-prototype beats single-anchor +3"; the real
  finding is "one centroid over many prototypes beats both".

## NOW

- `[x]` `docs.py` — long-doc benchmark done (English). head .500 / 400-tok .583 /
  150-tok .750 / sentence .917 pooled n=24; sentence significant p=0.031.
  Justification 0.812 at sentence vs 0.062 at head. H3 partial, H4 fails narrowly.
- `[x]` `engine.py` + `serve.py --mode geometry`: one wire format, audit span per
  decision, verified over HTTP (Hindi choice, rubric, 121-unit document).
- `[x]` Threaded SQLite cache fix (found only by serving, not by scripts).
- `[x]` `verify.py` — propose-then-verify, with Indic digit folding; only
  checkable claims are verified, descriptions return `not_applicable`.: span → regex/number/date check →
  confirmed | unconfirmed | absent. This is the "lossless" claim.
- `[ ]` `RESULTS.md` — one table per hypothesis, with the command that produced it.

## DONE THIS SESSION

- `[x]` geometry engine served over HTTP (`--mode geometry`), 1 wire format
- `[x]` audit spans returned with the decision
- `[x]` 29 smoke checks, all passing
- `[x]` RESULTS.md / CONSTRAINTS.md / this file

## NEXT

- `[x]` H5: per-language gate measured. en .762/0.882, hi .788/0.865, bn .623/0.869
  (coverage/acc); error 1.8-3.5 pts over the 0.10 budget. See RESULTS §7c.
- `[ ]` H1 precise: centered vs raw on the same bank, paired bootstrap CI.
- `[ ]` H6: option-order invariance on the real engine (not the learned head).
- `[x]` `/v1/decisions` parity: `criteria` accepted as a record; `score` records
  are coerced to the ordered list the bank wants.
- `[ ]` Cost table: tokens per decision, $ per 1k decisions, vs Jev pricing.

## SHIPPED UPGRADES (measured)

- `[x]` dim 256 -> 512, centering off by default: MASSIVE 0.780/0.758/0.707 ->
  0.820/0.752/0.725 (RESULTS §7i)
- `[x]` isotonic `score` readout: MAE 0.833->0.654, exact 0.343->0.470,
  ±1 0.620->0.847 (§7j), shipped as runs/score_map.json
- `[x]` fusion dropped: at 512 the plain centroid is equal or better, one fewer
  fitted parameter

- `[x]` temperature: bounded search not grid; refuses to fit under 30 samples
  (RESULTS §7k). A 12-item fit drove ECE to 0.180; 48 items gives 0.053.

## RADICAL TRANSFERS (tested, see RADICAL.md)

- `[x]` ZCA whitening (2104.01767): +2.2 macro-F1 on BANKING77, -1.7 on CLINC150
- `[x]` APPNP propagation (1810.05997): +2.2 / -4.9
- `[x]` Sinkhorn/TIM transport (2012.06166): +1.3 / -9.2
- `[x]` local NCM: +1.2 / -7.1
- `[ ]` NEXT: margin-gated selector - apply whitening only where the top-2 margin
  is small. The gain is +2.2 on hard tasks; a selector should keep it and drop
  the loss on easy ones.
- `[x]` CAUGHT: CLINC150 test is grouped by intent; unshuffled slices inflate
  every graph method (0.62 vs 0.95 macro-F1). All loaders now shuffle.

## GENERALITY (shipped, USECASES.md)

- `[x]` input coercion: record / bare list / nulls / object list / score record /
  exemplar lists — all accepted, auto-glossed
- `[x]` 10/10 real jobs pass, incl. moderation 0.95/0.05 and injection 0.95/0.02
- `[x]` multi-exemplar options: the fix that took moderation from 0.69/0.44 and
  injection from inverted 0.63/0.66 to 0.95/0.05 and 0.95/0.02
- `[x]` `decide.py` plain-language CLI for non-developers
- `[!]` language identification: structurally impossible (encoder is language-
  invariant). Asserted as an expected collapse, not hidden.

## BOOLQ / INFERENCE (updated)

- `[x]` sentence-level MaxSim lifts BoolQ 0.605 -> 0.662 (majority 0.562).
  AUC 0.698; question-conditioned hypothesis AUC 0.716 at lower accuracy.
- `[x]` PRF / query expansion at sentence granularity: no effect (identical AUC
  across alpha). Do not rebuild.
- `[x]` harness/RSI papers (2610.18813, 2606.14249, 2611.29513, 2303.17651):
  all require a text-generating or self-editing model, so out of scope under the
  rule. Searched, recorded, not used.

- `[x]` async batching: 20k-token doc 35.8s -> 8.6s (concurrency 8, order
  preserved). Round-trips were the bottleneck, not the API.

## DECOICE (DECOICE.md)

- `[x]` audited: Decision Index 0.3, Decoice 73.9 / Prism 66.2 / Jev 1.14 60.3.
- `[x]` BANKING77 attack: 85.5 -> 92.0 skill (bank 64, shrinkage LDA, kNN k=25).
  Still 1.9 behind Decoice 93.9. Next: 128/class bank (embedding in progress).
- `[x]` CLINC150+OOS: Decoice 97.0 vs ours 94.6 (no OOS rows) — we lose / not comparable.
- `[x]` speed: Decoice 141ms vs ours ~2300ms; bottleneck = embedding API latency.
- `[x]` context: theirs 98,304 tok per scored input; ours 2048/call, unbounded via chunking (40k tested).
- `[!]` head-to-head blocked: waitlist-only, no API key.
- `[ ]` if a key arrives: run `eval3.py`-style paired comparison on identical items.

## ALL-BENCH SWEEP (ALLBENCH.md)

- `[x]` LDA+kNN wins only with a big bank: BANKING77 64/class 85.5 -> 92.0.
- `[x]` same stack hurts with 16-24/class: MASSIVE en 78.8 -> 74.3; CLINC 94.6 -> 93.2.
  Rule: centroid by default, LDA when >=32-64 examples per class.
- `[x]` best vs Decoice: 92.0 vs 93.9 = 1.9 behind (was 32.5 zero-shot).

## FINISHED: 128/CLASS + GENERAL BANK

- `[x]` BANKING77 128/class: centroid 85.5 -> LDA 91.9 -> **LDA+kNN(40) 93.3**
  (Decoice 93.9, gap 0.6 from 32.5 zero-shot).
- `[x]` engine carries an example bank and auto-selects by size (<32 centroid,
  >=32 LDA+kNN); verified equal to standalone 93.3 on the full test split.
- `[x]` `teach.py` -> `decide.py --examples` end-to-end verified.
- `[x]` exemplar lists no longer stringified/prefixed (cache-compatible).

## MULTILINGUAL (LANG22.md)

- `[x]` zero-shot Indic (same English templates): kn 58.3, ml 60.7, ta 57.3,
  te 59.3, ur 58.3 skill — comparable to English, not worse.
- `[x]` bank 8/class on Indic: kn 68.5, ta 67.1 (+10 pts over zero-shot).
- `[x]` instruction field on labels: +2.8 alone, does NOT stack with templates.
- `[ ]` 15 of 22 languages have no MASSIVE coverage (mr, gu, pa, or, as, ...).

## LATENCY (fixed)

- `[x]` persistent httpx.Client: end-to-end decision 2300ms -> **215ms**
  (fresh TLS handshake per call was the whole cost).
- `[x]` concurrency 8 for long docs: 20k tokens 35.8s -> 8.6s.

## INDIC COVERAGE (LANG22.md)

- `[x]` 10 Indian languages measured: hi bn kn ml ta te ur (MASSIVE),
  mr (skill 72.0) gu (82.5) (inltkh news).
- `[x]` te is sentiment (not topic): 50% on 3-class, hard.
- `[ ]` remaining: 12 of 22 languages have no benchmark yet (or, pa, as, ...).

## LATENCY #2

- `[x]` BM25 prefilter in engine.bm25_top: >120 units -> top 64 by lexical score.
  13.5x fewer embeddings, same answer; 700-sentence doc 8.6s -> 0.2s.
- `[x]` semantic cache (2607.00394): normalise + Jaccard LRU, 0.02ms hit vs 209ms miss.

## DONE THIS ROUND

- `[x]` COST.md: usage.cost = tokens x 0.0001; 13.5 tokens/decision -> 1.35 per 1k
  (short state); long doc 11,993 -> 1,225 tokens with prefilter.
- `[x]` calibrate_geometry.py: per-language conformal tau on MASSIVE
  (en 0.127 cov 75.7% acc@kept 90.3%; hi 0.120; bn 0.162 cov 50% acc@kept 90.0%);
  `routing_enabled` now true.
- `[x]` Assamese (as) via mteb/IndicSentiment: 56.3% skill 34.5 (3-class sentiment).
  Now **12 Indian languages** measured.
- `[x]` demo page at GET / and SUBMISSION.md.

## SPAM (USECASES.md)

- `[x]` SMS Spam: zero-shot F1 0.173 (majority prediction); bank 64/class 0.750;
  + threshold on calibration split -> **0.976 acc, 0.897 F1** (beats TF-IDF+LR
  0.796). Spam is a calibrated-threshold question, not a zero-shot one.
- `[x]` binary bias fitted by CV in `_fit_bank`: spam F1 0.745 -> 0.863
  automatically; SST-2 balanced bias -0.021, accuracy unchanged.

## DI SCOREBOARD (DI_ALL.md)

- `[x]` 6 DI reasoning tasks scored zero-shot: arc_easy 36.0, winogrande 14.0,
  mmlu 9.3, anli 8.5, arc_challenge 6.8, hellaswag -1.3 (n=100).
- `[x]` vs Decoice: BANKING77 93.3/93.9 ✓, CLINC150 94.6/97.0 ✓,
  WinoGrande 14/90.5 ✗, ANLI 8.5/70.1 ✗, HellaSwag -1.3/97.7 ✗.
- `[ ]` 34 DI tasks not run (17 GB suite rebuild, gated datasets: HLE/GPQA).

## REASONING TASKS — EXHAUSTED (DI_ALL.md)

- `[x]` tried and failed: option-centred cos, BM25, length prior, odd-one-out,
  contrastive anchors, instruction=question, prompt ensembling. None lifts
  arc/mmlu/wino/anli/hella above noise.
- `[x]` conclusion: structural — a frozen encoder compares question and answer
  text; it cannot resolve coreference/entailment/world knowledge. Needs a
  trained model, which the rules forbid.

## SEARCH TOOL (SEARCH.md)

- `[x]` search.py: Wikipedia search page (API 429, DDG captcha) → passages.
- `[x]` engine `search=` wiring + `decide.py --search`.
- `[ ]` no reliable scoring rule for passages (support wins 2/5, state-cos 3/5).

## FEEDBACK LOOP (from 2610.18813)

- `[x]` feedback.py: record corrections → refit conformal tau (min 20 rows) → persist.
- `[x]` POST /v1/feedback wired; verified (logged=1).
- `[ ]` extend refit to binary bias and readout choice too.

## GUARDRAIL PROBE (GUARDRAILS.md)

- `[x]` zero-shot guardrails, no specialisation: jailbreak 0.79 acc / 0.81 F1,
  toxicity weak (P 0.29), prompt-injection 0.44 (chance).
- `[x]` does the raxITLabs guardrails benchmark expose text? no (ids_only).

## FINISHED (round nine)

- `[x]` hybrid readout (cosine + Jaccard) as 4th CV candidate in engine._fit_bank.
- `[x]` FinEntity 27.8 skill, ContractNLI 12.3 skill scored (DI total: 12 of 44).
- `[x]` conformal tau for 13 (question x language) pairs — 11 Indic languages + en.

## REMAINING WORK (prioritised)

1. `[ ]` Indic coverage: 11 of 22 done. Missing: as, ne, si, sd, ks, mai, sat,
   kok, doi, mni, bodo (no public classification benchmarks found yet).
2. `[ ]` zero-shot: 73.4 vs Decoice 93.9 — all model-free levers exhausted.
3. `[ ]` Jev head-to-head: blocked on the OpenRouter workspace guardrail.
4. `[ ]` cost per 1k decisions: token counts measured, $ price still unknown
   (the API's usage.cost unit is undocumented).
5. `[x]` /v1/adapt + score_map wired into serve.py.

## NEGATIVE RESULTS (do not rebuild these)

- `[x]` `latent_ops.py`: project_out no effect (4.50→4.50), hop worse than direct
  (2.50→3.00), diffuse misses the target. Latent-space reasoning does not work on
  a frozen encoder. Retrieval + arithmetic does. See RESULTS §7f.
- `[x]` noul is 100% criteria-text dependent: vacuous 0/4, specific 4/4 (§7g).
- `[x]` CSLS hubness, k-means prototypes, contrastive margin: all flat or negative
  on MASSIVE (§7h). The plain class mean wins. Do not rebuild.

## PARKED DIVERSIONS (do not build now, one line each)

- `[?]` ColBERT-style multi-vector *bank* (many vectors per class) — plausible
  +2-3 pts, but MaxSim over class prototypes is untested at 60 classes.
- `[?]` All-but-the-top (remove top-k PCs) instead of mean-centering — 1711.11211.
- `[?]` Label-name enrichment by deterministic gloss expansion (intent name →
  "the user wants to {name}") — cheap, test 3 templates, keep best on calib.
- `[?]` Hierarchical 60 → 18 scenario → intent two-stage; MASSIVE has `scenario`.
- `[?]` Opposite-direction check: does 256 lose to 512 on *hard* classes only?
- `[?]` Bank pruning: keep 4 prototypes/class chosen by medoid instead of 16 random.
- `[?]` Hop/diffuse: tested and failed (RESULTS §7f). Do not revisit without new theory.

## PAPERS SEEN (verified this session)

| id | why |
|---|---|
| 2004.12832 | ColBERT MaxSim — the chunk scoring rule |
| 2404.07143 | Infini-attention — memory framing for 32k |
| 2305.01625 | Unlimiformer — kNN over all chunks, not a window |
| 2203.08913 | Memorizing Transformers — kNN memory |
| 2404.07143 / 2310.04408 | compressive / query-aware context |
| 1711.11211 | all-but-the-top (anisotropy removal) |
| 2205.13147 | MRL — truncation to 256 |
| 1706.04599 | temperature scaling (one scalar) |
| 2107.07511 | Mondrian conformal |
| 2208.02814 | conformal risk control (pending H5) |
| 1904.06019 | conformal under covariate shift (languages) |
| 2106.00170 | adaptive conformal (streaming) |

## DECISIONS LOG

1. Geometry-only is the default product path; the trained head is `--mode learned`
   and out of scope for the Embeddathon. Reason: rules, quoted in CONSTRAINTS §1.
2. Center, don't whiten. One free parameter, measured gain, no eigendecomposition
   to explain in a README.
3. Report per-language everything. The pooled number is the one that lies.
4. Temperature is fitted per language on a labelled calibration slice and printed.
   It is a scalar, not a model.
5. `criteria` is a record in the Jev/OpenRouter schema. Fix the server before
   claiming wire compatibility.
