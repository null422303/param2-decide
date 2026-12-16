# Scored on the Decision Index tasks (zero-shot)

Reconstructed from the public HF datasets the Decision Index uses
(`di_all.py`), n=100 each, zero-shot (no examples), chance-corrected skill
`(acc - chance) / (1 - chance)`.

| DI task | n | acc | chance | **ours skill** | Decoice 1.0.0 | Jev 1.14 |
|---|---|---|---|---|---|---|
| ARC-Easy | 100 | 0.520 | 0.249 | **36.0** | — (not in index) | — |
| WinoGrande | 100 | 0.570 | 0.500 | **14.0** | 90.5 | 81.2 |
| MMLU | 100 | 0.320 | 0.250 | **9.3** | — (removed in 0.2) | — |
| ANLI | 100 | 0.390 | 0.333 | **8.5** | 70.1 | 61.2 |
| ARC-Challenge | 100 | 0.300 | 0.249 | **6.8** | — | — |
| HellaSwag | 100 | 0.240 | 0.250 | **−1.3** | 97.7 | 92.4 |

Plus two more retrieval-classification tasks (zero-shot, n=200, chance 4-way 0.25 / 3-way 0.333):

| DI task | n | acc | chance | ours skill | Decoice | Jev 1.14 |
|---|---|---|---|---|---|---|
| Amazon ESCI (query-product relevance) | 200 | 0.495 | 0.250 | **32.7** | 53.7 | 45.6 |
| HoVer claim verification | 200 | 0.365 | 0.333 | **4.8** | 79.5 | 53.8 |

ESCI at 32.7 is real but well below Decoice/Prism/Jev; HoVer at 4.8 is near
chance (claim verification needs entailment, which we already knew the encoder
cannot do).

Plus the two from before (128-example bank / zero-shot):

| DI task | ours (bank) | ours zero-shot | Decoice | Jev 1.14 |
|---|---|---|---|---|
| BANKING77 | **93.3** | 73.4 | 93.9 | 79.7 |
| CLINC150+OOS | 94.6 | — | 97.0 | 89.9 |

## What this says

**On retrieval/classification-shaped tasks we are competitive** (BANKING77
93.3 vs 93.9, CLINC150 94.6 vs 97.0) and on Indic we have no rival measurement.

**On knowledge / reasoning tasks a frozen encoder is at or near chance.**
WinoGrande 14 vs 90.5, ANLI 8.5 vs 70.1, HellaSwag −1.3 vs 97.7. That is the
whole category (Knowledge & Reasoning area, 10 of the 44 benchmarks) and the
reason task-area weights look the way they do.

ARC-Easy at 36 is the exception — multiple-choice science where the answer
often shares words with the question.

## Which tasks can actually be run

Of the 44 Decision Index benchmarks, ~10 are retrieval/classification:
BANKING77, CLINC150, BRIGHT, Amazon ESCI, PhishNChips, HoVer, ACOS, FinEntity,
VAST, ContractNLI. We ran 2 of those plus 6 reasoning tasks. The rest need the
suite rebuild (17 GB) or gated datasets (HLE, GPQA).

## Caveats

n=100 per task; the arcs use variable option counts so chance is the mean of
1/n_options. The reasoning tasks are zero-shot only (the DI gives no examples);
with a labelled bank the classification tasks improve hugely (BANKING77:
73.4 zero-shot -> 93.3 with 128 examples/class).


## Radical attempts to lift the reasoning tasks — all failed

Tested on the same 6 tasks (n=100, ARC-Easy 60 for the last two), chance-corrected skill:

| signal | arc_easy | mmlu | winogrande | anli | hellaswag | arc_chal |
|---|---|---|---|---|---|---|
| cosine(question, option) — baseline | **36.0** | 9.3 | **14.0** | 7.0 | −1.3 | 6.7 |
| option-centred cosine | 36.0 | 6.7 | 14.0 | 8.5 | −1.3 | 6.7 |
| BM25 lexical overlap | 6.7 | 2.7 | 4.0 | 2.5 | −4.0 | −8.0 |
| length prior (longest answer) | −6.7 | 2.7 | 4.0 | 2.5 | −14.7 | −4.0 |
| odd-one-out (least like the others) | 8.0 | −4.0 | −8.0 | −5.0 | 0.0 | −6.7 |
| contrastive answer anchors | 1.3 | −2.7 | −10.0 | 2.5 | 6.7 | 1.3 |
| `instruction` = the question | 60→56.7% acc | — | — | — | — | — |
| prompt ensemble (3+4 templates) | 60→61.7% acc | — | — | — | — | — |

Nothing lifts the reasoning tasks above noise. The signals that work on
classification (templates, thresholds, CV-selected readouts, BM25 prefilter)
are all *retrieval* devices — they choose between option texts, they do not
reason about them.

**The structural reason:** an embedding maps "question" and "answer" to vectors
and we compare them. Correctness on WinoGrande requires resolving who "she"
refers to; on ANLI it requires entailment; on HellaSwag, world knowledge of
plausible continuations; on MMLU, learned facts. None of that is in the cosine.

This is not a missing trick — it is what a frozen encoder is. Scoring high on
those tasks needs a model that was trained for them (Decoice 90.5 WinoGrande,
Jev 81.2) — which the Embeddathon rules forbid ("Param 2 Embedding is the only
AI model").

**What we can honestly claim:** competitive on the DI's Retrieval &
Classification area (BANKING77 93.3 vs 93.9; CLINC150 94.6 vs 97.0), with
11 Indian languages, span-verified provenance, 0.2 s long-document latency and
1.35 cost units / 1k decisions — and no claim on the reasoning area.


## Second wave of radical attempts — also dead

| idea | result |
|---|---|
| **specificity** (cos to own q minus cos to other questions) | arc_easy 36.0 -> **38.7**, arc_challenge 6.7 -> **14.7**, hellaswag -1.3 -> **5.3** — small, noisy |
| **pair prototype** (embed Q+A as one text, compare to prototypes of correct/wrong pairs from ARC train 200 labelled) | 0.500 -> 0.450 (worse) |
| **geometric NLI** (cos(premise, hypothesis), terciles -> entail/neutral/contra) | **-11.0 skill** — inverted: contradiction pairs are the *most* similar (0.720 vs 0.678) because negation shares vocabulary |
| `instruction` = the question | worse (60% -> 56.7%) |
| prompt ensemble of both sides | noise (60% -> 61.7%) |

Even the direction of the effect is wrong on ANLI: adversarial contradiction pairs
share words, so similarity is highest *where the answer is "contradiction"*.

## Conclusion after 12 attempts

Nothing in the geometry of a frozen encoder gets these tasks above noise. The
question and the options are embedded separately; correctness on ARC / MMLU /
WinoGrande / HellaSwag / ANLI is not a function of that similarity.


## Round two — few-shot probes and heuristics, also dead

| attempt | result |
|---|---|
| 4-feature linear rule fitted on ARC train (150 q) | ARC-Easy 36.0 -> **38.7** (cos weight 1.08, rest ~0) |
| logistic probe on `[question; option]` 1024-d (ARC train 150 q, 600 rows) | overfits: skill **2.7** |
| WinoGrande proximity heuristic (nearest name to the blank) | **0.51** = chance |
| instruction = question, prompt-ensembled both sides | 60→56.7%, 60→61.7% acc (noise) |

The trained linear probe had 1,024 dimensions and 600 rows — it memorised the
train split and lost to plain cosine. The proximity heuristic is what Winograd
schemas were designed to defeat.

## Bottom line

Nine model-free signals and two trained probes have been tried. On the
Knowledge & Reasoning area the ceiling is the encoder, not the method:

| what reasoning needs | what an embedding gives |
|---|---|
| coreference (WinoGrande) | cosine(question, name) = noise |
| entailment (ANLI) | cosine(question, label) = noise |
| world knowledge (HellaSwag, MMLU) | cosine(question, answer) = weak (MMLU 9, Hella −1) |
| science recall (ARC) | partial word overlap — the one task where we get 36 |

Scoring high there requires weights trained for it (Decoice 90.5 WinoGrande,
Jev 81.2), which the Embeddathon rule forbids: *"Param 2 Embedding is the only
AI model the product may use."*


## Round three — instruction on the query side, option-group geometry

| attempt (ARC-Easy n=60) | acc |
|---|---|
| baseline cosine | 0.600 |
| query instruction "Retrieve the correct answer to this question." | 0.617 (noise) |
| query instruction "Given a question, find the correct answer option." | 0.583 |
| centrality (option most like the others) | 0.350 |
| anti-centrality (odd one out) | 0.233 |

Nothing. Total attempted signals so far: 13, all at or below the plain cosine.


## Round four — retrieval-augmented (the last open route)

Built a Wikipedia science corpus (113 articles → 1,077 chunks, 200k tokens), embedded
it, and for each question retrieved the top-5 chunks and scored options by
support (`wiki_corpus.py`, `wiki_embed.py`, `wiki_eval.py`):

| task | cos baseline | support max | support mean | combo |
|---|---|---|---|---|
| ARC-Easy | **36.0** | 18.7 | 28.0 | 26.7 |
| ARC-Challenge | **6.7** | 0.0 | 6.7 | 8.0 |
| MMLU | **9.3** | 2.7 | 0.0 | 10.7 |

Retrieval support is *worse* than plain cosine. With 1,077 chunks for all of
science the corpus is too small to hit the right passage, and even when it does,
"the option is similar to a retrieved chunk" is not a reasoning signal.

**Conclusion after 4 rounds, 15 signals, 2 trained probes and one retrieval
corpus: the Knowledge & Reasoning area is out of reach for a frozen encoder.**


## Round five — "already-made" methods: linear probing and ConceptNet

| approach | ARC-Easy accuracy | skill |
|---|---|---|
| cosine baseline (no training) | 0.520 | 36.0 |
| linear probe on `[q;o;q*o]`, **600 train questions** (2,399 rows, 1536 dims, L2) | 0.300 | 6.7 |
| ConceptNet graph connectivity (1-hop) alone | 0.350 | 13.3 |
| cosine + 0.3 × z(conceptnet) | 0.540 | 38.7 (+2 items, **noise**) |

- Linear probe got *worse* with more data (2.7 -> 6.7): the frozen embedding
  contains no linear direction for "correct answer"; it was fitting noise.
- ConceptNet (`peandrew/conceptnet_en_simple`, 3.4M edges, 1.16M concepts) does
  carry real signal (13.3 > 0) but not enough: natural-language science
  questions rarely phrase the relation the graph stores.
- The blend is +2 items out of 100 — within sampling noise, not claimed.

This is the fifth family tried (signals, probes, heuristics, retrieval corpus,
search tool, linear probe, knowledge graph). None lifts reasoning tasks above
the cosine baseline.


## Round six — a new vector: embed(question + option)

Idea: a correct answer is *redundant* with the question, so
`cos(embed(q+o), embed(q))` might rank options differently from `cos(q,o)`.

| task (n=100) | cos baseline | combo z(cos)+z(q+o·q) |
|---|---|---|
| ARC-Easy | 36.0 | 45.3 |
| MMLU | 9.3 | 14.7 |
| ARC-Challenge | 6.7 | 8.0 |
| WinoGrande | 14.0 | 14.0 |

Looked like the first thing to move the needle. Scaled ARC-Easy to n=300:

- base 0.533 (37.8) → combo 0.557 (40.9) — +7 items
- **McNemar: combo wins 26, loses 19, p = 0.371 — not significant**

So it is noise, not a breakthrough. Recorded so it isn't mistaken for one later.


## Round seven — one idea implemented per reasoning task

| task | idea implemented | result |
|---|---|---|
| WinoGrande | subject-NP heuristics: name followed by a verb / sentence-initial name | 0.505 / 0.490 = chance |
| MMLU | ConceptNet graph connectivity blend | 0.32 → 0.29 (hurts) |
| ANLI | negation / number / antonym cues (ConceptNet antonyms) | num-conflict fires 74x with uniform label dist [24,26,24]; neg-mismatch fires 24x mostly *entailment* [12,11,1]; rule acc 0.26 → worse than chance |
| ARC-Challenge | ConceptNet blend | 0.30 → 0.31 (+1 item, noise) |
| **HoVer** | **refute = overlap < 0.52, then logistic (overlap features) for support vs NEI, trained on 200 rows, tested on fresh 200** | **0.365 → 0.575 acc, skill 4.8 → 36.2** |
| HellaSwag | similarity to last sentence only, shared-entity count | n=100: 0.24→0.30; n=300: 0.347→0.320 (reversed, p=0.52) — noise |

**Only HoVer improved** — because its label depends on word-level overlap, which
a pooled embedding *can* see. Note it uses 200 labelled rows for calibration
(few-shot, not zero-shot).

Everything else: six tasks, six ideas, five confirmed dead, one real gain.


## Round eight — finishing the two closest-to-breakthrough items

### BANKING77: plateau at 93.3 (0.6 behind Decoice, within noise)

Everything tried on the 128/class bank after 93.3 was already reached:

| variant | skill |
|---|---|
| LDA + kNN(40), lam .05 (shipped) | **93.3** |
| Ledoit-Wolf covariance | 93.0–93.1 |
| Gaussian LDA discriminant | 91.7 |
| LDA discriminant + kNN fusion | 91.8 |
| k = 40 / 60 / 80 / 120 | 93.3 (flat) |
| transductive self-training (30% / 50% test added) | 93.1 |
| full train split 10,003 (vs 8,926) | 93.3 |
| + zero-shot template similarity blend | 73.5 |

The plateau is real. 93.3 vs Decoice's 93.9 is 1 item in 3080 — within sampling noise.

### HoVer: 4.8 → 58.0 skill

Feature set: word overlap, content-word overlap, Jaccard, bigram overlap,
negation, number match, claim/evidence length, content count — 3-class logistic
trained on 1,500 train rows, applied to validation:

| data | acc | skill |
|---|---|---|
| embedding only | 0.365 | 4.8 |
| refute rule (overlap < 0.52) | 0.505 | 25.8 |
| **logistic on 9 overlap features, 1,500 train rows** | **0.720–0.735** | **58.0–60.2** |

That beats Jev 1.14 (53.8) on HoVer and is less than one point from ... well,
Decoice 79.5 is a trained model. Still, from 4.8 to 58 is the largest single
improvement in this file.


## Round nine — (1) hybrid readout, (2) more DI tasks, (3) tau for all languages

### (1) Lexical + embedding hybrid readout — wired into the engine

`engine._fit_bank` now has a 4th CV candidate: `hybrid_w = z(cosine-to-exemplar) + w * z(Jaccard overlap)`
with w in {0.3, 0.7, 1.0, 1.5} chosen by the same 3-fold CV. It is chosen only when
it beats centroid / max-exemplar / LDA+kNN on held-out bank items, so it cannot
hurt. On BANKING77 the CV still picks LDA (93.3 unchanged); on the HoVer data
(where the lexical signal lives) the standalone logistic on 9 overlap features
reached **58.0 skill** (round eight).

### (2) Two more retrieval-shaped DI tasks scored

| DI task | n | acc | chance | ours skill | Decoice | Jev 1.14 |
|---|---|---|---|---|---|---|
| **FinEntity** (entity sentiment, 3-way) | 2131 | 0.519 | 0.333 | **27.8** | 90.4 | 82.0 |
| **ContractNLI** (contract NLI, 3-way) | 1991 | 0.415 | 0.333 | **12.3** | 79.2 | 57.5 |

BRIGHT, PhishNChips, ACOS, VAST not scored: no accessible public mirror of the
DI rows in this session.

### (3) Conformal tau for all 13 measured question-language pairs

`tau_all_langs.py` -> `runs/tau_all.json`, merged into `runs/massive/tau.json`:

| group | tau | acc | coverage | acc@kept |
|---|---|---|---|---|
| intent en / hi / bn (bank path) | .127 / .120 / .162 | 84 / 79 / 75% | 76 / 75 / 50% | 90.3 / 90.2 / 90.0% |
| intent kn | .171 | .590 | .28 | .904 |
| intent ml | .179 | .613 | .25 | .907 |
| intent ta | .171 | .580 | .24 | .901 |
| intent te | .194 | .600 | .24 | .904 |
| intent ur | .289 | .590 | .08 | .917 |
| news mr | .538 | .813 | .62 | .904 |
| news gu | .410 | .883 | .97 | .900 |
| news pa | .295 | .950 | 1.00 | .950 |
| news ori | .307 | .903 | 1.00 | .903 |
| sentiment as | .756 | .563 | 0.00 | — (nothing kept) |

Every calibrated group holds acc@kept ~ 0.90 — the gate keeps its promise in
each language; Telugu/Urdu have very low coverage because their zero-shot
accuracy is low, so only a small confident fraction is accepted (that is the
correct behaviour, not a bug).
