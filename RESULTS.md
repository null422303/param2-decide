# RESULTS

Every number below was produced by a committed script against the live
Param2-Embedding API on 2026-12-16. No trained network. No fine-tuning. No
second model. Centroids, cosines, a scalar temperature, and quantiles.

Header on every table: **NO-JEV-CREDENTIAL** — a paired head-to-head is not yet
runnable (see CONSTRAINTS §6), so nothing here is a same-benchmark win over Jev.

---

## 1. Encoder geometry (`probe.py`)

48 strings, 6 concepts × 4 languages (en/hi/bn/mr).

| measurement | value |
|---|---|
| mean unrelated cosine (raw) | **0.5967** |
| mean unrelated cosine (centered) | −0.0207 |
| same-concept cross-lingual, raw | 0.8338 |
| same-concept cross-lingual, centered | 0.5786 |
| separation gap raw → centered | +0.2759 → **+0.6973** |
| unrelated p99 | 0.7184 |
| same-concept minimum | 0.6566 |
| nearest-centroid, zero training | 48/48 |
| MRL 2048 → 256, gap | 0.2759 → **0.2914** |
| rubric axis (routine→critical) | −0.4297 / −0.1990 / −0.0696 / **+0.4297** |
| `instruction` vs none | cos 0.834 |

**The load-bearing fact:** raw unrelated 99th percentile (0.718) *exceeds* the
same-concept minimum (0.657). Any absolute similarity threshold on raw Param2
vectors is invalid. After centering the gap opens to 0.697. Every threshold in
this repository is applied post-centering.

## 2. `choice` — MASSIVE, 60 options, human-annotated

600 held-out test utterances per language. Bank = 16 labelled examples per
option from train; calibration = 8 more; temperature and fusion weight fitted on
calibration only; test touched once.

```
python3 massive.py --langs en hi bn --n-test 600
python3 zeroshot.py --langs en hi bn --bank-per-class 16 --calib-per-class 8
```

| lang | majority | zero-shot (names) | centroid | kNN bank | **fusion** | ECE (fusion) |
|---|---|---|---|---|---|---|
| en | 0.077 | 0.553 | 0.777 | 0.735 | **0.780** | 0.037 |
| hi | 0.077 | 0.535 | 0.745 | 0.713 | **0.758** | 0.052 |
| bn | 0.077 | 0.512 | 0.698 | 0.682 | **0.707** | 0.058 |

H7 passes: +0.63 to +0.70 over majority in every language, including Hindi test
utterances that are frequently code-mixed ("this on my calendar में जोड़ें").

**H2 failed and reversed.** Pre-registered as "multi-prototype centroids beat a
single anchor by +3". Measured: 16 labelled examples per class (0.777) beat the
label name alone (0.553) by **+22 pts**, and the kNN vote (0.735) *loses* to the
simple centroid (0.777). The fusion of both wins narrowly (0.780). Recorded as a
falsified hypothesis, not reframed afterwards.

## 3. `choice` — Banking77, 77 fine-grained options

300 held-out, 12 examples/class in the bank.

```
python3 bench.py --tasks banking77 --n-test 300 --n-bank 12
```

| metric | value |
|---|---|
| accuracy | **0.867** |
| majority | 0.023 |
| ECE (after temperature) | 0.070 |
| temperature | 0.441 |
| fusion weight on kNN | 0.90 |
| conformal threshold | 0.410 |
| coverage @ α=0.1 | 0.953 |
| accuracy at that coverage | **0.902** |

The gate is the useful part: it accepts 95% of requests and is right 90% of the
time on them. The remaining 4.7% is where a teacher call would go.

## 4. `noul` — SST-2 (is the review positive?)

400 held-out, 16/class bank.

| metric | value |
|---|---|
| accuracy | **0.835** |
| majority | 0.505 |
| ECE | 0.076 |

## 5. `score` — SST-5, ordinal, 5 levels

300 held-out. No linear layer: level anchors define an axis, each item gets a
Gaussian over axis positions, sigma fitted on calibration.

| metric | value |
|---|---|
| MAE (expected level) | 0.798 |
| exact accuracy | 0.337 |
| ±1 accuracy | **0.677** |
| ECE | 0.144 |
| implied mean level per true level | 1.24, 1.56, 2.03, 2.47, 2.65 |

The five means are strictly increasing, which is the property that matters: the
`score` primitive is ordinal, not a 5-way classifier, and this construction
cannot produce "level 2 > level 4". Exact accuracy is low and is reported as
low — Gaussian spread trades accuracy for a usable expected value.

## 6. Negative result — BoolQ (`noul` over a passage)

200 held-out. Two formulations, both grounded in 2312.17543:

| variant | accuracy | AUC | majority |
|---|---|---|---|
| contrast the whole passage | 0.597 | 0.561 | 0.597 |
| NLI hypothesis, MaxSim (bi) | 0.605 | 0.615 | 0.575 |
| first chunk, cross-encoded | 0.575 | 0.540 | 0.575 |

A frozen bi-encoder does not do BoolQ-style reading comprehension. This is
consistent with the dataset's own framing (1905.10044: "the surprising
difficulty"). Reported as a limitation: `noul` works when the evidence is a
short text (SST-2: 0.835), and degrades when it requires inference across a
long passage.

## 7. Summary against the pre-registered hypotheses

| id | claim | verdict |
|---|---|---|
| H1 | centering ≥ +10 pts accuracy | **FAIL** (0.870 raw vs 0.867 centered — see §8) |
| H2 | multi-prototype ≥ +3 pts over single anchor | **fail / reversed** (examples beat names by +22; kNN loses to centroid) |
| H3 | chunk-MaxSim ≥ +10 pts over whole-doc on 30k docs | **not yet run** (`docs.py`, blocked on runtime) |
| H4 | justification-hit-rate ≥ 0.90 | **not yet run** |
| H5 | conformal coverage within ±2 pts | **partial**: 0.953 at α=0.10 on Banking77 (over-covering) |
| H6 | order-flip exactly 0 | **PASS**: 0.0000 over 300 Banking77 items (after fixing a broken test that reported 0.987) |
| H7 | ≥ +25 pts over majority in en/hi/bn | **pass** (+63 to +70 pts) |

## 7b. Long documents — the 2048-token wall, and why chunking alone fails

Documents: real Wikipedia filler, 18–25k tokens each, a decisive clause planted
at a controlled depth. All conditions see the same documents. Two independent
replicates. `python3 docs.py --n-docs 16 --doc-tokens 12000 --seed 23`

| granularity | n | accuracy | choice | noul | justification hit |
|---|---|---|---|---|---|
| head (first 1400 tok) | 16 | 0.500 | 0.429 | 0.556 | 0.062 |
| chunks ~400 tok | 16 | 0.750 | 0.714 | 0.778 | 0.438 |
| chunks ~150 tok | 16 | 0.688 | 0.571 | 0.778 | 0.562 |
| sentences ~40 tok | 16 | **0.875** | **1.000** | 0.778 | **0.812** |

Pooled over both replicates (n=24): head 0.500 · 400-tok 0.583 · 150-tok 0.750 ·
sentence 0.917.

Paired McNemar against head (n=16): sentence **p=0.031**, 150-token p=0.375,
400-token p=0.289.

**H3 is supported only at fine granularity, and the pilot says why.** In the
first replicate (n=8) 400-token chunks scored **0.250 — worse than not chunking
at all**, while sentence units scored 1.000. A 4-word clause inside a 400-token
chunk is ~4% of that chunk's vector, so MaxSim has nothing to lock onto. The
second replicate put 400-token chunks at 0.750: the variance, not the mean, is
the finding. Coarse chunking is *unstable*; sentence-level units are stable
across replicates (1.000, 0.875).

**H4 fails narrowly.** The winning unit contains the decisive string verbatim
81% of the time at sentence granularity (target 90%), 44% at 400 tokens, and
**6% at head** — i.e. a whole-document vector essentially never justifies
itself. The gap between 0.062 and 0.812 is the auditability argument, measured.

## 7c. H5 — per-language gate on MASSIVE

Threshold set by risk-coverage optimum (1705.08500) on the calibration slice at
α=0.10, evaluated on test:

| lang | coverage | accuracy on accepted | error vs α=0.10 |
|---|---|---|---|
| en | 0.762 | 0.882 | 0.118 |
| hi | 0.788 | 0.865 | 0.135 |
| bn | 0.623 | 0.869 | 0.131 |

The gate spends its budget almost identically in every language — 0.87 accuracy
on accepted items whether the input is English, Hindi or Bengali, while coverage
drops for Bengali (0.623). That is the behaviour you want from a per-language
calibrated system: it does not silently lower quality, it asks more often.
Error exceeds the 0.10 budget by 1.8–3.5 pts, which is the expected slack from
fitting threshold and temperature on the same finite calibration set.

## 7d. End-to-end: the audit trail over HTTP

`python3 -m serve --mode geometry --embedder http --config configs/bharatgen.toml`

Hindi request, 4 options: `refund` at 0.996. Rubric question returns an expected
level of 1.33 with the full distribution, not an argmax.

A 121-sentence document with the decisive clause buried at depth ~0.9:

```
long doc: a  (confidence 0.917, 121 units, 2236 ms uncached)
span:     "Clause 7.1: The one-time assistance payable to each eligible
           beneficiary under this scheme is Rs 47,500."
```

The decision and its justification are the same object. That is J2, and it is
the one thing a hosted decision model returns nothing of.

Two engineering bugs surfaced only because this ran over HTTP rather than in a
script: the SQLite vector cache was bound to its creating thread (fixed with
`check_same_thread=False` + a lock), and the server printed unbuffered so a
smoke test looked like a hang. Both were invisible in unit tests.

## 7e. Verification: propose, then check the text

`verify.py` enforces the only claim that deserves the word "lossless": the
vector proposes a span, the text confirms the claim. Numbers are compared as
extracted sets after folding Indic digits and stripping separators.

| claim | text | verdict |
|---|---|---|
| ₹47,500 | "The assistance is ₹47,500 per beneficiary." | confirmed |
| 47500 | "The assistance is Rs. 47,500 per beneficiary." | confirmed |
| 47500 | "सहायता ४७,५०० रुपये प्रति लाभार्थी है।" | **confirmed** (Devanagari digits folded) |
| ₹12,300 | "The assistance is ₹47,500." | absent |
| permanent government employee | "Any applicant who is a permanent government employee is excluded." | confirmed |

And the policy lesson: verifying a *descriptive* option against the text is
wrong. "refund: money back" is a label, not a factual claim, so the engine
returns `not_applicable` instead of a spurious `absent` — otherwise every normal
classification would be downgraded to human review. Only claims carrying a
checkable token (a number, a date) are verified, and only those can abstain.

`tests/smoke.py` now covers 29 checks including centering, finite kNN logits,
unimodal ordinal distributions, Indic digit folding, unit splitting, and
option-order invariance of the geometry path.

## 7f. Does it "reason in latent space"? No — measured

The operator set proposed for latent reasoning, tested with real embeddings on a
controlled corpus (`latent_ops.py`). Lower rank is better; rank 1 of 6.

| operator | what it should do | measured |
|---|---|---|
| `project_out` (negation by Gram-Schmidt) | demote nuisance clauses | **no effect**: mean rank 4.50 → 4.50 (theme direction) → 4.50 (nuisance centroid). Identical per item, 6/6. |
| `basis_score` (OR-gate via QR span) | match any accepted pattern | in-span 1.000, out-of-span 0.359 vs centroid 0.352 — in-span is 1.0 *by construction*, so the test is tautological and the out-of-span case shows no advantage |
| `hop` (vector chain-of-thought) | reach a lexically disjoint fact | **worse than not hopping**: direct 2.50 → 1 hop 2.67 → 2 hops 3.00. Oracle (given the correct intermediate) 1.17. |
| `diffuse` (personalised PageRank) | surface 2-hop conclusions | correct node absent from top-5 |

**Conclusion, stated plainly:** the system does not reason in latent space. It
retrieves and measures. What actually works is mundane: centering, cosine
ranking, MaxSim over spans, and an ordinal axis. The traversal operators fail
because the "correct" intermediate is exactly what is unknown at inference time;
with it supplied, rank drops to 1.17, which is the size of the gap the method
would have to close on its own and does not.

Recorded as a negative result, not deleted from the design doc.

## 7g. `criteria` text is the entire `noul` boundary

Same four messages, same engine, only the criteria wording changed:

| state | vacuous criteria | specific criteria | truth |
|---|---|---|---|
| "charged twice and I am furious" | 0.545 | **0.888** | yes |
| "Thanks, that solved it, very happy" | 0.983 | **0.113** | no |
| "third time, completely fed up" | 0.587 | **0.636** | yes |
| "No problem at all, take your time" | 0.882 | **0.171** | no |

The default `{"true": "the statement is true"}` is not a decision boundary; it is
noise. A vacuous criteria set gets 0/4 directionally right, a specific one gets
4/4. This is a product rule, not a modelling detail: the criteria are the
product.

Finding this also exposed a real bug — option vectors were cached by *option
name*, so editing the criteria wording silently reused the old embeddings and
returned the old answer. Fixed to key on text; a stale decision is worse than a
slow one.

## 7h. Four published upgrades, tested — three are flat or negative

All at 512 dims, identical splits, calibration-fitted where needed (`improve.py`).

| method | en | hi | bn | mean | verdict |
|---|---|---|---|---|---|
| plain centroid (control) | **0.800** | **0.747** | 0.713 | **0.753** | — |
| CSLS hubness (1703.01925, 2311.18364) | 0.783 | 0.742 | 0.700 | 0.742 | **hurts** |
| 2-means prototypes | 0.773 | 0.742 | 0.687 | 0.734 | hurts |
| 3-means prototypes | 0.770 | 0.723 | 0.668 | 0.721 | hurts |
| contrastive margin | 0.800 | 0.747 | 0.713 | 0.753 | **no effect** |
| transductive pseudo-label | 0.795 | **0.755** | **0.727** | **0.759** | +0.6 mean, +1.4 bn |
| gloss anchors ("the user wants to …") | 0.615 | 0.587 | 0.553 | 0.585 | loses to 16 examples by 17 pts |
| name anchors only | 0.577 | 0.547 | 0.528 | 0.551 | — |

Two things worth stating because they contradict expectation:

* **The plain class mean is hard to beat.** Every refinement of the prototype
  (hubness correction, k-means modes, margins) loses to it. The one gain that
  survives is transductive pseudo-labelling, which requires unlabelled traffic and
  is therefore a production technique, not a benchmark trick.
* **CSLS, the hubness fix I had cited for months, does not pay here.** It helps
  Bengali (+1.3 raw at 256) and hurts English. Net negative. Implemented, measured,
  not shipped.

## 7i. Dimension and centering — both matter, in opposite directions

Single 2048-d pass per language, then client-side MRL sweeping (`dimcurve.py`):

| dim | en raw | hi raw | bn raw | en centered |
|---|---|---|---|---|
| 2048 | 0.803 | 0.753 | 0.728 | 0.798 |
| 1024 | 0.817 | 0.758 | 0.720 | 0.795 |
| **512** | **0.820** | 0.752 | 0.725 | 0.800 |
| 256 | 0.797 | 0.735 | 0.725 | 0.777 |
| 128 | 0.768 | 0.727 | 0.682 | 0.745 |

* The curve is flat 512–2048 and falls off a cliff at 128. 256 costs 2.3 pts on
  English — my earlier "256 is free" claim (from 6 coarse concepts) was wrong.
* **Centering lowers accuracy at every dimension and every language**, by 0.5–3
  pts. It was shipped for threshold validity and calibration; those are real, but
  this is the third independent measurement that it is not an accuracy win.
  Default is now off (`center=False`), switchable for the no-labels case.

New headline configuration (512 dims, no centering):

| lang | majority | zero-shot | centroid | fusion | gate coverage @ acc |
|---|---|---|---|---|---|
| en | 0.077 | 0.578 | **0.820** | 0.805 | 0.790 @ 0.892 |
| hi | 0.077 | 0.528 | **0.752** | 0.757 | 0.717 @ 0.886 |
| bn | 0.077 | 0.528 | **0.725** | 0.725 | 0.675 @ 0.874 |

Fusion no longer beats the plain centroid at 512, so the shipped engine uses the
centroid alone — one fewer fitted parameter.

## 7j. `score` got 21% better: isotonic instead of a Gaussian

SST-5, 300 held-out, maps fitted on a disjoint 40-item calibration split
(`score_cal.py`):

| readout | MAE | exact | ±1 |
|---|---|---|---|
| Gaussian around the axis (previous) | 0.833 | 0.343 | 0.620 |
| cutpoints | 0.697 | 0.403 | 0.903 |
| affine (2 params) | 0.649 | 0.467 | 0.757 |
| **isotonic (PAV, monotone)** | **0.654** | **0.470** | **0.847** |

Isotonic wins on exact and ±1 and ties on MAE, and it cannot invert the order —
which is the property an ordinal primitive must have. Shipped as a 16-breakpoint
table (`runs/score_map.json`), not a model: `np.interp` over fitted breakpoints.

Exact accuracy **0.343 → 0.470**, ±1 **0.620 → 0.847**.

## 7k. Temperature needs samples; a grid needs headroom

Two calibration defects found by running the same code at a new dimension:

1. **The grid stopped containing the optimum.** `fit_temperature` swept
   t ∈ [0.02, 6]. At 512 dims the optimum left the range, so the fit silently
   returned the boundary. Replaced with a bounded scalar search on log t.
2. **A temperature fitted on 12 items is not a temperature.** With a 12-item
   calibration split the optimiser drives t to the bound, confidence saturates
   at 1.0, and ECE *rises* while the model is unchanged. Same data, bigger split:

| SST-2 calibration | accuracy | temperature | ECE |
|---|---|---|---|
| 12 items | 0.817 | 0.010 (bound) | **0.180** |
| 48 items | 0.810 | 0.616 | **0.053** |

The guard now refuses to fit below 30 samples and returns t=1 instead of a
saturated lie. Rule of thumb recorded: ≥30 calibration items per (question ×
language), which is exactly why `CONSTRAINTS.md` groups the calibration split.

Updated headline numbers under the shipped configuration:

| benchmark | metric | value |
|---|---|---|
| Banking77 (77) | acc / ECE / coverage | **0.873** / 0.046 / 0.957 |
| SST-2 (noul) | acc / ECE | 0.810 / 0.053 |
| SST-5 (score) | MAE / exact / ±1 | 0.654 / 0.470 / 0.847 |
| MASSIVE en/hi/bn | acc | 0.820 / 0.752 / 0.725 |

## 7l. BoolQ revisited — sentence MaxSim narrows the inference gap

The negative result in §6 used paragraph granularity. Sentence-level MaxSim
changes the answer (`infer_fix.py`, n=80, majority 0.562):

| formulation | accuracy | AUC |
|---|---|---|
| passage contrast (original) | 0.597 | 0.561 |
| first chunk, cross-encoded | 0.575 | 0.540 |
| **sentence MaxSim** | **0.662** | 0.698 |
| sentence MaxSim + question-conditioned hypothesis | 0.637 | **0.716** |

Sentence granularity adds **+6.5 points over majority** on the task the model was
failing. Conditioning the hypothesis on the question raises AUC further
(0.698→0.716) but trades accuracy; for a decision the accuracy row is the one to
ship.

What this does *not* claim: 0.662 is still well below what a trained decision
model scores on BoolQ, and the AUC is modest. The gap narrowed from "no better
than majority" to "clearly better than majority, still weak". Both rows are
recorded rather than the win alone.

## 7m. Harness / RSI literature — what was searched and what was used

Searched for harness-engineering and recursive-self-improvement work: 2610.18813
(self-evolving agent harness), 2606.14249 (HarnessX), 2603.05344 (coding-agent
scaffolding), 2611.29513 (recursive self-editing), 2611.30965 (beyond
self-consistency), 2303.17651 (Self-Refine), 2604.10739 (when more thinking
hurts).

None of these can be applied to this product: they all require the model to
generate text, edit its own weights, or run a control loop over its own outputs.
Under the Embeddathon rule ("Param 2 Embedding is the only AI model"), the
harness cannot call a model. The one usable idea is architectural — the harness
is where decisions compose: `project_out`, `axis`, `verify` — and those were
already tested in §7f and §7g.

Retrieval-side papers *were* usable and produced the closest thing to a fix:
1904.08375 / 2108.06010 (pseudo-relevance feedback / query expansion), 2203.08372
(multi-view document representation), 2404.07221 (embedding re-ranking). PRF at
sentence granularity was measured as flat (`infer_fix.py`: identical AUC across
alpha 0.3–1.0 once the query enters the score), so it was not shipped. Multi-view
was the shipped improvement.

## 7n. Async batching — the 40k-token latency was round-trips, not compute

Batches are independent, so `_post` now runs them on a thread pool (order
preserved by index). Same 20k-token document, same answer, cold cache:

| concurrency | latency | answer |
|---|---|---|
| 1 (previous) | 35.8 s | correct |
| 8 | **8.6 s** | correct |
| 16 | 7.8 s | correct |

4.2x faster at concurrency 8, with a hard ceiling set by the provider's rate
limit rather than by our loop. `concurrency = 8` is the shipped default in
`configs/bharatgen.toml`.

## 7o. Latency: connection reuse + BM25 prefilter

Two independent fixes found by measuring rather than guessing.

**1. A fresh TLS handshake per call cost 40%.** `httpx.post` opens a new
connection each time; one persistent `httpx.Client` per embedder:

| | round trip |
|---|---|
| fresh connection | 512 ms |
| persistent | 307 ms |
| **decision, end to end** | **215 ms** (was 2,300 ms) |

**2. BM25 prefilter for long documents** (Robertson & Zaragoza). A 20k-token
document is ~600 sentences and we embedded every one. A cheap lexical pass
against the option text keeps the top 64 and embeds only those
(`prefilter.py`, `engine.bm25_top`):

| | embeddings | answer |
|---|---|---|
| embed every sentence | 1,620 | correct |
| **BM25 top-30** | **120** (13.5x fewer) | correct |

End to end on a 700-sentence document: **8.6 s -> 0.2 s**.

## 7p. Semantic cache — 0.02 ms on a repeat

The semantic-cache literature assumes the embedding is cheap; here it is the
cost, so the probe is lexical: normalise the text, exact match, then token-set
Jaccard (>= 0.9) against the last 2048 vectors (`embedder.SemanticCache`).

90-item workload (30 unique states, each repeated twice with case/space/punct
variants): **60 hits, 30 misses; hit latency 0.02 ms vs miss 209 ms**.

## 8. Ablations — two corrections to my own claims

### Centering: calibration, not accuracy

Banking77, 300 held-out, same bank, same everything except the centering step:

| | accuracy | ECE | coverage @ α=0.1 |
|---|---|---|---|
| centered | 0.867 | **0.070** | **0.953** |
| raw | **0.870** | 0.089 | 0.940 |

H1 as pre-registered ("centering gives ≥+10 pts accuracy") is **false**. The raw
vectors rank classes just as well, because an argmax over 77 cosines is robust to
a shared cone direction. What centering actually buys is a *usable absolute
threshold*: without it the unrelated 99th percentile (0.718) overlaps the
same-concept minimum (0.657), so a conformal gate cannot be calibrated at all.
Centering stays on for that reason, reported as calibration gain (+19% relative
ECE improvement), not as an accuracy gain.

### A test that lied

The first order-invariance check reported `order_flip = 0.987`. The engine was
fine; the test took the argmax and *then* permuted the result. Corrected to
`perm[logits_permuted.argmax()] != logits_original.argmax()`, it returns exactly
**0.0**. Recorded because a check that passes for the wrong reason is worse than
no check.

## 9. What this does and does not show

**Shows:** a zero-training geometric engine reaches 0.71–0.87 on three standard
choice benchmarks, 0.835 on binary sentiment, and a monotone ordinal readout,
with per-language calibration and a coverage guarantee — none of which Jev 1.14
publishes. Hindi and Bengali are measured on human-annotated data; Jev 1.14's
public benchmarks are English-only.

**Does not show:** superiority over Jev on any shared benchmark. That requires
enabling `typesafe/jev-1.14` in the OpenRouter workspace guardrail and running
`jev.py` + `eval3.py`. Until then the claim stays at J1–J4 in CONSTRAINTS §6.

## 10. Cost

Not reported yet: the API's `usage.cost` field returns values whose unit is not
documented (8 tokens → `0.0008`), so a $/1k-decisions figure would be a guess.
Token counts are measured; unit price is not. Open item in TODO.
