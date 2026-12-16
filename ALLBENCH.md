# All-benchmark sweep of the new stack

Same vectors, same splits, chance-corrected skill (0 = random, 100 = perfect).
`python3 allbench.py`

| benchmark | bank/class | centroid | ZCA | shrink-LDA | LDA + kNN(25) | best |
|---|---|---|---|---|---|---|
| **BANKING77** (77 classes) | 64 | 85.5 | 89.9 | 91.3 | **92.0** | LDA+kNN |
| MASSIVE en | 16 | **78.8** | 71.9 | 74.3 | 68.8 | centroid |
| MASSIVE hi | 16 | 70.5 | 68.7 | 71.3 | 67.0 | LDA |
| MASSIVE bn | 16 | **70.4** | 64.1 | 67.0 | 63.1 | centroid |
| MASSIVE en | 24 | **77.0** | 73.6 | 74.5 | 70.6 | centroid |
| MASSIVE hi | 24 | 70.7 | 71.0 | **72.6** | 69.5 | LDA |
| MASSIVE bn | 24 | **70.0** | 67.5 | 69.2 | 62.8 | centroid |
| **CLINC150** (150 classes) | 16 | **94.6** | 93.2 | — | — | centroid |

## The finding: the stack needs a big bank to estimate covariance

Shrinkage LDA computes a 512 x 512 within-class covariance. At 16 examples per
class that is 16 x 512 numbers per class to estimate 512 x 512 parameters — the
estimate is noise, and the transform makes things worse (MASSIVE en 78.8 -> 74.3,
CLINC150 94.6 -> 93.2). At 64 per class (BANKING77: 4,928 bank rows) it is the
best thing we have: 85.5 -> 92.0.

So the rule is not "use LDA", it is **"use LDA when the bank is large; otherwise
ship the plain centroid"**. Both numbers are in the same table so nobody has to
take one on faith.

## What the sweep says about the remaining gap

| | skill |
|---|---|
| ours, BANKING77, 64/class + LDA + kNN | **92.0** |
| Decoice 1.0.0, zero-shot | **93.9** |
| gap | **1.9** |

That is the closest this engine has come to a published decision model: 32.5
points behind zero-shot, 1.9 behind with a 64-example bank and a closed-form
linear discriminant. We do not claim a win - we claim the gap is now small
enough that more bank examples might close it.

## What does not change

MASSIVE (hi/bn): 70.5 / 70.4 centroid at 16/class. The LDA stack does not help
there, and Decoice publishes no Indic number to compare against.


## The selector: choose the readout by CV on the bank (generalised)

Corrected view - the earlier table compared LDA against the *centroid*, but the
engine's actual default for an exemplar bank is **max-exemplar** (per-class max
cosine). Against that, the LDA gain is +1.2, not +7.8; and max-exemplar is much
worse than centroid on MASSIVE. So no single method dominates:

| | BANKING77 16/class | BANKING77 128/class | MASSIVE en 24/class |
|---|---|---|---|
| centroid | 83.4 | 85.5 | **77.0** |
| max-exemplar | 86.5 | 92.1 | 67.8 |
| LDA + kNN | **88.1** | **93.3** | 69.8 |

Cross-validation on the bank picks the right one without a dataset-specific rule:

| dataset | CV centroid | CV max | CV LDA | picked | held-out result |
|---|---|---|---|---|---|
| BANKING77 16/class | 82.7 | 83.3 | **86.4** | lda | 87.2 |
| BANKING77 64/class | 85.4 | 90.8 | **91.3** | lda | 91.8 |
| MASSIVE en 24/class | **85.3** | 78.9 | 82.3 | centroid | 76.6 |

`engine.py` `_fit_bank` runs 3-fold CV over the bank (milliseconds) and stores
whichever of {centroid, max-exemplar, LDA+kNN} wins; `_method[qid]` records the
choice. Verified end to end: BANKING 16/class -> `lda` -> 87.2 skill; MASSIVE
en 24/class -> `centroid` -> 76.6.

Also fixed in passing: the centroid readout returned a 2-D score matrix when the
state had several sentence units; it now max-pools over units like the other
paths.
