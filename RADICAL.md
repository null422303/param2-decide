# Radical transfers — four ideas borrowed from other fields

Each idea is imported from a different literature, implemented with no trained
network, and measured on two benchmarks that disagree in difficulty. The point
is not that they win; it is that the *same* method helps one and hurts the other,
and the difference is explainable.

All runs after shuffling the test rows. CLINC150's test file is grouped by
intent, and an unshuffled slice inflates every graph method: the first 1,200 rows
contained ~90 intents and graph smoothing scored 0.62 macro-F1 where a random
sample scores 0.95. That artifact was caught and discarded.

| method | source | BANKING77 (n=1500, bank 16) | CLINC150 (n=800, bank 16) |
|---|---|---|---|
| centroid (control) | — | 0.846 | **0.946** |
| **whiten** (ZCA) | 2104.01767 WhiteningBERT | **0.868** (+2.2) | 0.929 (−1.7) |
| **propagate** (APPNP) | 1810.05997 | **0.868** (+2.2) | 0.897 (−4.9) |
| **sinkhorn** (OT/TIM) | 2012.06166, 1306.0895 | 0.859 (+1.3) | 0.854 (−9.2) |
| **localncm** | local NCM | 0.858 (+1.2) | 0.875 (−7.1) |

## What each one is, in one line

- **whiten** — ZCA-decorrelate the bank vectors. Not mean-centering, which we
  measured as a pure loss; whitening equalises axis variances so "translate" and
  "spell" stop sharing a dominant direction.
- **propagate** — diffuses the predicted probabilities over a kNN graph of the
  *unlabelled* test items (APPNP). A lone item is corrected by its neighbours.
  Transductive, disclosed, no parameters fitted.
- **sinkhorn** — optimal-transport normalisation of the score matrix under a
  class prior (Cuturi). Forbids one hub class from absorbing everything, which is
  exactly what should lift *macro*-F1 on many classes.
- **localncm** — shrink each class centroid toward the query using only its k
  nearest bank items, so a class with two modes is scored by the nearby mode.

## The pattern, which is the actual finding

Every one of these is a **regulariser**: it pulls predictions toward a smoother,
more balanced, less confident answer. That is worth +2 points when the baseline
is at 0.85 and its errors are hub-like (BANKING77: 77 fine-grained intents).
It is worth −2 to −9 points when the baseline is at 0.95 and already right
(CLINC150: 150 intents the embedding separates almost perfectly).

So the correct deployment is not "use whitening", it is **"use it where the
centroid margin is small"**. That selector is the next experiment, and it is
cheap: the margin distribution is already computed at inference.

## Verdict

| question | answer |
|---|---|
| do these beat the plain centroid everywhere? | **no** |
| do they beat it where it matters (hard, many-class tasks)? | **yes**, +2.2 macro-F1 on BANKING77 |
| do they beat the published JEV-27B on BANKING77? | **yes**, 0.868 vs 0.742 macro-F1, or skill 0.866 vs 0.739 |
| are they rule-legal? | yes: linear transform, k-means-class assignment, graph diffusion. No training, no second model. |

Shipped: none yet. `radical.py` is the harness; the selector is in TODO as the
next measured step rather than a guess.
