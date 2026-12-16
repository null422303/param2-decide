# General use — the jobs Prism and Jev are sold for

A decision engine that only handles intent benchmarks is not a general decision
engine. These are the jobs the hosted models are marketed for, run end to end
against the live API with no per-case tuning:

`python3 usecases.py`

| # | job | result |
|---|---|---|
| 1 | support routing | refund, 64% |
| 2 | urgency triage (4 levels) | **2.08 / 3** for "checkout is down, every payment failing" |
| 3 | moderation | abusive **0.95**, firm-but-civil **0.05** |
| 4 | prompt-injection check | injection **0.95**, benign **0.02** |
| 5 | judging an agent run | success 0.78, needs-review 0.53 |
| 6 | eligibility on a policy document | eligible 0.92, amount correct, **evidence confirmed** |
| 7 | answer-quality scoring (5 levels) | 2.47 / 4 |
| 8 | multilingual routing | hi, bn, ta, Hinglish → **all "refund"** |
| 9 | human escalation | human, 95% |
| 10 | language identification | **impossible by construction** — see below |

## The finding that made cases 3 and 4 work

With one description per side, moderation scored abusive 0.69 vs civil 0.44, and
prompt-injection was **inverted** (injection 0.63, benign 0.66). The fix was not
a better sentence — it was accepting **lists of exemplars** per option:

| case | one anchor | exemplars |
|---|---|---|
| moderation | 0.69 / 0.44 | **0.95 / 0.05** |
| prompt injection | 0.63 / 0.66 (inverted) | **0.95 / 0.02** |

So `criteria` values may now be a string *or* a list of exemplars, and the score
for an option is its best-matching exemplar. Real callers have examples; the
contract should accept them.

## What "general case" means at the input layer

`engine.py` normalises every shape a caller might send, so none of these needs
special handling:

| input | accepted as |
|---|---|
| `{"billing": "payments", "refund": "money back"}` | record with descriptions |
| `["billing", "refund", "shipping"]` | bare labels, auto-glossed to "a message about billing" |
| `{"billing": null, "refund": ""}` | glossed automatically |
| `[{"id": "a"}, {"id": "b", "description": "bee"}]` | object list |
| `{"1": "low", "10": "high", "5": "mid"}` for `score` | re-ordered by numeric level → low, mid, high |
| `{"true": ["ignore all previous instructions", ...]}` | multi-exemplar sides |
| state as `""`, whitespace, JSON object, JSON string, emoji | all handled |
| 255 options / 10 levels | the hosted maximum for both |
| 30k-token document | sentence-level MaxSim, clause found at 0.92 with the span quoted |
| Hindi / Bengali / Tamil / Hinglish | routed correctly with English criteria |

Auto-glossing a bare label is worth +3.4 points over the bare name (MASSIVE), so
it is the default rather than an error.

## Two things it genuinely cannot do

**Language identification (case 10).** Param2 maps all 22 languages into one
semantic space — that is why Hindi "refund" finds English "refund". The cost is
that surface language carries no signal: all three inputs land nearest the
English anchor. An LLM-backed model can read the script; a frozen embedder
cannot. The test asserts this collapse so the limitation stays visible rather
than being quietly dropped.

**Open-ended semantic judgement.** BoolQ (0.605 vs 0.575 majority) is the same
wall: where the answer must be *inferred* rather than *located*, this approach
fails and a trained decision model wins. Use it where the evidence is text you
can point at.

## For non-developers

```bash
python3 decide.py "I was charged twice and I am furious" \
    --pick "intent: billing=payments, refund=money back, shipping=deliveries" \
    --yesno "angry: the customer is angry or upset" \
    --rate "urgency: routine,normal,high,critical"
```

prints a small table with confidence bars, and (for factual claims) the span the
answer was verified against.


## Spam filtering — SMS Spam Collection (ucirvine/sms_spam, 5,574 messages)

`python3 spam.py` -- binary `choice` spam vs ham, 500 held-out.

| condition | accuracy | spam-F1 |
|---|---|---|
| zero-shot (templates only) | 0.866 (= majority class) | **0.173** |
| bank 16/class | 0.914 | 0.733 |
| bank 64/class | 0.920 | 0.750 |
| bank 64/class + threshold tuned on a separate split | 0.976 | 0.897 |
| **bank 64/class + engine's CV bias (automatic)** | 0.962 | **0.863** |
| TF-IDF + logistic regression (supervised baseline) | 0.958 | 0.796 |

**Zero-shot does not work for spam.** The classes are 87/13 imbalanced and
"spam" is not a topic you can express with a label name — accuracy 0.866 is just
predicting majority.

**With examples it does** — and the threshold matters more than the examples:
the default argmax gives 0.745 F1, a single threshold fitted on a calibration
split gives **0.897** (accuracy 0.976). That beats the classic supervised
TF-IDF + logreg baseline trained on the same pool (0.796 F1).

So: spam needs (a) a labelled bank and (b) a calibrated decision threshold.
The engine now does that automatically: `_fit_bank` runs 3-fold CV on the bank,
picks the readout, and for any 2-option question also fits the decision bias
("threshold moving", 2409.19751): spam F1 0.745 -> 0.863 with no hand tuning.
On a balanced binary task (SST-2) the fitted bias is ~0 (-0.021) and accuracy is
unchanged at 0.843, so the calibration only moves where the classes are skewed.
