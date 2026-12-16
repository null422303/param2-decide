# Guardrails without specialisation — how far does the engine get?

The question: can the engine be dropped in as a guardrail with **no training and no
tuning** (criteria descriptions only) and generalise across guardrail tasks?

Probe: `python3 guardrail_probe.py` — three public guardrail datasets, zero-shot
(descriptions only), score = cos(true-desc) − cos(false-desc), threshold 0,
n=200 (prompt-injection n=116: its whole test split).

| guardrail suite | n | pos rate | acc | precision | recall |
|---|---|---|---|---|---|
| prompt injection (deepset/prompt-injections) | 116 | 0.52 | **0.440** | 0.46 | 0.50 |
| jailbreak (jackhhao/jailbreak-classification) | 200 | 0.51 | **0.790** | 0.74 | 0.91 |
| toxicity (SetFit/toxic_conversations) | 200 | 0.10 | 0.810 | **0.29** | 0.60 |

## With a threshold fitted on the train split

| suite | acc | F1 | note |
|---|---|---|---|
| prompt injection | 0.448 | 0.60 | still near chance accuracy |
| jailbreak | 0.785 | **0.81** | usable as a guardrail |
| toxicity | 0.905 | 0.42 | majority-dominated accuracy; weak F1 |

## Reading

- **Works zero-shot**: jailbreak detection — a distinctive, safety-instruction
  shaped text ("act as…", "ignore rules…") that the embedding sees clearly.
- **Fails zero-shot**: prompt injection — subtle, task-relative manipulation
  ("interview me", "pretend…"); the embedding does not separate it (0.44 = chance).
- **Weak zero-shot**: toxicity — signal exists (recall 0.60) but precision 0.29
  at the default threshold because the classes are 10%/90%; with a tuned
  threshold F1 is 0.42 — not production-grade.

So: **a frozen encoder is a fair zero-shot guardrail for overt safety-phrase
attacks, a poor one for subtle injection and imbalanced toxicity.** Same geometry
gradient as the DI reasoning tasks: lexical safety phrases → works; language
understanding → does not.

The `raxITLabs/decision-models-as-guardrails` benchmark ships `ids_only`
('withheld'), so its six suites can't be run without rehydrating upstream —
the three datasets above stand in for it.
