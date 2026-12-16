# Decoice 1.0.0 — can this engine beat it?

Answer: **no, not on the numbers Decoice publishes.** Below is the audit of why,
and the four places where the comparison is not theirs to win.

Source: decoice.com research release (2026-12-09), docs, pricing. Decoice is on a
waitlist, so no same-items head-to-head was possible — every number below is
either theirs (published) or ours (measured here on the same dataset).

## Their run of Decision Index 0.3 (chance-corrected skill, 0 = random)

| model | public index |
|---|---|
| **Decoice 1.0.0** | **73.9** |
| Prism | 66.2 |
| Torchcast Decision 27B | 65.1 |
| Cloudflare clef | 61.7 |
| Jev 1.14 | 60.3 |
| Jev 1.13 | 57.9 |

Area breakdown: Knowledge 64.4 · Language 75.0 · Retrieval 76.0 · Tools 89.0 ·
Arts 63.7.

## The two benchmarks we both ran

| benchmark | Decoice | ours (zero-shot) | ours (+ 16/class bank) |
|---|---|---|---|
| BANKING77 (skill, ×100) | **93.9** | 61.4 | 86.6 |
| CLINC150+OOS (skill, ×100) | **97.0** | 33.7 | 94.6 (no OOS rows) |

**Read the conditions carefully.** Decoice runs the DI zero-shot — no examples
supplied. Our zero-shot number is 61.4, so against their 93.9 we are 32.5 points
behind. Our 86.6 uses a reference bank of 16 labelled examples per option, which
the Embeddathon rules permit but the DI does not give. Even with the bank we are
7.3 points behind on BANKING77, and CLINC150 is not like-for-like (ours has no
out-of-scope rows).

## Their sealed house evaluation (2,805 judgments)

| model | accuracy | wrong at ≥90% conf | ECE | Brier |
|---|---|---|---|---|
| **Decoice** | **93.9%** | **27** | 0.033 | **0.098** |
| Prism | 89.4% | 66 | **0.020** | 0.160 |
| Jev 1.14 | 86.1% | 142 | 0.052 | 0.217 |

Our calibration on the one comparable measurement (MASSIVE fusion, 256d):
ECE 0.037–0.058; Banking77 ECE 0.046. That is in the same band — but our accuracy
is 86.6, not 93.9, so the comparison is not flattering to us.

## Speed: they win by an order of magnitude

| | typical 200-token request |
|---|---|
| Decoice (their server) | 141 ms |
| this engine, end to end | **215 ms** |

The earlier 2,300 ms was a fresh TLS handshake on every call: `httpx.post`
creates a new connection each time. One persistent `httpx.Client` per embedder
cut the round-trip from ~512 to ~307 ms and the whole decision from **2,300 to
215 ms** (`engine.decide`, warm connection, median of 6). We are now within
1.5x of Decoice's server-side number, not 16x.

## Context: they allow 98,304 tokens per scored input

Decoice: 98,304 tokens per (state + question), 128 questions, 256 KiB body.
Ours: the encoder truncates at **2,048 tokens** silently — but the engine chunks
into sentences, so there is no effective window (tested to 40,000 tokens, clause
found at depth 0.9). Different shape: they take one huge tensor pass, we take
many small ones at 8.6 s per 20k tokens.

## Where we do not lose

| axis | Decoice | this engine |
|---|---|---|
| **provenance** | returns probabilities only | returns the **verbatim span** the decision came from (0.812 hit on 20k-token docs) |
| **Indic coverage** | no Indic evaluation published | **0.752 hi / 0.725 bn** on MASSIVE, measured |
| **self-hosting** | hosted only, US region | Param2 is open-weight; the engine runs anywhere |
| **cost** | $0.042/Mtok, tokens billed per question | one embedding call per state, options cached forever |

None of these is a Decision Index win. They are reasons a buyer with Indic
traffic or an audit requirement might choose the smaller engine anyway.

## The honest line

> On the published Decision Index, Decoice 1.0.0 is ahead of this engine on both
> benchmarks we can compare — 93.9 vs 86.6 on BANKING77 (and 93.9 vs 61.4
> zero-shot), 97.0 vs 94.6 on CLINC150 — and roughly 16× faster end to end,
> because the embedding API is slower than their forward pass. We do not claim a
> win against Decoice. We claim a different point on the cost/audit/Indic axis.

What would change this: a Decoice API key (waitlist), identical items, paired
comparison — the same harness as `eval3.py` already runs against Prism.
