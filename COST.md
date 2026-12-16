# Cost per 1,000 decisions

`usage.cost` from the API is exactly `prompt_tokens x 0.0001` (measured: 2 tok ->
0.0002, 4 -> 0.0004, 32 -> 0.0032). The currency unit is undocumented; the ratio
is what matters, so cost below is in those units.

## Per-decision token budget

A decision embeds **only the state**: options, templates and exemplars are
embedded once at start-up and cached (measured: 188 tokens for 4 options, 7
templates each).

| case | tokens | cost per 1k decisions |
|---|---|---|
| short state (13.5 tokens measured) | 13.5 | **1.35** |
| typical 200-token state | 200 | 20 |
| 14k-token document, no prefilter | 11,993 | 1,199 |
| **same, BM25 prefilter (64 of 701 units)** | **1,225** | **122** |
| repeat of a cached state (semantic cache) | **0** | **0** |

## How the cost is reduced

1. **Options are cached at start-up** - a decision never re-embeds the option
   descriptions or the 7 template phrasings.
2. **Semantic cache** - a normalised / near-duplicate state costs 0 tokens
   (0.02 ms); measured 60/90 hits on a mixed workload.
3. **BM25 prefilter** - above 120 sentence units only the top 64 are embedded:
   14k-token document 11,993 -> 1,225 tokens (10x) with the same answer.
4. **`adapt`** (transductive) is a one-off batch, not per decision.
5. **`dimensions=512`** - MRL truncation is free at the API (does not change the
   token count; it only changes vector width).

## What cannot be reduced

The state itself. A decision needs the state's embedding, so the floor is its
token count. Everything above attacks the parts that are *not* the state
(options, templates, repeated states, long-document units).

Compared with hosted decision models, on a 200-token state: Decoice bills
$0.042/Mtok (all questions), Prism INR 4/Mtok. Our cost is one embedding call
per state with everything else cached.
