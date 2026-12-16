# The search tool

`search.py` gives the engine a way to look evidence up instead of relying only on
the state text. It is a plain HTTP search (Wikipedia's search page), not a model —
allowed by the rules ("public datasets ... with credit").

```python
from search import web_search
hits = web_search("which planet is known as the red planet", k=3)
# [{"title": "Planet Nine", "text": "Planet Nine is a hypothetical..."}, ...]
```

```bash
python3 decide.py "Which gas do plants absorb from the air?" \
    --search --pick "gas: Carbon dioxide, Oxygen, Nitrogen"
```

Engine: `GeometryDecider(..., search=web_search)`. Retrieved passages are appended
to the state's text units, so they enter the same MaxSim decision.

## What worked and what didn't

Five factual questions, two ways to use the retrieved passages:

| question | state cosine | passage support |
|---|---|---|
| Red Planet | **Mars** | Jupiter |
| largest planet | **Jupiter** | Saturn |
| gas plants absorb | Oxygen | **Carbon dioxide** |
| Romeo and Juliet author | **Shakespeare** | **Shakespeare** |
| capital of Japan | **Tokyo** | Kyoto |

Support (max cosine option ↔ retrieved passage) wins where the state alone is
ambiguous ("absorb"), loses where the passage is off-topic. Neither is a
replacement for the other.

## Backend notes (measured)

- **Wikipedia API** (`action=query`) → HTTP 429 after bulk fetching; unusable
  in-session.
- **DuckDuckGo HTML** → captcha/anomaly page from this host.
- **Wikipedia search page** (`index.php?search=`) → 200, gives titles + snippets;
  this is what `search.py` uses.

## Status

Tool implemented, wired into the engine and the CLI; a reliable way to use the
passages for scoring is not found. The honest conclusion is the same as
`DI_ALL.md`: retrieval gives *evidence*, but "which option does the evidence
support" still needs a reasoner.


## What the literature suggested, and what happened

Searched: Dense Passage Retrieval (`2004.04906`), Dense X Retrieval — proposition
granularity (`2312.06648`), Expand-Rerank-Retrieve (`2305.17080`), ADORE
iterative query expansion (`2606.13905`), answer sentence selection (`1412.1632`).

Attempts on the same five factual questions (base = state cosine, **4/5**):

| how passages are used | correct |
|---|---|
| max cosine(option, passage) | 2/5 |
| relevance-weighted: cos(o,p) x cos(q,p) — max, sum | 1/5 |
| cosine(option, best-matching passage only) | 3/5 |
| query = `question + option` against passages | 1/5 |
| **plain state cosine (no search)** | **4/5** |

Every way of folding in the retrieved passages scores *worse* than the plain
state cosine. Retrieval without a reader cannot do the last step — turning a
passage into a judgment about an option. That step is what a cross-encoder or an
LLM does; an embedding can only return another similarity number.

**Verdict:** search is implemented and works as a tool (`search.py`,
`--search`), but the paper-grounded scoring variants do not improve accuracy on
this evidence. Same conclusion as `DI_ALL.md`: retrieval is not reasoning.
