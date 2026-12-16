# Rule compliance audit (Embeddathon, bharatgen.com/events/embeddathon)

Quoted rules, verbatim:

1. "Param 2 Embedding is the only AI model the product may use. No LLMs, other
   embedding models or re-rankers may run inside it."
2. "You may use AI coding tools to write your code. The rule covers what runs in
   the product, not how it was built."
3. "The README must list every call the product makes to a model. A hidden model
   call leads to disqualification."
4. "API access is for your team only. Please don't share it."
5. "Work must be original. You may use open-source libraries and public datasets,
   with credit."

## Is a 128-example-per-class bank allowed?

**Yes.** It is a *lookup table of labelled examples* — data, not a model. The
vectors are produced by Param 2 Embedding, the class labels come from a public
dataset credited below, and the decision rule is cosine similarity plus a vote
(arithmetic, not a fitted network). Rule 5 explicitly allows open-source libraries
and public datasets with credit.

A bank is not training: `bank.json` is a row of (text, vector, label) tuples. The
"training" you are not allowed to do is fitting params of another model.

## The product path makes exactly one model call

`serve.py --mode geometry`, `decide.py`, and `engine.py` call:

| call | endpoint | purpose |
|---|---|---|
| `POST /v1/embeddings` | `api-3cf4b59f.bharatgen.com/v1/embeddings` | embed the state and the option texts |

No other model, endpoint, LLM, or re-ranker is reachable from that path — verified
by grepping imports (`serve.py` geometry path imports no client module).

## Grey areas that need a ruling (flagged, not hidden)

| item | STATUS | why |
|---|---|---|
| **shrinkage LDA** (`beat_lda.py`, 92.0 vs 91.4 skill) | **grey** | closed-form within-class covariance from labels; not an LLM/embedder/reranker and no gradients, but it is a *fitted* linear transform. A strict reading could call it a model. |
| **ZCA whitening** | fine | unsupervised: uses the vectors, no labels |
| **kNN (soft vote)** | fine | standard nonparametric vote; the rules explicitly bless "reference bank with k-NN" |
| **nearest centroid** | fine | class means of bank vectors, cosine argmax |
| `--mode learned` (neural MLP head) | **out of scope** | this is a trained neural network — it must not ship in the submission; the default is `--mode geometry` |
| `--escalate --teacher jev` | **must stay off** | calls Jev/Decoice — another model in the loop; default is off |
| `prism.py`, `jev.py`, `distill.py`, `eval3.py`, `di_eval.py` | **benchmark tools** | they call Prism/Clef/Jev/DIS to compare. They do not run in the product. Listed in README so nothing is hidden. |

If the organizers rule LDA out: **ship the kNN variant (91.4) instead of LDA+kNN
(92.0)**. The delta is 0.6 skill points; the rest of the stack (bank, cosine,
vote) stays legal.

## Dataset credits (rule 5)

| dataset | source | licence |
|---|---|---|
| MASSIVE (intent, en/hi/bn) | `mteb/amazon_massive_intent` | Apache-2.0 |
| BANKING77 | `PolyAI/banking77` | CC-BY-4.0 |
| CLINC150 | `FastFit/clinc_150` | CC-BY-3.0 (CLINC150) |
| SST-2 / SST-5 | `SetFit/sst2`, `SetFit/sst5` | CC-BY-4.0 (SST) |
| BoolQ | `google/boolq` | CC-BY-SA-3.0 |
| filler text for long-doc tests | Wikipedia API | CC-BY-SA-4.0 |

## What to change before submitting

1. README lists **one** model call (added — see "Model calls" section).
2. Dataset credits added (above).
3. Run the submission in `--mode geometry` only; do not pass `--escalate`.
4. Say plainly that `prism.py` / `jev.py` / `distill.py` are measurement scripts,
   not part of the product.


## From the Techfest portal page (rendered tabs: About · Structure · Timeline · Rules · FAQs · Doubts)

Read 2026-12-16 via headless Chromium (the page is a JS app; raw curl only returns the shell).

Additional rules not on the BharatGen page:

- Register online at techfest.org; you receive a **Team ID**.
- **1–2 participants** per entry; a participant may be in **only one entry**.
- **Each entry may submit once**, before 6 pm on 17 December.
- **API access is for registered participants only and must not be shared** — works from 6 pm 16 Dec to 6 pm 17 Dec (event-only key, emailed).
- Organisers may verify participant details; judges' decision is final.
- Techfest is not responsible for late/lost entries; the latest information is on techfest.org.
- **All technical/competition questions must go through the Doubt section of the Techfest portal** — questions sent by e-mail are not answered.
- At the briefing (16 Dec, 4 pm, CC105) the **full scoring** is shared.
- Judging panel: **3 BharatGen judges** — usefulness · serves India · works end to end · quality of results · clarity of explanation.

Timeline (IST): registration closes 16 Dec 5 pm · build 6 pm 16 Dec → 6 pm 17 Dec · submissions close 17 Dec 6 pm · winners 18 Dec 11 am.

Model note from that page: Param 2 Embedding ranks **#1 on MTEB Indic among 234 models** and runs **1.7× faster** than the runner-up.
