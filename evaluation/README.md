# Evaluation

- `test_queries.jsonl` — 6 routing queries in 4 languages with the live Worker's answers and a keyword baseline.
- `summary.json` — accuracy: ours 6/6, keyword baseline 3/6 (machine-readable).
- `results.md` — the full held-out evaluation (BANKING77 93.3, CLINC150 94.6, 11 Indian languages, limits).

Reproduce the query set: POST each `state` + the `team` choice question from EVALUATION to
`https://param2-decide.mdproject.workers.dev/api/decide`.
