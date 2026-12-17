"""Run the Jev Decision Index tasks against Prism, Clef and this engine.

The Decision Index 0.2.1 catalog (sileod/decision-index-tasksource-jev-nano-v0)
names its tasks and their metrics, and the counts match the public test splits
exactly:

    BANKING77      3080 requests, macro-F1
    CLINC150+OOS   5500 requests, macro-F1
    MMLU          14042 requests, accuracy

So these are reproducible with public data. Every item is a `choice` question:
the option set is the label set, whose descriptions are the label names - the
same information a hosted decision model is given.

    python3 di_eval.py --task banking77 --model prism --n 500
    python3 di_eval.py --task banking77 --model ours

Predictions are appended per item, so a run can be stopped and resumed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TASKS = {
    "banking77": dict(hf="PolyAI/banking77", split="test", n=3080, metric="macro_f1",
                      q="Which intent best describes the user's request?"),
    # FastFit mirror carries intent *names*; DeepPavlov only has numeric ids.
    # 150 in-scope intents, 4500 test rows (the DI variant adds OOS / 5500).
    "clinc150": dict(hf="FastFit/clinc_150", split="test", n=4500, metric="macro_f1",
                     q="Which intent best describes the user's request?"),
    "mmlu": dict(hf="cais/mmlu", cfg="all", split="test", n=14042, metric="accuracy",
                 q="Which option answers the question?"),
}


def humanise(x: str) -> str:
    return x.replace("_", " ").replace("-", " ")


def load(task: str, limit: int, offset: int) -> tuple[list[dict], list[str], str]:
    t = TASKS[task]
    from datasets import load_dataset

    ds = load_dataset(t["hf"], t["cfg"]) if t.get("cfg") else load_dataset(t["hf"])
    sp = ds[t["split"]]
    items, labels = [], []
    if task == "mmlu":
        letters = ["A", "B", "C", "D"]
        for i in range(offset, min(offset + limit, len(sp))):
            r = sp[i]
            items.append({"state": r["question"],
                          "criteria": {letters[k]: str(c) for k, c in enumerate(r["choices"])},
                          "gold": letters[int(r["answer"])]})
        labels = letters
    else:
        feat = ds["train"].features["label"]
        if hasattr(feat, "names"):
            names = [humanise(x) for x in feat.names]
        else:  # string labels: collect the vocabulary from train
            names = sorted({humanise(str(x)) for x in ds["train"]["label"]})
        labels = names
        # CLINC150's test rows are grouped by intent; an unshuffled slice makes
        # graph methods look better than they are (neighbours share a label).
        rng = np.random.default_rng(0)
        order = rng.permutation(len(sp))
        rows_idx = order[offset:min(offset + limit, len(sp))]
        for i in rows_idx:
            r = sp[int(i)]
            items.append({"state": r["text"] if "text" in r else r["utterance"],
                          "criteria": {n: n for n in names},
                          "gold": (humanise(str(r["label"])) if not str(r["label"]).isdigit()
                                   else names[int(r["label"])])})
    return items, labels, t["q"]


def pred_path(task: str, model: str) -> Path:
    d = Path("runs/di"); d.mkdir(parents=True, exist_ok=True)
    return d / f"{task}.{model}.jsonl"


def read_preds(p: Path) -> dict[int, str]:
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
            out[int(r["i"])] = r["pred"]
        except Exception:  # noqa: BLE001
            continue
    return out


def run_ours(items: list[dict], labels: list[str], q: str, task: str,
             cond: bool = False, bank_n: int = 0) -> list[str | None]:
    import geometry as g
    from embedder import EmbedderConfig, HttpEmbedder, VectorCache

    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"),
                       VectorCache("cache/vectors.sqlite"))
    # `cond` conditions each option on the question: the DI supplies an
    # instruction per benchmark, and ignoring it throws away the only
    # question-specific signal a zero-shot engine gets.
    A = emb.encode_query([f"{q} {humanise(x)}" if cond else humanise(x) for x in labels])
    S = emb.encode_doc([it["state"] for it in items])
    if bank_n:
        # reference bank from the task's own train split (rules: a lookup table
        # of labelled vectors with k-NN, no fitted model)
        import numpy as np
        from datasets import load_dataset

        t = TASKS[task]
        ds = load_dataset(t["hf"], t["cfg"]) if t.get("cfg") else load_dataset(t["hf"])
        tr = ds["train"]
        by: dict[str, list[int]] = {}
        for i, lab in enumerate(tr["label"]):
            key = humanise(str(lab)) if not str(lab).isdigit() else labels[int(lab)]
            by.setdefault(key, []).append(i)
        rng = np.random.default_rng(0)
        picked = []
        for k, idx in by.items():
            perm = rng.permutation(len(idx))
            picked += [idx[j] for j in perm[:bank_n]]
        B = emb.encode_doc([tr["text"][i] if "text" in tr.column_names else tr["utterance"][i]
                            for i in picked])
        yb = np.array([labels.index((humanise(str(tr["label"][i])) if not str(tr["label"][i]).isdigit()
                                     else labels[int(tr["label"][i])])) for i in picked])
        cents = np.stack([g.centroid(B[yb == c]) if (yb == c).any() else A[c]
                          for c in range(len(labels))])
        logits = S @ np.vstack([cents, A]).T
        logits = logits[:, : len(labels)]
    else:
        logits = S @ A.T
    mu, sd = logits.mean(1, keepdims=True), logits.std(1, keepdims=True) + 1e-9
    z = (logits - mu) / sd
    T = 1.0
    P = np.stack([g.softmax(r, T) for r in z])
    return [labels[int(i)] for i in P.argmax(1)]


def run_api(items: list[dict], model: str, q: str, workers: int, preds: dict[int, str]) -> int:
    import prism

    todo = [(i, it) for i, it in enumerate(items) if i not in preds]
    if not todo:
        return 0
    payload = [(it["state"], it["criteria"]) for _, it in todo]
    res = prism.batch_choice(payload, q, workers=workers, model=model)
    p = pred_path(TASKS_CURRENT, model)
    with p.open("a", encoding="utf-8") as f:
        for (i, _), r in zip(todo, res):
            pred = None
            if r and "error" not in r:
                pred = r.get("choice")
            f.write(json.dumps({"i": i, "pred": pred}) + "\n")
    return len(todo)


def score(items: list[dict], preds: dict[int, str]) -> dict:
    from sklearn.metrics import f1_score

    idx = sorted(preds)
    gold = [items[i]["gold"] for i in idx]
    pred = [preds[i] or "__none__" for i in idx]
    acc = float(np.mean([g == p for g, p in zip(gold, pred)]))
    try:
        mf1 = float(f1_score(gold, pred, average="macro", zero_division=0))
    except Exception:  # noqa: BLE001
        mf1 = float("nan")
    return {"n": len(idx), "acc": acc, "macro_f1": mf1,
            "errors": sum(1 for p in pred if p == "__none__")}


TASKS_CURRENT = ""


def main() -> None:
    global TASKS_CURRENT
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--model", required=True, choices=["prism", "clef", "ours"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cond-options", action="store_true")
    ap.add_argument("--bank", type=int, default=0, help="reference-bank examples per class")
    args = ap.parse_args()
    TASKS_CURRENT = args.task

    items, labels, q = load(args.task, args.n, args.offset)
    tag = args.model + ("-cond" if args.cond_options else "") + (f"-bank{args.bank}" if args.bank else "")
    p = pred_path(args.task, tag)
    preds = read_preds(p)

    if args.model == "ours":
        got = run_ours(items, labels, q, args.task, cond=args.cond_options, bank_n=args.bank)
        with p.open("a", encoding="utf-8") as f:
            for i, pr in enumerate(got):
                if i not in preds:
                    f.write(json.dumps({"i": i, "pred": pr}) + "\n")
        preds = read_preds(p)
    else:
        done = run_api(items, args.model, q, args.workers, preds)
        print(f"queried {done} items", flush=True)
        preds = read_preds(p)

    s = score(items, preds)
    print(f"{args.task} / {args.model}: n={s['n']} acc={s['acc']:.4f} macro_f1={s['macro_f1']:.4f} "
          f"failed={s['errors']}")
    out = Path("runs/di") / f"{args.task}.{tag}.score.json"
    out.write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
