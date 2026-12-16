"""Reconstruct Decision Index tasks from their public HF datasets and score them.

Zero-shot (templates for short label options, raw option text for answer-like
options), chance-corrected skill = (acc - chance)/(1 - chance).

    python3 di_all.py --task mmlu --n 100
    python3 di_all.py --task all --n 100
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

OUT = Path("runs/diall"); OUT.mkdir(parents=True, exist_ok=True)
TEMPLATES = ["{d}", "the answer is {d}", "this question is about {d}", "the correct option is {d}"]

def is_label(d: str) -> bool:
    return len(d.split()) <= 3 and len(d) <= 40 and not any(c.isdigit() for c in d)

def load_task(task: str, n: int):
    from datasets import load_dataset
    items = []
    if task == "mmlu":
        ds = load_dataset("cais/mmlu", "all", split="test")
        idx = np.random.default_rng(0).permutation(len(ds))[:n]
        for i in idx:
            r = ds[int(i)]
            items.append({"state": r["question"],
                          "opts": {c: t for c, t in zip("ABCD", r["choices"])},
                          "gold": "ABCD"[int(r["answer"])]})
    elif task in ("arc_easy", "arc_challenge"):
        cfg = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        ds = load_dataset("allenai/ai2_arc", cfg, split="test")
        idx = np.random.default_rng(0).permutation(len(ds))[:n]
        for i in idx:
            r = ds[int(i)]
            items.append({"state": r["question"],
                          "opts": dict(zip(r["choices"]["label"], r["choices"]["text"])),
                          "gold": r["answerKey"]})
    elif task == "winogrande":
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        idx = np.random.default_rng(0).permutation(len(ds))[:n]
        for i in idx:
            r = ds[int(i)]
            items.append({"state": r["sentence"],
                          "opts": {"1": r["option1"], "2": r["option2"]},
                          "gold": str(r["answer"])})
    elif task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        idx = np.random.default_rng(0).permutation(len(ds))[:n]
        for i in idx:
            r = ds[int(i)]
            items.append({"state": r["ctx"], "opts": {str(k): e for k, e in enumerate(r["endings"])},
                          "gold": str(r["label"])})
    elif task == "anli":
        ds = load_dataset("facebook/anli", split="test_r1")
        idx = np.random.default_rng(0).permutation(len(ds))[:n]
        names = {0: "entailment", 1: "neutral", 2: "contradiction"}
        for i in idx:
            r = ds[int(i)]
            items.append({"state": r["premise"] + " " + r["hypothesis"],
                          "opts": {"entailment": "entailment", "neutral": "neutral", "contradiction": "contradiction"},
                          "gold": names[int(r["label"])]})
    else:
        raise SystemExit(f"unknown task {task}")
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mmlu")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    from embedder import EmbedderConfig, HttpEmbedder, VectorCache
    emb = HttpEmbedder(EmbedderConfig.from_toml("configs/bharatgen.toml"), VectorCache("cache/vectors.sqlite"))
    cent = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

    tasks = ["mmlu", "arc_easy", "arc_challenge", "winogrande", "hellaswag", "anli"] if args.task == "all" else [args.task]
    for task in tasks:
        f = OUT / f"{task}_{args.n}.json"
        if f.exists():
            r = json.loads(f.read_text()); print(f"{task:14s} (cached) n={r['n']} acc={r['acc']:.3f} skill={r['skill']:.1f}"); continue
        items = load_task(task, args.n)
        states = [it["state"] for it in items]
        opt_texts = [t for it in items for t in it["opts"].values()]
        S = cent(emb.encode_doc(states))
        # template branch only when options are a small shared label vocabulary
        # (ANLI: entailment/neutral/contradiction); per-item names like
        # Winogrande's "Sarah"/"Maria" must be scored per question
        lab_like = all(is_label(t) for t in opt_texts) and len(set(opt_texts)) <= 20
        if lab_like:
            labels = list(dict.fromkeys(opt_texts))
            T = emb.encode_query([t.format(d=l) for t in TEMPLATES for l in labels])
            T = cent(T.reshape(len(TEMPLATES), len(labels), -1).mean(0))
            sims = S @ T.T
            preds = [labels[i] for i in sims.argmax(1)]
        else:
            O = cent(emb.encode_doc(opt_texts))
            k = 0; preds = []
            for it in items:
                m = len(it["opts"])
                sim = S[len(preds)] @ O[k:k+m].T
                preds.append(list(it["opts"])[int(sim.argmax())]); k += m
        ok = [p == it["gold"] for p, it in zip(preds, items)]
        chance = float(np.mean([1 / len(it["opts"]) for it in items]))
        acc = float(np.mean(ok)); skill = (acc - chance) / max(1 - chance, 1e-9) * 100
        r = {"n": len(items), "acc": acc, "chance": chance, "skill": skill}
        f.write_text(json.dumps(r))
        print(f"{task:14s} n={r['n']} acc={acc:.3f} chance={chance:.3f} skill={skill:.1f}", flush=True)

if __name__ == "__main__":
    main()
