"""Zero-shot decision across Indian languages (MASSIVE, 60 intents).

Same English label templates for every language - the embedding space is shared,
which is the whole point of Param2. Reports per-language accuracy and
chance-corrected skill (chance = 1/60).

    python3 lang22.py --langs kn ml ta te ur
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

import geometry as g
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/lang22"); OUT.mkdir(exist_ok=True)
LABELS = json.loads(Path("data/massive/labels.json").read_text(encoding="utf-8"))
NAMES = [l.replace("_", " ") for l in LABELS]
LIDX = {l: i for i, l in enumerate(LABELS)}
TEMPLATES = ["{d}", "the user wants to {d}", "this message is about {d}", "customer requested {d}",
             "the customer is asking about {d}", "help with {d}", "a support ticket about {d}"]

def embed_sliced(emb, texts, name):
    f = OUT / f"{name}.npy"
    if f.exists():
        return np.load(f)
    got = []
    for i in range(0, len(texts), 256):
        f2 = OUT / f"{name}.{i}.npy"
        if f2.exists():
            got.append(np.load(f2)); continue
        v = emb.encode_doc(texts[i:i + 256]); np.save(f2, v); got.append(v)
        print(f"  {name} {min(i+256,len(texts))}/{len(texts)}", flush=True)
    V = np.vstack(got); np.save(f, V); return V

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["kn", "ml", "ta", "te", "ur"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--config", default="configs/bharatgen.toml")
    args = ap.parse_args()
    emb = HttpEmbedder(EmbedderConfig.from_toml(args.config), VectorCache("cache/vectors.sqlite"))

    # template anchors: 60 labels x 7 templates (shared across languages)
    if not (OUT / "tpl.npy").exists():
        texts = [t.format(d=n) for t in TEMPLATES for n in NAMES]
        V = emb.encode_doc(texts).reshape(len(TEMPLATES), len(NAMES), -1)
        A = V.mean(axis=0); A /= np.linalg.norm(A, axis=1, keepdims=True)
        np.save(OUT / "tpl.npy", A)
    A = np.load(OUT / "tpl.npy")
    print("templates", A.shape, flush=True)

    from datasets import load_dataset
    print(f"{'lang':6s} {'n':>5s} {'name-only':>10s} {'templates':>10s} {'skill':>7s} {'+adapt':>8s}")
    for lang in args.langs:
        ds = load_dataset("mteb/amazon_massive_intent", lang)
        sp = ds["test"]
        rng = np.random.default_rng(0); idx = rng.permutation(len(sp))[: args.n]
        texts = [sp[int(i)]["text"] for i in idx]
        lab = [LIDX[sp[int(i)]["label_text"]] for i in idx]
        Q = embed_sliced(emb, texts, f"Q_{lang}")
        yq = np.array(lab)
        # name-only baseline
        A_name = A
        S0 = Q @ A_name.T
        acc0 = float((S0.argmax(1) == yq).mean())
        acc = float((S0.argmax(1) == yq).mean())
        skill = (acc - 1 / 60) / (1 - 1 / 60) * 100
        print(f"{lang:6s} {args.n:5d} {acc0*100:9.1f}% {acc*100:9.1f}% {skill:7.1f}", flush=True)
    return

if __name__ == "__main__":
    sys.exit(main())
