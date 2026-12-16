"""Cache MASSIVE (human-annotated, 60 intents) for en / hi / bn.

MASSIVE is the only public intent benchmark with genuine Indic coverage that is
also small enough to embed affordably: ~3k test utterances per language, 60
classes, spoken virtual-assistant domain.

Source: mteb/amazon_massive_intent (parquet mirror of AmazonScience/massive;
the original repo is script-based and no longer loadable).

    python3 massive.py --langs en hi bn --n-test 600 --out data/massive
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load(lang: str) -> dict[str, list[dict]]:
    from datasets import load_dataset

    ds = load_dataset("mteb/amazon_massive_intent", lang)
    out: dict[str, list[dict]] = {}
    for split in ("train", "validation", "test"):
        if split not in ds:
            continue
        rows = [
            {"text": r["text"], "label": r["label_text"], "lang": lang}
            for r in ds[split]
        ]
        out[split] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en", "hi", "bn"])
    ap.add_argument("--n-test", type=int, default=600)
    ap.add_argument("--n-train", type=int, default=11514)
    ap.add_argument("--out", default="data/massive")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    labels: set[str] = set()
    meta = {}
    for lang in args.langs:
        d = load(lang)
        rng = random.Random(0)
        test = d["test"]
        if args.n_test < len(test):
            test = rng.sample(test, args.n_test)
        train = d["train"][: args.n_train]
        labels |= {r["label"] for r in test} | {r["label"] for r in train}
        (outdir / f"{lang}.test.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in test), encoding="utf-8"
        )
        (outdir / f"{lang}.train.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train), encoding="utf-8"
        )
        meta[lang] = {"train": len(train), "test": len(test)}
        print(f"{lang}: train={len(train)} test={len(test)} labels={len({r['label'] for r in test})}")

    (outdir / "labels.json").write_text(
        json.dumps(sorted(labels), indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (outdir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(labels)} distinct labels -> {outdir}")


if __name__ == "__main__":
    main()
