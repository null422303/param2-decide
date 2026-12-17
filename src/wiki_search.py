"""Give the decision model search: Wikipedia search per question, then score options.

For each question: query the Wikipedia API, fetch the top articles' extracts,
chunk them, embed the chunks, and score each option by support (max cosine).

    python3 wiki_search.py --task arc_easy --n 100
"""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
import numpy as np
import httpx

import di_all
from embedder import EmbedderConfig, HttpEmbedder, VectorCache

OUT = Path("runs/wikisrch"); OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "param2-decide-research/1.0"}

def search_titles(q: str, k: int = 3) -> list[str]:
    try:
        r = httpx.get("https://en.wikipedia.org/w/api.php", headers=UA, timeout=25,
                      params={"action": "query", "list": "search", "srsearch": q[:200],
                              "format": "json", "srlimit": k})
        return [x["title"] for x in r.json()["query"]["search"]]
    except Exception:
        return []

def fetch_extract(title: str) -> str:
    try:
        r = httpx.get("https://en.wikipedia.org/w/api.php", headers=UA, timeout=25,
                      params={"action": "query", "prop": "extracts", "explaintext": "1",
                              "exintro": "1", "format": "json", "titles": title, "redirects": "1"})
        return next(iter(r.json()["query"]["pages"].values())).get("extract", "")
    except Exception:
        return ""

def chunks_of(text: str, max_chars: int = 700) -> list[str]:
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) > 50]
    out, cur = [], ""
    for p in paras:
        if len(cur) + len(p) > max_chars and cur:
            out.append(cur); cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur: out.append(cur)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="arc_easy")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    items = di_all.load_task(args.task, args.n)
    cache = {}
    cf = OUT / f"passages_{args.task}_{args.n}.json"
    if cf.exists():
        cache = json.loads(cf.read_text())
    for i, it in enumerate(items):
        if str(i) in cache:
            continue
        titles = search_titles(it["state"], 3)
        chunks = []
        for t in titles:
            chunks += chunks_of(fetch_extract(t))
        cache[str(i)] = {"titles": titles, "chunks": chunks[:8]}
        if i % 10 == 0:
            print(f"search {i}/{len(items)}", flush=True)
            cf.write_text(json.dumps(cache))
    cf.write_text(json.dumps(cache))
    print("searched", len(cache), "questions; mean chunks",
          np.mean([len(v["chunks"]) for v in cache.values()]))

if __name__ == "__main__":
    main()
