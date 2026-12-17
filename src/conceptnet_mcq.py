"""ConceptNet as a knowledge graph for MCQ: is the right option connected to the question?"""
from __future__ import annotations
import re
from collections import defaultdict
import numpy as np
import pandas as pd
import di_all

STOP = set("""a an the of to in on at for with by from as is are was were be been being that this these those
it its which what who whom whose when where why how do does did done can could would should will shall may
might must not no nor and or but if then than so such very more most other some any each every all both
one two three first second following below above between among during after before under over out up down
you your yours we our ours they them their he she his her him i me my mine about into through during""".split())

def norm_concept(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9_ ]", " ", s)
    return "_".join(s.split())

def build_graph():
    df = pd.read_parquet("data/conceptnet/en_simple.parquet")
    adj = defaultdict(set)
    for a, b in zip(df["arg1"].values, df["arg2"].values):
        # "/c/en/light/n" -> "light"
        pa = a.split("/"); pb = b.split("/")
        if len(pa) < 4 or len(pb) < 4 or pa[2] != "en" or pb[2] != "en":
            continue
        ca, cb = norm_concept(pa[3]), norm_concept(pb[3])
        if ca and cb:
            adj[ca].add(cb); adj[cb].add(ca)
    return adj

def toks(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2]

def main():
    adj = build_graph()
    print("graph concepts:", len(adj))
    items = di_all.load_task("arc_easy", 100)
    ok = ok2 = 0
    for it in items:
        qs = toks(it["state"])
        qset = set(qs)
        # expand question concepts one hop
        qexp = set(qset)
        for w in list(qset)[:12]:
            qexp |= set(list(adj.get(w, ()))[:40])
        scores = {}
        for k, otext in it["opts"].items():
            ot = toks(otext)
            if not ot: scores[k] = 0.0; continue
            direct = sum(1 for w in ot if w in qexp)
            hop = sum(1 for w in ot if any(x in qset for x in adj.get(w, ())))
            scores[k] = direct + hop
        pred = max(scores, key=scores.get)
        ok += int(pred == it["gold"])
        if all(v == 0 for v in scores.values()): pred2 = list(it["opts"])[0]
        else: pred2 = pred
        ok2 += int(pred2 == it["gold"])
    ch = 0.25
    print(f"conceptnet graph skill: acc {ok/len(items):.3f} skill {(ok/len(items)-ch)/(1-ch)*100:.1f}")

if __name__ == "__main__":
    main()
