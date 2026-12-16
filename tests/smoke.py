"""End-to-end smoke test. No pytest, no network, no API key.

    python3 tests/smoke.py

Part 1  the full pipeline on the mock embedder (data -> distill -> train -> eval -> serve)
Part 2  the HTTP embedder against an in-process OpenAI-compatible stub, which is
        how the real API will be exercised: same code path, same caching, same
        `style=field` / `style=prepend` handling.

The assertions are about *invariants*, not accuracy. Quality numbers from the
mock embedder are meaningless; the point is that every wire is connected.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bank import Bank, read_jsonl  # noqa: E402
from embedder import EmbedderConfig, HttpEmbedder, VectorCache, make_embedder  # noqa: E402
from field import FieldPooler, chunk_text  # noqa: E402
from head import Model  # noqa: E402
from predict import predict_all  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------------------
# part 1: pipeline
# ---------------------------------------------------------------------------


def part1(tmp: Path) -> None:
    print("\nPART 1  pipeline on mock embedder")
    import data as data_mod
    from calibrate import Conformal
    from head import TrainCfg, train

    bank = data_mod.make_bank()
    states = data_mod.make_states(160)
    gold = data_mod.make_gold(states, bank)
    (tmp / "alias.json").write_text(json.dumps(data_mod.ALIAS, ensure_ascii=False), encoding="utf-8")

    from bank import write_jsonl

    write_jsonl(tmp / "states.jsonl", states)
    write_jsonl(tmp / "gold.jsonl", gold)
    bank.save(tmp / "bank.json")

    # chunking invariants
    long_text = "\n".join(["The agreement shall remain in force until terminated."] * 200)
    chunks = chunk_text(long_text, max_tokens=300, overlap=0.15)
    check("chunker splits a long state", len(chunks) > 3, f"{len(chunks)} chunks")
    check("chunks respect the token budget", all(len(c) < 4000 for c in chunks))

    alias = json.loads((tmp / "alias.json").read_text(encoding="utf-8"))
    emb = make_embedder("mock", dim=128, alias_map=alias)
    q = emb.encode_query(["a question"], "an instruction")
    d = emb.encode_doc(["a passage", "another passage"])
    check("vectors are unit norm", bool(np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5)))
    check("query shape matches dim", q.shape == (1, 128), str(q.shape))

    pooler = FieldPooler(emb, max_tokens=300, max_chunks=8)
    fs = pooler.build(long_text)
    check("resident field is bounded", len(fs.vecs) <= 8, f"{len(fs.vecs)} resident, {fs.n_chunks} orbital")
    check("orbital store keeps every chunk", len(fs.orbital_vecs) == fs.n_chunks)
    recalled = fs.recall(q[0], k=3)
    check("orbital recall returns exact spans", len(recalled) == 3 and all(isinstance(r[1], str) for r in recalled))

    from bank import Target

    rows = [t.to_json() for t in (Target.from_json(x) for x in gold)]
    write_jsonl(tmp / "targets.jsonl", rows)

    model = train(tmp / "targets.jsonl", bank, emb, pooler, TrainCfg(epochs=2, verbose=False), states_path=tmp / "states.jsonl")
    check("model trains", model.scorer.W.shape[0] == model.fdim, f"fdim={model.fdim}")
    model.save(tmp / "model")
    check("model round-trips", Model.load(tmp / "model").dim == model.dim)

    preds = predict_all(model, states[:40], bank, emb, pooler)
    check("predictions are distributions", all(abs(sum(p["probs"]) - 1.0) < 1e-6 for p in preds), f"{len(preds)} rows")
    by_type = {q.type for q in bank}
    check("all three primitives answered", {p["type"] for p in preds} == by_type, str(by_type))

    score_rows = [p for p in preds if p["type"] == "score"]
    in_range = all(0.0 <= r["answer"]["score"] <= 3.0 for r in score_rows)
    check("score is an expected level inside the rubric", in_range)

    # order invariance: permute options, rescore, distributions must agree
    q_choice = next(q for q in bank if q.type == "choice")
    st = states[0]
    fs0 = pooler.build(st["text"], lang=st["lang"])
    qv = emb.encode_query([q_choice.instructions])[0]
    s_vec, stats = pooler.represent(fs0, qv)
    base = model.scores(s_vec, stats, qv, q_choice)
    perm = np.random.default_rng(0).permutation(len(base))
    PHI = np.stack([__import__("head").build_features(s_vec, stats, qv, model._opt_cache[(q_choice.id, q_choice.options()[i])], model.dim) for i in perm])
    got = model.scorer.forward(PHI)
    check("option order does not change scores", np.allclose(got, base[perm], atol=1e-5), f"max diff {np.abs(got - base[perm]).max():.2e}")

    conf = Conformal(alpha=0.2).fit(
        ["a"] * 40, np.linspace(0.5, 1.0, 40), (np.linspace(0.5, 1.0, 40) > 0.7).astype(float)
    )
    check("conformal produces a threshold", "a" in conf.tau, f"tau={conf.tau.get('a')}")


# ---------------------------------------------------------------------------
# part 2: HTTP embedder against a stub
# ---------------------------------------------------------------------------


class Stub(BaseHTTPRequestHandler):
    calls = 0
    seen_instruction: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        Stub.calls += 1
        Stub.seen_instruction.append(body.get("instruction"))
        dim = body.get("dimensions") or 32
        out = []
        for i, text in enumerate(body.get("input", [])):
            seed = abs(hash(text)) % (2**31)
            v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
            v /= np.linalg.norm(v)
            out.append({"index": i, "embedding": v.tolist()})
        payload = json.dumps({"data": out}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def part2(tmp: Path) -> None:
    print("\nPART 2  HTTP embedder against an OpenAI-compatible stub")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    cfg = EmbedderConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        model="stub/embed",
        api_key_env="NOPE",
        api_key="test",
        style="field",
        dimensions=64,
        dim=32,
    )
    cache = VectorCache(tmp / "vec.sqlite")
    emb = HttpEmbedder(cfg, cache=cache)

    q = emb.encode_query(["who handles refunds"], "Classify the topic of the message:")
    d = emb.encode_doc(["I want my money back", "the app crashes"])
    check("http shape honours dim (MRL truncation)", q.shape == (1, 32) and d.shape == (2, 32), f"{q.shape} {d.shape}")
    check("http vectors are unit norm", bool(np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5)))
    check(
        "style=field sends instruction as a field",
        "Classify the topic of the message:" in Stub.seen_instruction,
        f"seen={Stub.seen_instruction}",
    )

    before = Stub.calls
    emb.encode_doc(["I want my money back", "the app crashes"])
    check("cache prevents a second request", Stub.calls == before, f"{Stub.calls} calls")

    cfg2 = EmbedderConfig(base_url=f"http://127.0.0.1:{port}/v1", style="prepend", api_key="t", dimensions=16, dim=16)
    emb2 = HttpEmbedder(cfg2)
    Stub.seen_instruction.clear()
    emb2.encode_query(["state text"], "Is this a refund?")
    check("style=prepend keeps instruction out of the field", Stub.seen_instruction[-1] is None)

    srv.shutdown()


# part 3: geometry engine + verifier (no network)
def part3(tmp: Path) -> None:
    import numpy as np

    from bank import Bank, Question
    from embedder import MockEmbedder
    from engine import GeometryDecider, units
    from geometry import Centerer, knn_logits, level_distribution
    from verify import numbers, verify

    rng = np.random.default_rng(0)
    # anisotropy: add a common direction, centering must remove it
    V = rng.normal(size=(60, 32)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V = V + 2.5 * np.array([1.0] + [0.0] * 31, dtype=np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    raw = (V @ V.T)[np.triu_indices(60, 1)].mean()
    Z = Centerer().fit(V).transform(V)
    cen = (Z @ Z.T)[np.triu_indices(60, 1)].mean()
    check("centering removes the cone", raw > 0.5 and abs(cen) < 0.1, f"raw={raw:.3f} cen={cen:.3f}")

    z = knn_logits(V[0], V, np.arange(60) % 5, 5, k=8, tau=0.05)
    check("knn logits stay finite", np.all(np.isfinite(z)), f"min={z.min():.2f}")

    lv = rng.normal(size=(4, 32)).astype(np.float32)
    lv /= np.linalg.norm(lv, axis=1, keepdims=True)
    p = level_distribution(lv[2], lv, sigma=0.35)
    check("level distribution sums to 1", abs(p.sum() - 1) < 1e-6, f"{p.sum():.6f}")
    check("level distribution unimodal", np.all(np.diff(np.sign(np.diff(p))) <= 0), f"{np.round(p,3)}")

    from embedder import SemanticCache
    sc = SemanticCache()
    v = np.ones(8, dtype=np.float32)
    sc.put("I was charged twice!", v)
    check("semantic cache normalises", sc.get("  i was CHARGED twice  ") is not None)
    check("semantic cache near-dup via jaccard", sc.get("I was charged twice") is not None)
    check("semantic cache rejects unrelated", sc.get("where is my parcel") is None)

    from bank import Bank as _B, Question as _Q
    b2 = _B(questions={"t": _Q(id="t", type="choice", instructions="?",
                               criteria={"a": ["x1", "x2", "x3", "x4"], "b": ["y1", "y2", "y3", "y4"]})})
    d2 = GeometryDecider(b2, MockEmbedder(dim=64))
    check("binary question gets a calibrated bias", "t" in d2._bias)

    from engine import coerce_choice
    cc = coerce_choice({"billing": ["charged twice", "wrong invoice"], "refund": "money back"})
    check("coerce_choice keeps exemplar lists", isinstance(cc["billing"], list) and cc["refund"] == "money back")

    check("verify folds Indic digits", verify("सहायता ४७,५०० रुपये है।", "47500").status == "confirmed")
    check("verify rejects a wrong number", verify("The amount is ₹47,500.", "₹12,300").status == "absent")
    check("numbers() strips separators", "47500" in numbers("Rs. 47,500"))

    long_text = "\n".join(f"Sentence {i} about irrigation." for i in range(80))
    check("units splits long text", len(units(long_text)) > 20, f"{len(units(long_text))} units")

    bank = Bank(questions={
        "intent": Question(id="intent", type="choice", instructions="Which team?",
                           criteria={"billing": "payments and invoices", "refund": "money back",
                                     "shipping": "deliveries", "technical": "app bugs"}),
        "anger": Question(id="anger", type="noul", instructions="Is the customer angry?"),
    })
    dec = GeometryDecider(bank, MockEmbedder(dim=64))
    text = "I was charged twice and I want my money back."
    qs = dec._questions({"intent": {"type": "choice",
                                    "criteria": {"billing": "payments", "refund": "money back",
                                                 "shipping": "deliveries", "technical": "bugs"}}})
    a1 = dec.decide(text, qs)["answers"]["intent"]
    order = ["technical", "refund", "shipping", "billing"]
    qs2 = dec._questions({"intent": {"type": "choice",
                                     "criteria": {o: {"technical": "bugs", "refund": "money back",
                                                      "shipping": "deliveries", "billing": "payments"}[o]
                                                  for o in order}}})
    a2 = dec.decide(text, qs2)["answers"]["intent"]
    check("geometry is option-order invariant", a1["choice"] == a2["choice"],
          f"{a1['choice']} vs {a2['choice']}")
    check("geometry answer carries evidence", "evidence" in a1, str(a1.get("evidence", {}))[:80])


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        part1(tmp)
        part2(tmp)
        part3(tmp)
    print(f"\n{'FAILED: ' + ', '.join(FAILS) if FAILS else 'all checks passed'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
