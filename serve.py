"""HTTP server speaking Decoice 1.0.0's wire format.

The point is substitutability: a caller that already talks to
``POST https://api.decoice.com/v1/decisions`` should be able to point at
``POST http://localhost:8017/v1/decisions`` and keep working, and vice versa.
So the request and response shapes are Decoice's, not ours.

Routing (2307.02764, 1901.09192)
--------------------------------
Every answer carries a ``confidence`` and the model carries a per-(question,
language) conformal threshold ``tau``. Below tau, if a teacher is configured, the
decision is escalated and both answers come back with ``route`` set. Max-softmax
is only a safe deferral signal *after* calibration - which is why tau is fitted,
never hard-coded.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from bank import Bank, Question
from embedder import EmbedderConfig, est_tokens, make_embedder


class Decider:
    def __init__(self, model_dir: str | Path, embedder_kind: str = "mock", config: str | None = None, teacher=None):
        # imported here so the geometry path (the submitted one) never loads the
        # neural head, the field pooler, or the learned-scorer modules at all
        from field import FieldPooler
        from head import Model
        from predict import FieldCache

        self.dir = Path(model_dir)
        self.model = Model.load(self.dir)
        self.bank = self.model.bank
        states_hint = Path(config).parent / "alias.json" if config else self.dir.parent / "alias.json"
        if embedder_kind == "mock":
            alias = json.loads(states_hint.read_text(encoding="utf-8")) if states_hint.exists() else {}
            self.embedder = make_embedder("mock", dim=self.model.dim, alias_map=alias)
        else:
            cfg = EmbedderConfig.from_toml(config) if config else EmbedderConfig()
            cfg.dim = self.model.dim
            self.embedder = make_embedder("http", cfg=cfg, cache_dir="cache")
        self.model.attach_options(self.embedder, self.bank)
        self.pooler = FieldPooler(self.embedder)
        self.cache = FieldCache(self.pooler, self.embedder, self.bank)
        self.teacher = teacher
        self.requests = 0
        self.tokens = 0

    def _questions(self, raw: dict[str, Any]) -> dict[str, Question]:
        out = {}
        for qid, spec in raw.items():
            # The request wins when it brings criteria: options are meant to be
            # swappable at inference (2404.12365), so the bank is a default, not
            # a constraint.
            if "criteria" not in spec and qid in self.bank.questions:
                out[qid] = self.bank[qid]
                continue
            base = self.bank.questions.get(qid)
            out[qid] = Question(
                id=qid,
                type=spec.get("type", base.type if base else "choice"),
                instructions=spec.get("instructions") or (base.instructions if base else ""),
                criteria=spec.get("criteria", base.criteria if base else None),
                family=base.family if base else "default",
                langs=base.langs if base else ["en"],
            )
        return out

    def decide(self, state: Any, questions: dict[str, Question], lang: str = "en") -> dict:
        text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        # A'-lite: the state is encoded once per request, not once per question.
        fs = self.pooler.build(text, lang=lang, instruction=None)
        answers: dict[str, dict] = {}
        for qid, q in questions.items():
            qv = self.cache.qvec(q)
            s_vec, stats = self.pooler.represent(fs, qv)
            ans = self.model.predict(s_vec, stats, qv, q, lang=lang)
            tau = self.model.tau.get(f"{qid}|{lang}", self.model.tau.get("global", 0.0))
            escalated = False
            if self.teacher is not None and ans["confidence"] < tau:
                try:
                    teacher_ans = self.teacher.decide(text, {qid: q})
                    if qid in teacher_ans:
                        ans = {
                            **ans,
                            "escalated": True,
                            "teacher": teacher_ans[qid],
                            "route": "teacher",
                        }
                        escalated = True
                except Exception as e:  # noqa: BLE001 - never fail a decision on the teacher
                    ans = {**ans, "escalation_error": str(e)[:200]}
            if not escalated:
                ans["route"] = "model"
            ans["tau"] = tau
            # tau == 0.0 means conformal could not reject anything at this alpha:
            # the model is not yet good enough to route on confidence. Report it
            # rather than pretending a threshold exists.
            ans["routing_enabled"] = tau > 0.0
            ans["reason_codes"] = _reasons(ans, tau)
            answers[qid] = ans
        self.requests += 1
        self.tokens += est_tokens(text) + sum(est_tokens(q.instructions) for q in questions.values())
        return {
            "model": self.dir.name,
            "answers": answers,
            "usage": {"input_tokens": self.tokens, "output_tokens": 0},
        }


def _reasons(ans: dict, tau: float) -> list[str]:
    out = []
    if ans.get("escalated"):
        out.append("escalated_low_confidence")
    if ans.get("confidence", 1.0) < tau:
        out.append("below_conformal_tau")
    if ans.get("type") == "score":
        probs = list(ans.get("probabilities", {}).values())
        if probs and max(probs) < 0.4:
            out.append("diffuse_rubric")
    return out


def build_app(decider):
    app = FastAPI(title="param2-decide", version="0.1.0")

    @app.get("/")
    def home():
        from fastapi.responses import HTMLResponse

        return HTMLResponse("""<!doctype html><meta charset=utf-8>
<title>param2-decide</title>
<style>body{font:15px system-ui;max-width:720px;margin:2rem auto;padding:0 1rem}
textarea,input{width:100%;padding:.5rem;font:inherit}pre{background:#f4f4f4;padding:1rem;overflow:auto}
.b{background:#0a7;color:#fff;border:0;padding:.6rem 1rem;border-radius:6px;cursor:pointer}</style>
<h2>Ask a typed decision question</h2>
<p>State: the text to decide about. Options: which option fits best (comma separated).</p>
<textarea id=s rows=4 placeholder="I was charged twice and want my money back"></textarea>
<input id=o value="billing=payments, refund=money back, shipping=deliveries">
<p><button class=b onclick=go()>Decide</button></p><pre id=r></pre>
<script>
async function go(){
  const crit={}; document.getElementById('o').value.split(',').forEach(p=>{const [k,v]=p.split('=').map(x=>x.trim()); if(k) crit[k]=v||k;});
  const t0=performance.now();
  const res=await fetch('/v1/decisions',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({state:document.getElementById('s').value,questions:{intent:{type:'choice',instructions:'Which option fits best?',criteria:crit}}})});
  const j=await res.json(); const a=j.answers&&j.answers.intent;
  document.getElementById('r').textContent = a ? (a.choice+'  ('+Math.round(a.confidence*100)+'%)\n'+JSON.stringify(a.probabilities,null,2)+'\n'+(performance.now()-t0).toFixed(0)+' ms') : JSON.stringify(j,null,2);
}
</script>""")

    @app.get("/health/live")
    def live():
        return {"ok": True}

    @app.get("/health/ready")
    def ready():
        return {"ok": True, "model": getattr(decider, "name", "local"), "questions": len(decider.bank)}

    @app.get("/v1/models")
    def models():
        return {"data": [{"id": getattr(decider, "name", "local"), "object": "model", "owned_by": "local"}]}

    @app.get("/v1/usage")
    def usage():
        return {"used_tokens": decider.tokens, "quota": None, "remaining_tokens": None,
                "requests": decider.requests}

    @app.post("/v1/feedback")
    async def feedback_endpoint(request: Request):
        """Record a human correction; refit calibration when enough accumulate."""
        import feedback as fb

        body = await request.json()
        qid, state = body.get("qid"), body.get("state")
        correct = body.get("correct")
        if not (qid and correct and isinstance(state, (str, dict, list))):
            return JSONResponse({"error": "need qid, state, correct"}, status_code=422)
        lang = body.get("lang", "en")
        try:
            qs = decider._questions(body.get("question") or {})
            if qid not in qs:
                qs = decider._questions({qid: {"type": "choice", "criteria": decider.bank[qid].criteria}})
            ans = decider.decide(state, qs, lang=lang)["answers"][qid]
            fb.record(qid, lang, json.dumps(state, ensure_ascii=False) if not isinstance(state, str) else state,
                      str(correct), ans.get("confidence"), ans.get("choice") or str(ans.get("noul")))
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": str(e)[:200]}, status_code=400)
        n = len(fb.read_log())
        tau = {}
        if n >= 20:
            tau = fb.refit()
        return {"ok": True, "logged": n, "tau": tau}

    @app.post("/v1/adapt")
    async def adapt(request: Request):
        """Transductive: refine option vectors on a batch of unlabelled states."""
        body = await request.json()
        states = body.get("states")
        if not isinstance(states, list) or not states:
            return JSONResponse({"error": "states: non-empty list required"}, status_code=422)
        if not hasattr(decider, "adapt"):
            return JSONResponse({"error": "adapt is only available in geometry mode"}, status_code=400)
        decider.adapt([str(x) for x in states])
        return {"ok": True, "states": len(states),
                "methods": getattr(decider, "_method", {})}

    @app.post("/v1/decisions")
    async def decisions(request: Request):
        body = await request.json()
        state = body.get("state")
        if state is None:
            return JSONResponse({"error": "missing state"}, status_code=422)
        qs = body.get("questions")
        if not isinstance(qs, dict) or not qs:
            return JSONResponse({"error": "missing questions"}, status_code=422)
        lang = body.get("lang") or request.headers.get("x-language", "en")
        try:
            questions = decider._questions(qs)
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": str(e)}, status_code=422)
        t0 = time.time()
        out = decider.decide(state, questions, lang=lang)
        out["latency_ms"] = round((time.time() - t0) * 1000, 2)
        return out

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["geometry", "learned"], default="geometry",
                    help="geometry: zero-training engine (rule-safe). learned: the neural head.")
    ap.add_argument("--model", default="runs/mock/model")
    ap.add_argument("--embedder", choices=["mock", "http"], default="mock")
    ap.add_argument("--config", default=None)
    ap.add_argument("--port", type=int, default=8017)
    ap.add_argument("--escalate", action="store_true", help="call the teacher when confidence < tau")
    ap.add_argument("--teacher", choices=["devoice", "jev"], default="jev")
    args = ap.parse_args()

    teacher = None
    if args.escalate:
        from distill import DecoiceTeacher, JevTeacher

        teacher = JevTeacher() if args.teacher == "jev" else DecoiceTeacher()

    if args.mode == "geometry":
        from engine import GeometryDecider, load_tau

        bank_path = Path(args.model) / "bank.json"
        if not bank_path.exists():
            bank_path = Path(args.config).parent.parent / "runs/mock/bank.json"
        if args.embedder == "mock":
            alias = bank_path.parent / "alias.json"
            emb = make_embedder("mock", dim=256,
                                alias_map=json.loads(alias.read_text()) if alias.exists() else {})
        else:
            cfg = EmbedderConfig.from_toml(args.config) if args.config else EmbedderConfig()
            emb = make_embedder("http", cfg=cfg, cache_dir="cache")
        score_map = None
        smp = Path("runs/score_map.json")
        if smp.exists():
            score_map = json.loads(smp.read_text(encoding="utf-8"))
        dec = GeometryDecider(bank_path, emb, tau=load_tau(bank_path.parent / "tau.json"),
                              score_map=score_map)
    else:
        dec = Decider(args.model, args.embedder, args.config, teacher=teacher)
    app = build_app(dec)
    import uvicorn

    print(f"serving {args.mode} on :{args.port}  questions={len(dec.bank)}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
