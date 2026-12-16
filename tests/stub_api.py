"""A fake multilingual encoder behind a real HTTP API.

Exists so the *whole pipeline* - not just the embedder - can be exercised over
the network before a key arrives. It speaks the same two dialects the real
providers do:

    {"input": [...], "dimensions": N}                          (OpenAI-compatible)
    {"input": [...], "dimensions": N, "instruction": "..."}     (Param2 vLLM)
    input strings already containing "Instruct: ..\\nQuery: .."   (Qwen3 style)

Semantics are bag-of-tokens with the synthetic glossary, so quality is
meaningless. What it *does* prove: batching, the vector cache, MRL truncation,
both instruction styles, and that every downstream module is dimension-agnostic.

    python3 tests/stub_api.py --port 8071 --dimensions 64 --alias runs/mock/alias.json
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from embedder import MockEmbedder  # noqa: E402

STATE = {"dimensions": 64, "alias": {}, "calls": 0, "instructions": []}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.endswith("/v1/models"):
            self._send({"data": [{"id": "stub/param2-embed", "object": "model"}]})
        else:
            self._send({"calls": STATE["calls"], "dimensions": STATE["dimensions"]})

    def do_POST(self):
        if not self.path.endswith("/embeddings"):
            self._send({"error": "not found"}, 404)
            return
        n = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        STATE["calls"] += 1
        STATE["instructions"].append(body.get("instruction"))

        dims = int(body.get("dimensions") or STATE["dimensions"])
        emb = MockEmbedder(dim=dims, alias_map=STATE["alias"])
        inputs = body.get("input") or []
        if isinstance(inputs, str):
            inputs = [inputs]
        data = []
        for i, text in enumerate(inputs):
            v = emb._vec(text, None)  # instruction already folded in for style=prepend
            data.append({"index": i, "embedding": v.tolist(), "object": "embedding"})
        self._send({"data": data, "model": body.get("model", "stub"), "usage": {"total_tokens": len(inputs)}})

    def _send(self, payload, code=200):
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8071)
    ap.add_argument("--dimensions", type=int, default=64)
    ap.add_argument("--alias", default=None)
    args = ap.parse_args()
    STATE["dimensions"] = args.dimensions
    if args.alias and Path(args.alias).exists():
        STATE["alias"] = json.loads(Path(args.alias).read_text(encoding="utf-8"))
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"stub embedding API on http://127.0.0.1:{args.port}/v1  dims={args.dimensions}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
