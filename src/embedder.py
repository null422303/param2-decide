"""Embedders: the only module that knows about an HTTP API.

Papers
------
2205.13147  Matryoshka Representation Learning
    Truncating a native embedding to the first N dims and re-normalising is a
    supported operation, not a hack. Losses here: 2048->256 costs 0.85 pt on
    MTEB(Indic) for Param2, 1.07 pt on MTEB(eng) for Qwen3-8B (4096 native).
2605.26575  Hubness, Not Anisotropy, Drives Cross-Lingual Retrieval Asymmetry
    Cross-lingual retrieval is NOT symmetric: hub vectors attract neighbours in
    every language, so A->B and B->A disagree. Measured on production encoders
    including Qwen, on English/Bangla/Hindi/Arabic.
2311.18364  Hubness Reduction Improves Sentence-BERT Semantic Spaces
    The correction is training-free. We implement it as a post-transform so it
    works on vectors that came out of somebody else's server.

Interface contract
------------------
encode_query(texts, instruction) and encode_doc(texts) both return L2-normalised
float32 arrays of width ``dim``. Everything downstream assumes unit norm, so the
normalisation is done exactly once, here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Iterable, Protocol, Sequence

_usage_lock = threading.Lock()

import numpy as np

# ---------------------------------------------------------------------------
# token estimation (no tokenizer: we are API-only)
# ---------------------------------------------------------------------------

_ASCII = re.compile(r"[\x00-\x7f]")


def est_tokens(text: str) -> int:
    """Rough token count without a tokenizer.

    ASCII averages ~4 chars/token; Indic scripts under a 128k BPE vocab average
    ~1.6 chars/token. Underestimating is the failure that truncates mid-clause,
    so the Indic estimate is deliberately conservative.
    """
    if not text:
        return 0
    ascii_chars = len(_ASCII.findall(text))
    other = len(text) - ascii_chars
    return int(ascii_chars / 4.0 + other / 1.6 + 0.5)


# ---------------------------------------------------------------------------
# the protocol
# ---------------------------------------------------------------------------


class Embedder(Protocol):
    """Everything the pipeline is allowed to know about an embedding backend."""

    dim: int
    tag: str  # stable identifier, used as the cache namespace

    def encode_query(self, texts: Sequence[str], instruction: str | None = None) -> np.ndarray:
        """Question-conditioned vectors. Instruction is attended to, not pooled."""
        ...

    def encode_doc(self, texts: Sequence[str]) -> np.ndarray:
        """Passage vectors. No instruction (that is what both cards specify)."""
        ...


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def mrl_truncate(x: np.ndarray, dim: int) -> np.ndarray:
    """2205.13147: keep the first ``dim`` values, then re-normalise."""
    if x.shape[-1] == dim:
        return _unit(x.astype(np.float32))
    return _unit(x[..., :dim].astype(np.float32))


# ---------------------------------------------------------------------------
# hubness correction (2605.26575 / 2311.18364)
# ---------------------------------------------------------------------------


@dataclass
class HubnessReducer:
    """Training-free hubness mitigation, applied to vectors from any API.

    ``center``  subtract the corpus mean, then re-normalise. Cheap, closest to
                the "all-but-the-top" family cited by 2311.18364.
    ``csls``    leave vectors alone; correct at *scoring* time using each point's
                mean similarity to its k nearest neighbours. Needs a corpus, so
                it is only usable in evaluation, not in a live single-request
                path. Exposed as ``csls_adjust``.
    ``none``    for comparison only.
    """

    mode: str = "center"
    mu: np.ndarray | None = None
    r: np.ndarray | None = None

    def fit(self, corpus: np.ndarray, k: int = 10) -> "HubnessReducer":
        corpus = _unit(np.asarray(corpus, dtype=np.float32))
        if self.mode == "none":
            return self
        self.mu = corpus.mean(axis=0, keepdims=True)
        if self.mode == "csls":
            sims = corpus @ corpus.T
            np.fill_diagonal(sims, -np.inf)
            kk = min(k, max(1, len(corpus) - 1))
            top = np.sort(sims, axis=1)[:, -kk:]
            self.r = top.mean(axis=1)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = _unit(np.asarray(x, dtype=np.float32))
        if self.mode == "center" and self.mu is not None:
            return _unit(x - self.mu)
        return x

    def csls_adjust(self, sims: np.ndarray) -> np.ndarray:
        """2*cos - r(query) - r(candidate). Only valid with corpus statistics."""
        if self.mode != "csls" or self.r is None:
            return sims
        return 2.0 * sims - self.r.mean() - self.r[:, None] if sims.ndim == 2 else sims


# ---------------------------------------------------------------------------
# vector cache: content-addressed, so a retry never re-bills a token
# ---------------------------------------------------------------------------


class SemanticCache:
    """Near-duplicate vector reuse without another model call.

    The semantic-caching literature (2607.00394, 2601.23088) assumes the
    embedding is cheap and the generation is expensive. Here the embedding IS the
    cost, so the similarity probe has to be lexical: normalise the text (case,
    whitespace, punctuation), look up an exact normalised key, then fall back to
    token-set Jaccard against recent entries. Reuse the vector when either
    matches - no API call, no handshake, sub-millisecond.
    """

    PUNCT = ".,!?;:\"'()[]{}<>\n\t"

    def __init__(self, max_items: int = 2048, jaccard: float = 0.9):
        from collections import OrderedDict

        self.max_items = max_items
        self.jaccard = jaccard
        self._by_key: "OrderedDict[str, tuple[np.ndarray, frozenset]]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    @classmethod
    def normalise(cls, text: str) -> str:
        t = unicodedata.normalize("NFC", text).lower()
        t = t.translate(str.maketrans("", "", cls.PUNCT))
        return " ".join(t.split())

    def get(self, text: str):
        key = self.normalise(text)
        hit = self._by_key.get(key)
        if hit is not None:
            self._by_key.move_to_end(key)
            self.hits += 1
            return hit[0]
        toks = frozenset(key.split())
        if not toks:
            return None
        for k, (vec, tk) in self._by_key.items():
            if abs(len(tk) - len(toks)) > 2:
                continue
            inter = len(toks & tk)
            if inter and inter / (len(toks) + len(tk) - inter) >= self.jaccard:
                self.hits += 1
                return vec
        self.misses += 1
        return None

    def put(self, text: str, vec: np.ndarray) -> None:
        key = self.normalise(text)
        if not key:
            return
        self._by_key[key] = (np.asarray(vec, dtype=np.float32), frozenset(key.split()))
        self._by_key.move_to_end(key)
        while len(self._by_key) > self.max_items:
            self._by_key.popitem(last=False)


class VectorCache:
    def __init__(self, path: str | Path | None):
        self.path = None if path is None else str(path)
        self.conn = None
        if self.path:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            # the server answers requests on a different thread than the one that
            # built the cache; sqlite's default affinity would raise there
            self.conn = sqlite3.connect(self.path, check_same_thread=False)
            self._lock = threading.Lock()
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS v (k TEXT PRIMARY KEY, dim INTEGER, vec BLOB)"
            )
            self.conn.commit()

    def _key(self, tag: str, role: str, instruction: str | None, text: str) -> str:
        h = hashlib.sha256()
        for part in (tag, role, instruction or "", text):
            h.update(part.encode("utf-8"))
            h.update(b"\x1f")
        return h.hexdigest()

    def get(self, tag, role, instruction, text):
        if not self.conn:
            return None
        with self._lock:
            row = self.conn.execute(
                "SELECT dim, vec FROM v WHERE k=?", (self._key(tag, role, instruction, text),)
            ).fetchone()
        if not row:
            return None
        return np.frombuffer(row[1], dtype=np.float32).reshape(row[0])

    def put(self, tag, role, instruction, text, vec):
        if not self.conn:
            return
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO v (k,dim,vec) VALUES (?,?,?)",
                (self._key(tag, role, instruction, text), len(vec), vec.astype(np.float32).tobytes()),
            )

    def commit(self):
        if self.conn:
            with self._lock:
                self.conn.commit()


# ---------------------------------------------------------------------------
# HTTP embedder (OpenAI-compatible)
# ---------------------------------------------------------------------------


@dataclass
class EmbedderConfig:
    base_url: str = "https://router.huggingface.co/v1"
    model: str = "Qwen/Qwen3-Embedding-8B"
    api_key_env: str = "HF_TOKEN"
    api_key: str | None = None
    # prepend: instruction goes into the text (Qwen3 convention)
    # field:   instruction is a top-level JSON field (Param2 vLLM)
    # none:    model takes no instruction
    style: str = "prepend"
    dimensions: int | None = None  # native/MRL width requested from the server
    dim: int = 256  # what we keep
    batch: int = 32
    concurrency: int = 8
    timeout: float = 60.0
    hubness: str = "center"

    @classmethod
    def from_toml(cls, path: str | Path) -> "EmbedderConfig":
        import tomllib

        with open(path, "rb") as f:
            raw = tomllib.load(f).get("embedder", {})
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


class HttpEmbedder:
    def __init__(self, cfg: EmbedderConfig, cache: VectorCache | None = None):
        self.cfg = cfg
        self.dim = cfg.dim
        self.tag = f"http:{cfg.model}:{cfg.style}:{cfg.dim}"
        self.cache = cache
        self._key = cfg.api_key or os.environ.get(cfg.api_key_env, "")
        self._hub = HubnessReducer(mode=cfg.hubness)
        self._sem = SemanticCache()
        self.tokens_in = 0
        self.calls = 0
        # one persistent connection: a fresh TLS handshake per call costs ~40%
        # of the latency (512ms vs 307ms measured on the live endpoint)
        import httpx

        self._client = httpx.Client(timeout=cfg.timeout)

    # -- request plumbing ---------------------------------------------------

    def _format(self, text: str, instruction: str | None, role: str) -> str:
        if not instruction or role != "query":
            return text
        if self.cfg.style == "prepend":
            return f"Instruct: {instruction}\nQuery: {text}"
        return text

    def _post(self, texts: Sequence[str]) -> np.ndarray:
        import time

        import httpx

        url = self.cfg.base_url.rstrip("/") + "/embeddings"
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"

        def one(chunk: list[str], attempt: int = 0) -> list[list[float]]:
            payload = {"model": self.cfg.model, "input": chunk}
            if self.cfg.dimensions:
                payload["dimensions"] = self.cfg.dimensions
            if self.cfg.style == "field":
                payload["instruction"] = self._pending_instruction
            try:
                r = self._client.post(url, json=payload, headers=headers)
            except Exception as e:  # network
                if attempt >= 4 or len(chunk) == 1:
                    raise
                time.sleep(1.5 * 2**attempt)
                return one(chunk, attempt + 1)
            if r.status_code == 200:
                js = r.json()
                with _usage_lock:
                    self.tokens_in += int(js.get("usage", {}).get("prompt_tokens", 0))
                    self.calls += 1
                data = sorted(js["data"], key=lambda d: d.get("index", 0))
                return [d["embedding"] for d in data]
            if r.status_code == 429 or r.status_code >= 500:
                if attempt < 4:
                    time.sleep(1.5 * 2**attempt)
                    return one(chunk, attempt + 1)
                if len(chunk) > 1:  # a too-large batch is the usual 500
                    mid = len(chunk) // 2
                    return one(chunk[:mid], 0) + one(chunk[mid:], 0)
            raise RuntimeError(f"embedding API {r.status_code}: {r.text[:400]}")

        chunks = [list(texts[i : i + self.cfg.batch]) for i in range(0, len(texts), self.cfg.batch)]
        if len(chunks) == 1 or self.cfg.concurrency <= 1:
            out: list[list[float]] = []
            for c in chunks:
                out.extend(one(c))
            return np.asarray(out, dtype=np.float32)

        # Batches are independent, so a long document's cost is round-trips x
        # concurrency, not round-trips. Order is preserved by index.
        from concurrent.futures import ThreadPoolExecutor

        results: list[list[list[float]]] = [[]] * len(chunks)
        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as ex:
            futs = {ex.submit(one, c): i for i, c in enumerate(chunks)}
            from concurrent.futures import as_completed

            for f in as_completed(futs):
                results[futs[f]] = f.result()
        out = [row for block in results for row in block]
        return np.asarray(out, dtype=np.float32)

    # -- public ------------------------------------------------------------

    def _encode(self, texts: Sequence[str], instruction: str | None, role: str, apply_hub: bool = True) -> np.ndarray:
        """Cache stores *raw* truncated vectors; hubness correction is applied on read.

        That keeps the cache reusable when the correction is fitted later, and
        makes `mode="none"` a true control against the same cache.
        """
        texts = list(texts)
        result: list[np.ndarray | None] = [None] * len(texts)
        missing: list[tuple[int, str]] = []
        for i, t in enumerate(texts):
            hit = self.cache.get(self.tag, role, instruction, t) if self.cache else None
            if hit is None:
                hit = self._sem.get(t)
            if hit is None:
                missing.append((i, self._format(t, instruction, role)))
            else:
                result[i] = hit
        if missing:
            self._pending_instruction = instruction
            vecs = mrl_truncate(self._post([t for _, t in missing]), self.dim)
            for (idx, _), v in zip(missing, vecs):
                result[idx] = v
                self._sem.put(texts[idx], v)
                if self.cache:
                    self.cache.put(self.tag, role, instruction, texts[idx], v)
            if self.cache:
                self.cache.commit()
        out = np.stack([v for v in result if v is not None])
        if apply_hub and self._hub.mu is not None:
            out = self._hub.transform(out)
        return out

    def fit_hubness(self, corpus: Sequence[str]) -> "HttpEmbedder":
        """2311.18364 / 2605.26575: fit the correction on a corpus, once.

        Cheap because the corpus vectors are already cached: this is a second
        read, not a second bill. Skipped entirely for ``hubness = "none"``.
        """
        if self.cfg.hubness == "none":
            return self
        raw = self._encode(corpus, None, "doc", apply_hub=False)
        self._hub.fit(raw)
        return self

    def encode_query(self, texts, instruction=None):
        return self._encode(texts, instruction, "query")

    def encode_doc(self, texts):
        return self._encode(texts, None, "doc")


# ---------------------------------------------------------------------------
# mock embedder: no network, deterministic, bag-of-tokens hashing
# ---------------------------------------------------------------------------


class MockEmbedder:
    """For building and testing the pipeline before a key exists.

    Semantics are bag-of-tokens, so quality is meaningless - but plumbing,
    calibration code paths, and the server work end to end. ``alias_map`` lets
    the synthetic generator share canonical tokens across languages, so the
    cross-lingual drift metric also exercises real numbers.
    """

    def __init__(self, dim: int = 256, alias_map: dict[str, str] | None = None, seed: int = 0):
        self.dim = dim
        self.tag = f"mock:{dim}"
        self.seed = seed
        self.alias = {k.casefold(): v.casefold() for k, v in (alias_map or {}).items()}

    def _token_vec(self, tok: str) -> np.ndarray:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        rng = np.random.default_rng(h ^ self.seed)
        return rng.normal(size=self.dim).astype(np.float32)

    def _vec(self, text: str, instruction: str | None) -> np.ndarray:
        norm = unicodedata.normalize("NFKC", text).casefold()
        toks = re.findall(r"\w+", norm)
        toks = [self.alias.get(t, t) for t in toks]
        if instruction:
            # Instruction contributes a small, typed offset rather than drowning
            # the state - mirroring "attended to but not pooled".
            itoks = re.findall(r"\w+", unicodedata.normalize("NFKC", instruction).casefold())
            toks = toks + itoks * 0  # placeholder: keep it out of the pool
            offset = 0.15 * np.sum([self._token_vec(t) for t in itoks], axis=0)
        else:
            offset = 0.0
        if not toks:
            return _unit(np.zeros(self.dim) + 1e-6)
        acc = np.sum([self._token_vec(t) for t in toks], axis=0) / np.sqrt(len(toks))
        return _unit(acc + offset)

    def encode_query(self, texts, instruction=None):
        return np.stack([self._vec(t, instruction) for t in texts])

    def encode_doc(self, texts):
        return np.stack([self._vec(t, None) for t in texts])


def make_embedder(kind: str = "mock", cfg: EmbedderConfig | None = None, cache_dir: str | None = None, **kw):
    """Factory used by every entry point: --embedder mock|http."""
    if kind == "mock":
        return MockEmbedder(**kw)
    cfg = cfg or EmbedderConfig()
    cache = VectorCache(Path(cache_dir) / "vectors.sqlite" if cache_dir else None)
    return HttpEmbedder(cfg, cache=cache)
