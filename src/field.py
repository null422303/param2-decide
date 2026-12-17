"""The long-context layer: a bounded field, plus an exact orbital store.

Papers
------
1810.00825  Set Transformer / PMA
    Pooling by multi-head attention is permutation-invariant by construction.
    Here the *seed is the question*, so the field is query-conditioned rather
    than a static average - PMA with q as the query bank entry.
2612.17084  Semantic Gravity Fields
    Two-part design worth copying even though SGF itself needs the KV cache:
      (a) a fixed-size resident state that represents all history read so far;
      (b) an exact store on disk ("orbital memory") recalled on demand.
    Also the strongest empirical warning against sliding windows: a streaming
    cache of the same size scores 10.6 where the field scores 86.3 on RULER.
    So: global attention over every chunk, never a window.
2608.29899  REIGN
    The stage that reads cached chunk vectors, not raw tokens. That is the only
    context-extension mechanism available to an API-only setup.
2505.21700  Rethinking Chunk Size for Long-Document Retrieval
    Overlap costs storage and duplicates; ~15% is the usual sweet spot when the
    chunk size already sits near the embedding model's useful resolution.

What this does NOT do
---------------------
2409.04701 Late Chunking needs token-level outputs (chunking before mean
pooling). A pooled /v1/embeddings response cannot support it. Documented here
because it is the first thing people reach for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from embedder import Embedder, _unit, est_tokens

DEFAULT_MAX_TOKENS = 1400  # inside Param2's 2048 limit with headroom
DEFAULT_OVERLAP = 0.15
MAX_FIELD_CHUNKS = 64  # bounded resident state, SGF-style


def chunk_text(text: str, max_tokens: int = DEFAULT_MAX_TOKENS, overlap: float = DEFAULT_OVERLAP) -> list[str]:
    """Split on paragraph/sentence boundaries, measured in estimated tokens."""
    text = text.strip()
    if not text:
        return [""]
    if est_tokens(text) <= max_tokens:
        return [text]

    # paragraph first, then sentence, then hard cut
    units = [p for p in text.split("\n") if p.strip()] or [text]
    pieces: list[str] = []
    for u in units:
        if est_tokens(u) <= max_tokens:
            pieces.append(u)
            continue
        buf = ""
        for sent in _split_sentences(u):
            if est_tokens(buf + " " + sent) <= max_tokens:
                buf = (buf + " " + sent).strip()
            else:
                if buf:
                    pieces.append(buf)
                while est_tokens(sent) > max_tokens:
                    pieces.append(sent[: int(len(sent) * max_tokens / max(1, est_tokens(sent)))])
                    sent = sent[len(pieces[-1]) :]
                buf = sent
        if buf:
            pieces.append(buf)

    # stitch to size
    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if est_tokens(cur + " " + p) <= max_tokens:
            cur = (cur + " " + p).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)

    if overlap <= 0 or len(chunks) < 2:
        return chunks
    back = int(max_tokens * overlap)
    out = [chunks[0]]
    for prev, nxt in zip(chunks, chunks[1:]):
        tail = prev.split()
        keep = max(0, int(len(tail) * back / max(1, len(tail))))
        out.append((" ".join(tail[-keep:]) + "\n" + nxt).strip() if keep else nxt)
    return out


def _split_sentences(text: str) -> list[str]:
    import re

    parts = re.split(r"(?<=[.!?।॥])\s+", text)
    return [p for p in parts if p.strip()]


@dataclass
class FieldState:
    """What the field holds for one state.

    ``orbital``  every chunk, in order - the exact store. Never discarded.
    ``vecs``     the *bounded* resident field: at most MAX_FIELD_CHUNKS vectors.
    """

    chunks: list[str]
    orbital_vecs: np.ndarray
    vecs: np.ndarray
    lang: str = "en"

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    def static(self) -> np.ndarray:
        """Gist vector: mean of the resident field (SGF's "whole history")."""
        return _unit(self.vecs.mean(axis=0))

    def attention(self, q_vec: np.ndarray, tau: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        """PMA with the question as seed (1810.00825). Returns (pooled, alpha)."""
        sims = self.vecs @ _unit(q_vec)
        alpha = _softmax(sims / max(tau, 1e-3))
        return _unit(alpha @ self.vecs), alpha

    def recall(self, q_vec: np.ndarray, k: int = 3) -> list[tuple[int, str, float]]:
        """Orbital recall: exact spans, best-first. Use this for any literal value."""
        sims = self.orbital_vecs @ _unit(q_vec)
        order = np.argsort(-sims)[:k]
        return [(int(i), self.chunks[int(i)], float(sims[int(i)])) for i in order]

    def stats(self, q_vec: np.ndarray) -> np.ndarray:
        """Scalar field diagnostics that the head can use."""
        sims = self.vecs @ _unit(q_vec)
        a = _softmax(sims / 0.25)
        ent = float(-(a * np.log(a + 1e-12)).sum()) / np.log(max(2, len(a)))
        return np.array(
            [
                float(sims.max()),
                float(sims.mean()),
                ent,  # diffuse vs focused: a diffuse field should lower confidence
                min(len(self.chunks), 32) / 32.0,
                float(self.vecs.std(axis=0).mean()),
            ],
            dtype=np.float32,
        )


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class FieldPooler:
    """Stage-2 over cached chunk vectors (REIGN, 2608.29899).

    The encoder is called once per chunk and never fine-tuned; everything after
    that is arithmetic on cached vectors, so this layer costs microseconds.
    """

    def __init__(
        self,
        embedder: Embedder,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        overlap: float = DEFAULT_OVERLAP,
        max_chunks: int = MAX_FIELD_CHUNKS,
        tau: float = 0.25,
    ):
        self.embedder = embedder
        self.max_tokens = max_tokens
        self.overlap = overlap
        self.max_chunks = max_chunks
        self.tau = tau

    def build(self, text: str, lang: str = "en", instruction: str | None = None) -> FieldState:
        """Encode the state once per (state[, instruction]) and pool it.

        ``instruction`` switches on the A'-full variant: chunks are encoded with
        the question as the *instruction*, so the encoder itself conditions the
        state on the question (both cards: the instruction is attended to but
        not pooled). Costs one call per (state, question) instead of one per
        state - the vectors are content-cached, so training pays it once.
        """
        chunks = chunk_text(text, self.max_tokens, self.overlap)
        vecs = (
            self.embedder.encode_query(chunks, instruction)
            if instruction
            else self.embedder.encode_doc(chunks)
        )

        # bounded resident state: pairwise-merge until it fits. The orbital
        # store keeps every original, so exactness is never lost.
        resident = vecs
        while len(resident) > self.max_chunks:
            n = len(resident)
            merged = []
            for i in range(0, n - 1, 2):
                merged.append(_unit(resident[i] + resident[i + 1]))
            if n % 2:
                merged.append(resident[-1])
            resident = np.stack(merged)
        return FieldState(chunks=chunks, orbital_vecs=vecs, vecs=resident, lang=lang)

    def represent(self, fs: FieldState, q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The state representation the head consumes: (state_vec, stats)."""
        pooled, _ = fs.attention(q_vec, self.tau)
        # gist and focus both matter: half static, half question-conditioned
        state_vec = _unit(0.5 * pooled + 0.5 * fs.static())
        return state_vec, fs.stats(q_vec)
