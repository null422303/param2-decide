"""A search tool for the decision engine.

Rules allow public data and libraries; a search API is not an AI model. The
engine calls this when a question needs evidence outside the state.

Backend: Wikipedia's search page (HTML, no key). The API endpoint rate-limits
hard after bulk fetching (429), and DuckDuckGo's HTML endpoint is captcha-walled
from this host, so the search page is the one that stays available.

    from search import web_search
    hits = web_search("which planet is known as the red planet", k=3)
    # -> [{"title": ..., "text": ...}, ...]
"""
from __future__ import annotations

import html
import re

import httpx

UA = {"User-Agent": "param2-decide/1.0 (research)"}
WP_SEARCH = "https://en.wikipedia.org/w/index.php"


def _clean(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def web_search(query: str, k: int = 3, timeout: float = 25.0) -> list[dict]:
    """Return up to k results as {title, text}. Never raises."""
    try:
        r = httpx.get(WP_SEARCH, params={"search": query[:300]}, headers=UA, timeout=timeout)
        if r.status_code != 200:
            return []
        t = r.text
        titles = re.findall(
            r'<div class="mw-search-result-heading"><a href="(/wiki/[^"]+)"[^>]*title="([^"]+)"', t)
        snips = re.findall(r'<div class="searchresult">(.*?)</div>', t, re.S)
        out = []
        for i, (_href, title) in enumerate(titles[:k]):
            text = _clean(snips[i]) if i < len(snips) else ""
            out.append({"title": html.unescape(title), "text": text})
        return out
    except Exception:  # noqa: BLE001 - search must never break a decision
        return []


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "which planet is known as the red planet"
    for h in web_search(q, 3):
        print(f"[{h['title']}] {h['text'][:160]}")
