"""Does the real encoder behave the way the design assumes?

Nine questions, answered with ~60 short strings and one API key. Every downstream
choice - centroid vs kNN, threshold vs temperature, centering or not, which MRL
dimension - is decided here rather than guessed.

    export PARAM_API_KEY=...
    python3 probe.py
"""

from __future__ import annotations

import itertools
import os
import sys

import httpx
import numpy as np

BASE = os.environ.get("PARAM_BASE", "https://api-3cf4b59f.bharatgen.com/v1")
KEY = os.environ.get("PARAM_API_KEY", "")
MODEL = os.environ.get("PARAM_MODEL", "param2-embedding")
LANGS = ["en", "hi", "bn", "mr"]

# concept -> the same thing said four ways
PROBES: dict[str, dict[str, list[str]]] = {
    "refund": {
        "en": ["I was charged twice, I want my money back.", "How do I get a refund?"],
        "hi": ["मुझे दो बार पैसे कट गए, रिफंड चाहिए।", "पैसे वापस कैसे मिलेंगे?"],
        "bn": ["আমার দুবার টাকা কাটা হয়েছে, রিফান্ড চাই।", "টাকা ফেরত কিভাবে পাব?"],
        "mr": ["माझ्याकडून दोन वेळा पैसे कापले गेले, परतावा हवा.", "पैसे परत कसे मिळतील?"],
    },
    "shipping": {
        "en": ["My parcel has not arrived yet.", "Where is my delivery?"],
        "hi": ["मेरा पार्सल अभी तक नहीं आया।", "मेरी डिलीवरी कहाँ है?"],
        "bn": ["আমার পার্সেল এখনও আসেনি।", "আমার ডেলিভারি কোথায়?"],
        "mr": ["माझे पार्सल अजून आले नाही.", "माझी डिलिव्हरी कुठे आहे?"],
    },
    "login": {
        "en": ["I cannot log into my account.", "The app keeps rejecting my password."],
        "hi": ["मैं अपने खाते में लॉग इन नहीं कर पा रहा।", "ऐप मेरा पासवर्ड बार-बार गलत बताता है।"],
        "bn": ["আমি আমার অ্যাকাউন্টে লগ ইন করতে পারছি না।", "অ্যাপ বারবার আমার পাসওয়ার্ড ভুল বলছে।"],
        "mr": ["मी माझ्या खात्यात लॉग इन करू शकत नाही.", "अ‍ॅप माझा पासवर्ड पुन्हा पुन्हा चुकीचा सांगते."],
    },
    "billing": {
        "en": ["The invoice amount on my bill is wrong.", "Why is there an extra charge on my statement?"],
        "hi": ["मेरे बिल की राशि गलत है।", "मेरे स्टेटमेंट में अतिरिक्त शुल्क क्यों है?"],
        "bn": ["আমার বিলের পরিমাণ ভুল।", "আমার স্টেটমেন্টে বাড়তি চার্জ কেন?"],
        "mr": ["माझ्या बिलाची रक्कम चुकीची आहे.", "माझ्या स्टेटमेंटवर जादा शुल्क का आहे?"],
    },
    "close": {
        "en": ["Please delete my account and all my data.", "I want to cancel my subscription permanently."],
        "hi": ["कृपया मेरा खाता और सारा डेटा हटा दें।", "मैं अपनी सदस्यता हमेशा के लिए रद्द करना चाहता हूँ।"],
        "bn": ["দয়া করে আমার অ্যাকাউন্ট ও সব ডেটা মুছে দিন।", "আমি আমার সাবস্ক্রিপশন স্থায়ীভাবে বাতিল করতে চাই।"],
        "mr": ["कृपया माझे खाते आणि सर्व डेटा हटवा.", "मला माझी सदस्यता कायमची रद्द करायची आहे."],
    },
    "urgent": {
        "en": ["This is an emergency, I need help right now.", "Critical outage, everything is down."],
        "hi": ["यह आपातकाल है, मुझे अभी मदद चाहिए।", "गंभीर गड़बड़ी, सब कुछ ठप है।"],
        "bn": ["এটি জরুরি, আমার এখনই সাহায্য দরকার।", "গুরুতর সমস্যা, সব বন্ধ হয়ে গেছে।"],
        "mr": ["ही आपत्कालीन परिस्थिती आहे, मला आत्ताच मदत हवी.", "गंभीर बिघाड, सर्व बंद आहे."],
    },
}

HINGLISH = ["bhai mera paisa do baar kat gaya, refund chahiye", "mera parcel nahi aaya abhi tak"]
RUBRIC = ["routine, low priority", "normal business priority", "high priority", "critical, act now"]


def embed(texts: list[str], dim: int | None = None, instruction: str | None = None) -> np.ndarray:
    body: dict = {"model": MODEL, "input": list(texts)}
    if dim:
        body["dimensions"] = dim
    if instruction:
        body["instruction"] = instruction
    r = httpx.post(f"{BASE}/embeddings", headers={"Authorization": f"Bearer {KEY}"}, json=body, timeout=120)
    r.raise_for_status()
    d = r.json()
    if "data" not in d:
        raise SystemExit(f"API error: {d}")
    v = np.array([row["embedding"] for row in sorted(d["data"], key=lambda x: x["index"])], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def mrl(v: np.ndarray, dim: int) -> np.ndarray:
    v = v[:, :dim]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main() -> None:
    if not KEY:
        raise SystemExit("set PARAM_API_KEY")
    texts, meta = [], []
    for concept, per_lang in PROBES.items():
        for lang, lines in per_lang.items():
            for s in lines:
                texts.append(s)
                meta.append((concept, lang))
    print(f"embedding {len(texts)} probe strings ...", flush=True)
    V = embed(texts)
    dim = V.shape[1]
    print(f"native dim={dim}  unit_norm={np.allclose(np.linalg.norm(V, axis=1), 1, atol=1e-4)}\n")

    sim = V @ V.T
    off = ~np.eye(len(V), dtype=bool)
    print(f"[1] anisotropy      mean off-diagonal cosine = {sim[off].mean():.4f}  "
          f"(p95 {np.percentile(sim[off], 95):.4f})")
    centered = V - V.mean(0)
    centered /= np.linalg.norm(centered, axis=1, keepdims=True)
    cs = centered @ centered.T
    print(f"    after centering  mean off-diagonal cosine = {cs[off].mean():.4f}")

    def mask(fn):
        return np.array([[fn(a, b) for b in meta] for a in meta])

    SAME = mask(lambda a, b: a[0] == b[0])
    CROSS = SAME & mask(lambda a, b: a[1] != b[1])
    WITHIN = SAME & mask(lambda a, b: a[1] == b[1])
    UNREL = ~SAME

    for name, M in (("raw", sim), ("centered", cs)):
        same, cross, within, notsame = SAME, CROSS, WITHIN, UNREL
        print(f"[2] separation ({name:8s}) same-concept cross-lingual = {M[cross].mean():.4f} | "
              f"same-lang = {M[within].mean():.4f} | unrelated = {M[notsame].mean():.4f} | "
              f"gap = {M[cross].mean() - M[notsame].mean():+.4f}")

    # per-language-pair asymmetry: is bn->hi worse than hi->bn?
    print("\n[3] cross-lingual symmetry (same concept, raw)")
    idx = {(c, l): [i for i, m in enumerate(meta) if m == (c, l)] for c, l in meta}
    for a, b in itertools.combinations(LANGS, 2):
        vals = [sim[idx[(c, a)], :][:, idx[(c, b)]].mean() for c in PROBES]
        rev = [sim[idx[(c, b)], :][:, idx[(c, a)]].mean() for c in PROBES]
        print(f"    {a}->{b} {np.mean(vals):.4f}   {b}->{a} {np.mean(rev):.4f}   "
              f"asym {np.mean(vals) - np.mean(rev):+.4f}")

    print("\n[4] instruction sensitivity")
    base = embed(["I want a refund"])
    for instr in ["Sort support tickets by intent.", "How urgent is this message?"]:
        alt = embed(["I want a refund"], instruction=instr)
        print(f"    cos(no instruction, '{instr}') = {float((base * alt).sum()):.4f}")

    print("\n[5] MRL dimension vs separation")
    for d in (2048, 1024, 512, 256):
        W = mrl(V, d)
        S = W @ W.T
        same, cross = SAME, CROSS
        print(f"    dim={d:5d}  cross-lingual={S[cross].mean():.4f}  unrelated={S[~same].mean():.4f}  "
              f"gap={S[cross].mean() - S[~same].mean():+.4f}")

    print("\n[6] Hinglish")
    H = embed(HINGLISH)
    for i, h in enumerate(HINGLISH):
        best = max(PROBES, key=lambda c: float((H[i] * V[[j for j, m in enumerate(meta) if m == (c, "en")]].mean(0)).sum()))
        print(f"    '{h[:40]}' -> nearest concept '{best}'")

    print("\n[7] ordinal axis (score primitive)")
    R = embed(RUBRIC)
    axis = R[-1] - R[0]
    axis /= np.linalg.norm(axis)
    for i, r in enumerate(RUBRIC):
        print(f"    level {i+1}: projection on critical-routine axis = {float(R[i] @ axis):+.4f}")

    print("\n[8] nearest-centroid, zero training")
    ccents = {c: (V[[j for j, m in enumerate(meta) if m[0] == c]].mean(0)) for c in PROBES}
    correct = 0
    for i, (c, l) in enumerate(meta):
        pred = max(ccents, key=lambda k: float(V[i] @ ccents[k] / np.linalg.norm(ccents[k])))
        correct += int(pred == c)
    print(f"    nearest-centroid over {len(meta)} strings: {correct}/{len(meta)} = {correct/len(meta):.3f} correct")

    print("\n[9] threshold headroom")
    same, unrel = SAME, sim[UNREL]
    print(f"    unrelated pairs: mean {unrel.mean():.4f}  p99 {np.percentile(unrel, 99):.4f}  "
          f"p99.9 {np.percentile(unrel, 99.9):.4f}")
    print(f"    same-concept pairs: min {sim[same & off].min():.4f}  p05 {np.percentile(sim[same & off], 5):.4f}")
    print("    -> an absolute threshold is usable only if the two ranges separate")


if __name__ == "__main__":
    sys.exit(main())
