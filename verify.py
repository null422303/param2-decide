"""Propose then verify: the part that makes "lossless" true.

An embedding is a lossy summary. A *decision* need not be. The rule is:

    the vector proposes a span; the text confirms the claim.

So every decision is post-checked against the verbatim unit it came from. If the
decisive string is not in the winning span, the answer is downgraded rather than
shipped. Numeric claims are checked by extraction, not by similarity: a model
that "feels" that 47,500 is in a document is not evidence that it is.

Normalisation matters more than it looks: ₹47,500 / Rs. 47,500 / 47500 / ४७,५००
are the same number, and a verifier that misses one of them will call a correct
decision unconfirmed. Indic digits are folded, separators are stripped, and
Unicode is NFC-normalised before comparison.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Devanagari, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Oriya, Gurmukhi
_DIGIT_MAP = {}
for base in (0x0966, 0x09E6, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66, 0x0AE6, 0x0B66, 0x0A66):
    for i in range(10):
        _DIGIT_MAP[base + i] = str(i)

_CURRENCY = re.compile(r"(₹|rs\.?|rupees?|inr|৳|টাকা|रुपये|रु\.?|रुपया)", re.I)
_NUM = re.compile(r"\d[\d,\.]*")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = "".join(_DIGIT_MAP.get(ord(c), c) for c in t)
    t = t.lower()
    t = _CURRENCY.sub(" ", t)
    t = t.replace(",", "").replace(" ", "")
    return t


def numbers(text: str) -> set[str]:
    """Every numeric token, separators and currency marks removed.

    '₹47,500' -> {'47500'}; '4.2.1' -> {'421'} but '4.2' decimals survive as the
    trailing group, so we also keep the raw cleaned token.
    """
    out = set()
    cleaned = "".join(_DIGIT_MAP.get(ord(c), c) for c in unicodedata.normalize("NFC", text))
    for m in _NUM.finditer(cleaned):
        tok = m.group(0)
        if re.fullmatch(r"\d{1,3}(,\d{2,3})+", tok) or "," in tok:
            out.add(tok.replace(",", ""))
        stripped = tok.replace(",", "")
        out.add(stripped)
        out.add(stripped.replace(".", ""))
    return {x for x in out if x}


@dataclass
class Evidence:
    status: str  # confirmed | unconfirmed | absent
    span: str | None = None
    matched: str | None = None
    unit_index: int | None = None
    checks: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"status": self.status, "span": self.span, "matched": self.matched,
                "unit_index": self.unit_index, "checks": self.checks}


def check_claim(unit_text: str, claim: str) -> tuple[str, str | None]:
    """Is `claim` present in `unit_text`? Returns (status, what matched).

    Numbers are compared as sets. Everything else is compared as a normalised
    substring, so punctuation, case, and Indic digits do not cause false alarms.
    """
    a_units = numbers(unit_text)
    b_units = numbers(claim)
    if b_units:
        hit = a_units & b_units
        if hit:
            return "confirmed", sorted(hit)[0]
        return "unconfirmed", None
    nc, nu = normalize(claim), normalize(unit_text)
    if not nc:
        return "unconfirmed", None
    if nc in nu:
        return "confirmed", claim
    # the claim may be longer than the span's phrasing; try its distinctive tail
    words = claim.split()
    for n in (4, 3, 2):
        if len(words) >= n:
            frag = " ".join(words[:n])
            if normalize(frag) and normalize(frag) in nu:
                return "confirmed", frag
    return "unconfirmed", None


def verify(state: str, claim: str, units: list[str] | None = None,
           proposed_index: int | None = None) -> Evidence:
    """Verify a claim against the state, preferring the proposed span.

    Order: the proposed span first (cheap, and it is what the decision used),
    then every other unit (recovers a correct answer whose best span was not the
    one the vector picked).
    """
    if units is None:
        units = [state]
    order = list(range(len(units)))
    if proposed_index is not None and 0 <= proposed_index < len(units):
        order.remove(proposed_index)
        order.insert(0, proposed_index)
    for i in order:
        status, matched = check_claim(units[i], claim)
        if status == "confirmed":
            return Evidence("confirmed", units[i][:400], matched, i,
                            {"search_order": "proposed_first", "n_units": len(units)})
    return Evidence("absent", None, None, None, {"n_units": len(units)})


def verify_answer(state: str, answer: dict, units: list[str] | None = None) -> dict:
    """Attach evidence to an engine answer: confirmed / unconfirmed / absent.

    For `choice` the claim is the chosen option's *text*. For `noul` a 'yes'
    needs the statement present, while a 'no' is supported by its absence - so
    the two directions are not symmetric and must not share a status name.
    """
    prop = (answer.get("support") or {})
    claim = answer.get("claim") or answer.get("choice_text")
    if not claim:
        return answer
    ev = verify(state, claim, units, prop.get("unit_index"))
    out = dict(answer)
    out["evidence"] = ev.as_dict()
    if answer.get("type") == "noul" and (answer.get("noul") or 0) < 0.5:
        out["evidence"]["status"] = "absent" if ev.status == "absent" else "contradicted"
        out["evidence"]["note"] = "a negative answer is supported by absence, not presence"
    return out


def downgrade(answer: dict) -> dict:
    """Apply the verification policy: unverified high-confidence answers abstain."""
    ev = answer.get("evidence") or {}
    if ev.get("status") in ("confirmed", "not_applicable", None):
        return answer
    out = dict(answer)
    out["route"] = "review"
    out["reason_codes"] = list(answer.get("reason_codes") or []) + [f"evidence_{ev.get('status')}"]
    out["abstain"] = True
    return out


if __name__ == "__main__":
    demos = [
        ("The assistance is ₹47,500 per beneficiary.", "₹47,500"),
        ("The assistance is Rs. 47,500 per beneficiary.", "47500"),
        ("सहायता ४७,५०० रुपये प्रति लाभार्थी है।", "47500"),
        ("The assistance is ₹47,500.", "₹12,300"),
        ("Any permanent government employee is excluded.", "permanent government employee"),
    ]
    for text, claim in demos:
        ev = verify(text, claim)
        print(f"{ev.status:12s} {claim:32s} <- {text[:52]}")
