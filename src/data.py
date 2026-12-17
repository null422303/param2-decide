"""Synthetic bilingual states + a question bank, so the pipeline runs today.

Not a benchmark. This exists so that every module - chunking, pooling, training,
calibration, the server - can be exercised end to end before any API key exists,
and so the cross-lingual machinery has parallel states to measure drift on.

Real deployment: replace ``states.jsonl`` with your own rows; the schema is

    {"id": ..., "text": ..., "lang": "hi", "group": "g0001"}

``group`` links translations of the same message. That is what makes the
cross-lingual drift metric in eval.py computable at all.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from bank import Bank, Question, Target, write_jsonl

# --------------------------------------------------------------------------
# tiny glossary: native topic words -> canonical English tokens.
# Only MockEmbedder uses this, to make cross-lingual states share tokens.
# A real encoder does not need it - it aligns languages in its own space.
# --------------------------------------------------------------------------

ALIAS: dict[str, str] = {
    # refund
    "रिफंड": "refund", "धनवापसी": "refund", "परतावा": "refund", "রিফান্ড": "refund",
    "पैसे": "refund", "पैसे": "refund", "पैसे": "refund",
    # billing
    "बिल": "billing", "बिलिंग": "billing", "बीजक": "billing", "বিল": "billing",
    "चार्ज": "charge", "शुल्क": "charge", "শুল্ক": "charge",
    # shipping
    "डिलीवरी": "delivery", "पहुंच": "delivery", "डिलिव्हरी": "delivery", "ডেলিভারি": "delivery",
    "पार्सल": "parcel", "पार्सल": "parcel", "পার্সেল": "parcel",
    # tech
    "ऐप": "app", "अॅप": "app", "অ্যাপ": "app", "एप्लिकेशन": "app",
    "काम": "work", "त्रुटी": "error", "ত্রুটি": "error", "गड़बड़ी": "error",
    # account
    "खाता": "account", "खाते": "account", "অ্যাকাউন্ট": "account",
    "पासवर्ड": "password", "पासवर्ड": "password", "পাসওয়ার্ড": "password",
}

TOPICS = ["refund", "billing", "shipping", "tech", "account"]

BODIES: dict[str, dict[str, list[str]]] = {
    "en": {
        "refund": [
            "I was charged twice and I want a refund for the duplicate charge.",
            "The order never arrived, please refund the amount.",
        ],
        "billing": [
            "My bill is higher than usual and the charge is not explained.",
            "There is an extra charge on my invoice this month.",
        ],
        "shipping": [
            "My parcel was due last Monday and the delivery still has not happened.",
            "The delivery went to the wrong address, where is my parcel?",
        ],
        "tech": [
            "The app shows an error whenever I open the settings page.",
            "The app stopped working after the update and gives an error.",
        ],
        "account": [
            "I cannot log in, the password reset link never arrives.",
            "Someone changed my account email, I need access back.",
        ],
    },
    "hi": {
        "refund": [
            "मुझसे दो बार चार्ज लिया गया और मुझे रिफंड चाहिए।",
            "ऑर्डर नहीं पहुंचा, कृपया धनवापसी करें।",
        ],
        "billing": [
            "मेरा बिल ज़्यादा आया है और चार्ज का कारण नहीं बताया गया।",
            "इस महीने इनवॉइस पर अतिरिक्त चार्ज लगा है।",
        ],
        "shipping": [
            "मेरी डिलीवरी पिछले सोमवार आनी थी और पार्सल अभी नहीं आया।",
            "डिलीवरी गलत पते पर चली गई, मेरा पार्सल कहाँ है?",
        ],
        "tech": [
            "ऐप में सेटिंग्स खोलते ही गड़बड़ी आती है।",
            "अपडेट के बाद ऐप काम नहीं कर रहा और error दिखा रहा है।",
        ],
        "account": [
            "मैं लॉग इन नहीं कर पा रहा, पासवर्ड रीसेट लिंक नहीं आता।",
            "किसी ने मेरा खाता ईमेल बदल दिया है, मुझे एक्सेस चाहिए।",
        ],
    },
    "mr": {
        "refund": [
            "माझ्याकडून दोन वेळा चार्ज घेतला आणि मला परतावा हवा आहे.",
            "ऑर्डर पोहोचला नाही, कृपया धनवापसी करा.",
        ],
        "billing": [
            "माझे बिल जास्त आले आहे आणि चार्जचे कारण सांगितलेले नाही.",
            "या महिन्याच्या बिलावर अतिरिक्त शुल्क आले आहे.",
        ],
        "shipping": [
            "माझी डिलिव्हरी गेल्या सोमवारी यायची आणि पार्सल अजून आला नाही.",
            "डिलिव्हरी चुकीच्या पत्त्यावर गेली, माझे पार्सल कुठे आहे?",
        ],
        "tech": [
            "अ‍ॅपमध्ये सेटिंग्ज उघडताच त्रुटी येते.",
            "अपडेटनंतर अ‍ॅप काम करत नाही आणि error दाखवते.",
        ],
        "account": [
            "मी लॉग इन करू शकत नाही, पासवर्ड रीसेट लिंक येत नाही.",
            "कोणीतरी माझे खाते ईमेल बदलले आहे, मला प्रवेश हवा आहे.",
        ],
    },
    "bn": {
        "refund": [
            "আমার কাছে দুইবার চার্জ নেওয়া হয়েছে এবং আমি রিফান্ড চাই।",
            "অর্ডার আসেনি, অনুগ্রহ করে রিফান্ড দিন।",
        ],
        "billing": [
            "আমার বিল বেশি এসেছে এবং চার্জের কারণ বলা হয়নি।",
            "এই মাসে ইনভয়েসে বাড়তি শুল্ক যোগ হয়েছে।",
        ],
        "shipping": [
            "আমার ডেলিভারি গত সোমবার আসার কথা ছিল, পার্সেল এখনও আসেনি।",
            "ডেলিভারি ভুল ঠিকানায় গেছে, আমার পার্সেল কোথায়?",
        ],
        "tech": [
            "অ্যাপে সেটিংস খুললেই ত্রুটি দেখায়।",
            "আপডেটের পরে অ্যাপ কাজ করছে না এবং error দেখাচ্ছে।",
        ],
        "account": [
            "আমি লগ ইন করতে পারছি না, পাসওয়ার্ড রিসেট লিংক আসে না।",
            "কেউ আমার অ্যাকাউন্ট ইমেইল বদলেছে, আমার অ্যাক্সেস দরকার।",
        ],
    },
}

# variant index -> urgency level (0..3)
URGENCY = {0: 2, 1: 3}


def make_bank() -> Bank:
    questions = {
        "intent": Question(
            id="intent",
            type="choice",
            family="routing",
            instructions="Which team should handle this customer message?",
            criteria={
                "billing": "payments, charges, invoices and billing disputes",
                "shipping": "deliveries, missing parcels and wrong addresses",
                "refund": "money back for a duplicate charge or a failed order",
                "tech": "the product or app does not work",
                "account": "login, password and account access",
            },
            langs=["en", "hi", "mr", "bn"],
        ),
        "is_refund": Question(
            id="is_refund",
            type="noul",
            family="policy",
            instructions="Is the customer explicitly asking for money back?",
            criteria={
                "true": "the message asks for a refund or a reversal",
                "false": "the message asks for something else",
            },
            langs=["en", "hi", "mr", "bn"],
        ),
        "urgency": Question(
            id="urgency",
            type="score",
            family="triage",
            instructions="How urgent is this message for the support team?",
            criteria=["routine", "normal", "high", "critical"],
            langs=["en", "hi", "mr", "bn"],
        ),
        "needs_human": Question(
            id="needs_human",
            type="noul",
            family="triage",
            instructions="Does this message need a human reply rather than an automated one?",
            criteria={
                "true": "a person must step in",
                "false": "an automated reply is enough",
            },
            langs=["en", "hi", "mr", "bn"],
        ),
    }
    instruction_bank = {
        # task-family instructions, per 2608.29899: hold the encoder frozen and
        # put task specificity here. BharatGen found family instructions beat
        # per-task ones on held-out data.
        "routing": "Classify the topic of the given customer message:",
        "policy": "Decide whether the given policy condition holds for this message:",
        "triage": "Rate the operational urgency of the given customer message:",
        "choice": "Classify the given text:",
        "noul": "Decide whether the statement is true for the given text:",
        "score": "Rate the given text:",
    }
    return Bank(questions=questions, instruction_bank=instruction_bank)


def make_states(n: int = 600, seed: int = 0) -> list[dict]:
    """One *group* per meaning, with one member per language.

    The group is what makes cross-lingual drift measurable: same meaning, four
    encodings, distributions that should agree.
    """
    langs = list(BODIES)
    n_groups = max(1, n // len(langs))
    out: list[dict] = []
    for g in range(n_groups):
        topic = TOPICS[g % len(TOPICS)]
        variant = (g // len(TOPICS)) % 2
        for lang in langs:
            body = BODIES[lang][topic][variant]
            sid = f"s{len(out):05d}"
            out.append(
                {
                    "id": sid,
                    "group": f"g{g:05d}",
                    "lang": lang,
                    "topic": topic,
                    "variant": variant,
                    "text": body,
                }
            )
    return out


def make_gold(states: list[dict], bank: Bank, noise: float = 0.12, seed: int = 0) -> list[dict]:
    """Teacher-shaped distributions: mostly the right answer, some mass elsewhere."""
    rng = random.Random(seed)
    rows = []
    for s in states:
        topic = s["topic"]
        # intent: choice
        opts = bank["intent"].options()
        p = [(1.0 - noise) if o == topic else noise / (len(opts) - 1) for o in opts]
        rows.append(Target(s["id"], "intent", s["lang"], p).to_json())
        # is_refund: noul ordered [false, true]
        yes = 0.9 if topic == "refund" else 0.08
        rows.append(Target(s["id"], "is_refund", s["lang"], [1 - yes, yes]).to_json())
        # urgency: score over 4 levels, peaked on the variant's level
        lvl = URGENCY.get(s["variant"], 1)
        lv = [0.02] * 4
        lv[lvl] = 0.82
        rest = (1.0 - lv[lvl]) / 3.0
        lv = [rest if i != lvl else lv[i] for i in range(4)]
        rows.append(Target(s["id"], "urgency", s["lang"], lv).to_json())
        # needs_human
        nh = 0.75 if topic in ("refund", "account") else 0.3
        rows.append(Target(s["id"], "needs_human", s["lang"], [1 - nh, nh]).to_json())
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/mock")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bank = make_bank()
    bank.save(out / "bank.json")
    states = make_states(args.n, args.seed)
    write_jsonl(out / "states.jsonl", states)
    write_jsonl(out / "gold.jsonl", make_gold(states, bank, seed=args.seed))
    (out / "alias.json").write_text(json.dumps(ALIAS, ensure_ascii=False, indent=2), encoding="utf-8")
    langs = sorted({s["lang"] for s in states})
    print(f"states={len(states)} groups={len(states)//len(langs)} langs={langs} -> {out}")
    print(f"questions={len(bank)}  gold rows={len(states) * len(bank)}")


if __name__ == "__main__":
    main()
