# Indic languages (MASSIVE, 60 intents)

MASSIVE has 7 Indic languages. English label templates are shared across all of
them — the embedding space is one space, which is the whole point of Param2.

`python3 lang22.py --langs kn ml ta te ur --n 300`

| language | zero-shot (templates) | + bank 8/class |
|---|---|---|
| kn (Kannada) | 59.0% (skill 58.3) | **69.0% (68.5)** |
| ml (Malayalam) | 61.3% (60.7) | — |
| ta (Tamil) | 58.0% (57.3) | **67.7% (67.1)** |
| te (Telugu) | 60.0% (59.3) | — |
| ur (Urdu) | 59.0% (58.3) | — |
| hi (Hindi) | 53.5% (names) | 74.5% (16/class) |
| bn (Bengali) | 51.2% (names) | 69.8% (16/class) |

**Zero-shot works in every Indic language tested** with the same English
templates: 57–61% skill, similar to English's 55–65% on the same task. The bank
adds ~10 points wherever it was measured (kn, ta, hi, bn).

The Indic zero-shot numbers are **not worse than English** — a real finding: the
shared space makes the English label templates work in Dravidian and Indo-Aryan
scripts alike.

## Also tested

- Adding an `instruction` field to label embeddings: helps alone (61.4 -> 64.2 on
  BANKING77 with a good phrasing) but **does not stack** with templates (63.2 vs
  64.5) — it is just another template.
- 12 templates instead of 7: no gain (70.8 vs 71.9 after adapt).

## Coverage note

MASSIVE covers 7 of the 22 Indian languages Param2 supports. The remaining 15
(mr, gu, pa, or, as, ne, si, ...) have no public parallel intent benchmark at
this size; a probe would need a hand-built set. The mechanism (one shared space,
English label templates) does not depend on the language.


## News-headline classification (inltkh) — covers mr, gu, ta, te, ml

`python3 lang_news.py --langs mr gu ta te ml`  (3 classes each)

| language | task | zero-shot | skill |
|---|---|---|---|
| **mr** (Marathi) | news topic | 81.3% | **72.0** |
| **gu** (Gujarati) | news topic | 88.3% | **82.5** |
| ta (Tamil) | news topic | 87.0% | 80.5 |
| ml (Malayalam) | news topic | 90.7% | **86.0** |
| te (Telugu) | sentiment (pos/neg/neutral) | 49.3% | 24.0 |

Two languages newly covered: **Marathi and Gujarati** (MASSIVE has neither).

The Telugu collapse is informative: its labels are sentiment, not topic, and
"the headline is about positive" is the wrong template. Swapping to
sentiment-shaped templates ("the sentiment is {d}") moved it only 49.3 -> 50.0 —
so 3-class sentiment from a frozen encoder stays hard even with the right frame.

**Coverage: 11 Indian languages** measured (plus English) —
hi, bn, kn, ml, ta, te, ur (MASSIVE) · mr, gu (inltkh) · **pa, ori** (IndicNLPNews).

### Punjabi / Oriya (IndicNLPNewsClassification)

`python3 lang_news2.py --langs pa ori`

| language | classes | zero-shot | skill |
|---|---|---|---|
| **pa** (Punjabi) | 4 (business, entertainment, sports, politics) | 95.0% | **93.3** |
| **ori** (Oriya) | 4 (business, crime, entertainment, sports) | 90.3% | **87.1** |

These two are the highest zero-shot scores in the project. Label ids carry no
names in the dataset; the class names come from the AI4Bharat README table in id
order — a wrong assumption would have shown up as near-chance, so the numbers
are self-checking.
