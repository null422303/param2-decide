"""Fetch Wikipedia science articles and chunk them for retrieval-augmented MCQ."""
from __future__ import annotations
import json, re, urllib.parse
from pathlib import Path
import httpx

TITLES = [
    "Light", "Photosynthesis", "Electricity", "Magnetism", "Solar System", "Water cycle", "Cell",
    "Chemical reaction", "Force", "Gravity", "Energy", "Simple machine", "Ecosystem", "Adaptation",
    "Evolution", "Weather", "Climate", "Rock cycle", "Volcano", "Earthquake", "Gene", "DNA",
    "Atom", "Molecule", "Periodic table", "Acid", "Base (chemistry)", "Oxidation", "Nutrition",
    "Digestive system", "Circulatory system", "Respiratory system", "Nervous system", "Plant",
    "Seed", "Mars", "Moon", "Planet", "Star", "Sun", "Sound", "Heat", "Temperature", "Pressure",
    "Density", "Friction", "Newton's laws of motion", "Inertia", "States of matter", "Solid",
    "Liquid", "Gas", "Boiling point", "Evaporation", "Condensation", "Chlorophyll", "Mitosis",
    "Meiosis", "Protein", "Enzyme", "Bacteria", "Virus", "Fungus", "Insect", "Mammal", "Bird",
    "Fish", "Amphibian", "Reptile", "Mineral", "Soil", "Erosion", "Fossil", "Predation",
    "Symbiosis", "Food chain", "Trophic level", "Skeleton", "Muscle", "Blood", "Heart", "Brain",
    "Lung", "Stomach", "Kidney", "Bone", "Skin", "Crystal", "Solution (chemistry)", "Salt",
    "Hydrogen", "Oxygen", "Carbon dioxide", "Nitrogen", "Water", "Air", "Rain", "Snow", "Wind",
    "Lightning", "Rainbow", "Lens", "Mirror", "Prism", "Colour", "Optics", "Wave", "Frequency",
    "Electric current", "Circuit", "Battery (electricity)", "Magnet", "Electromagnet",
]

def fetch(title: str, cache: Path) -> str:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / (re.sub(r"[^a-z0-9]+", "_", title.lower()) + ".txt")
    if f.exists():
        return f.read_text(encoding="utf-8")
    try:
        r = httpx.get("https://en.wikipedia.org/w/api.php",
                      params={"action": "query", "prop": "extracts", "explaintext": "1",
                              "format": "json", "titles": title, "redirects": "1"},
                      headers={"User-Agent": "param2-decide-research/1.0"}, timeout=60)
        text = next(iter(r.json()["query"]["pages"].values())).get("extract", "")
    except Exception:
        text = ""
    f.write_text(text, encoding="utf-8")
    return text

def chunk(text: str, max_chars: int = 900) -> list[str]:
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) > 60]
    out, cur = [], ""
    for p in paras:
        if len(cur) + len(p) > max_chars and cur:
            out.append(cur); cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur: out.append(cur)
    return out

def main():
    cache = Path("data/wikisci")
    all_chunks, meta = [], []
    for t in TITLES:
        txt = fetch(t, cache)
        if len(txt) < 500: continue
        ch = chunk(txt)
        all_chunks += ch
        meta += [{"title": t} for _ in ch]
    Path("runs/wikicorpus").mkdir(parents=True, exist_ok=True)
    Path("runs/wikicorpus/chunks.json").write_text(json.dumps({"texts": all_chunks, "meta": meta}))
    print(f"{len(TITLES)} titles -> {len(all_chunks)} chunks, "
          f"total chars {sum(len(c) for c in all_chunks)}")
    print("sample:", all_chunks[0][:160])

if __name__ == "__main__":
    main()
