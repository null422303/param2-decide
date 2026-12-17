"""Build the pages.dev site: neumorphic landing + markdown docs rendered to HTML."""
from __future__ import annotations
import pathlib
from markdown_it import MarkdownIt

SITE = pathlib.Path("site"); SITE.mkdir(exist_ok=True)

BASE_CSS = """
:root{
  --bg:#e3e8f0; --ink:#28323f; --mute:#7c8a9c;
  --accent:#4a7df0; --green:#1f9e5b; --red:#cf4a3d;
  --out: 9px 9px 18px rgba(160,174,196,.55), -9px -9px 18px rgba(255,255,255,.95);
  --out-sm: 5px 5px 10px rgba(160,174,196,.55), -5px -5px 10px rgba(255,255,255,.95);
  --in: inset 6px 6px 12px rgba(160,174,196,.55), inset -6px -6px 12px rgba(255,255,255,.92);
  --in-sm: inset 3px 3px 7px rgba(160,174,196,.58), inset -3px -3px 7px rgba(255,255,255,.92);
}
*{box-sizing:border-box}
html,body{min-height:100%}
body{margin:0; padding:36px 18px 60px; font:14px/1.6 "Inter","Segoe UI",system-ui,-apple-system,sans-serif;
  color:var(--ink); background:radial-gradient(1200px 600px at 50% -10%,#f2f5fa 0%,var(--bg) 45%,#d7deea 100%);
  display:flex; justify-content:center; align-items:flex-start}
.app{width:100%; max-width:960px; min-width:0}
.card, .small, .stat, .doclink, .doc{min-width:0}
.top{display:flex; align-items:center; gap:14px; margin:0 6px 26px; flex-wrap:wrap}
.logo{width:46px;height:46px;border-radius:16px;display:flex;align-items:center;justify-content:center;font-size:20px;
  color:var(--accent); background:linear-gradient(145deg,#eef2f8,#d5dce8); box-shadow:var(--out-sm)}
.brand h1{margin:0; font-size:19px; letter-spacing:-.2px}
.brand p{margin:1px 0 0; color:var(--mute); font-size:12.5px}
.tags{margin-left:auto; display:flex; gap:10px; flex-wrap:wrap}
.tag{font:600 11px ui-monospace,Consolas,monospace; color:var(--mute); padding:8px 14px; border-radius:12px;
  background:linear-gradient(145deg,#eef2f8,#d5dce8); box-shadow:var(--out-sm)}
.tag.con{color:var(--accent)}
.card{background:linear-gradient(145deg,#eef2f8,#dfe5f0); border-radius:24px; padding:24px 26px; box-shadow:var(--out);
  margin-bottom:22px}
.lbl{display:block; font:700 11px "Inter",sans-serif; letter-spacing:1.2px; text-transform:uppercase; color:var(--mute); margin:0 0 14px}
.lbl small{font-weight:500; text-transform:none; letter-spacing:0; margin-left:6px; color:#98a4b5}
.row{display:flex; gap:12px; flex-wrap:wrap; align-items:center}
.btn{display:inline-block; border:none; cursor:pointer; border-radius:14px; padding:12px 20px; text-decoration:none;
  font:600 13.5px "Inter",system-ui,sans-serif; color:var(--ink);
  background:linear-gradient(145deg,#eef2f8,#d5dce8); box-shadow:var(--out-sm)}
.btn:hover{color:var(--accent)}
.btn.primary{color:#fff; background:linear-gradient(145deg,#5b8cff,#3d6be0);
  box-shadow:5px 5px 12px rgba(160,174,196,.6), -5px -5px 12px rgba(255,255,255,.95)}
.hint{font-size:11.5px; color:var(--mute)}
"""

# ---------------------------------------------------------------- landing
INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>param2-decide — typed decisions on Param 2 Embedding</title>
<meta name="description" content="A typed decision model built only on Param 2 Embedding — choice, noul, score — no LLM, no training.">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="canonical" href="https://param2-decide.pages.dev/">
<style>__CSS__
.hero h2{font-size:30px; line-height:1.25; margin:0 0 14px; letter-spacing:-.4px}
.hero p.lead{font-size:15px; color:#4e5c6d; margin:0 0 20px; max-width:720px}
.stats{display:grid; grid-template-columns:repeat(4,1fr); gap:16px}
.stats>*{min-width:0}
@media (max-width:820px){ .stats{grid-template-columns:repeat(2,1fr)} }
.stat{background:linear-gradient(145deg,#eef2f8,#dbe2ee); border-radius:18px; padding:16px 18px; box-shadow:var(--out-sm)}
.stat b{display:block; font:800 24px/1.1 ui-monospace,Consolas,monospace; color:var(--accent)}
.stat.g b{color:var(--green)}
.stat span{display:block; font-size:11px; color:var(--mute); margin-top:4px}
.cards3{display:grid; grid-template-columns:repeat(3,1fr); gap:20px}
@media (max-width:860px){ .cards3{grid-template-columns:1fr} }
.small{background:linear-gradient(145deg,#eef2f8,#dbe2ee); border-radius:18px; padding:18px 20px; box-shadow:var(--out-sm)}
.small h4{margin:0 0 6px; font-size:13px; letter-spacing:.4px; text-transform:uppercase; color:var(--accent)}
.small p{margin:0; font-size:12.5px; color:#4e5c6d}
.small code{display:block; margin-top:5px; font-family:ui-monospace,Consolas,monospace; font-size:11.5px; color:#2f3d50;
  white-space:normal; overflow-wrap:anywhere; word-break:break-word}
.docs{display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:16px}
.doclink{display:block; text-decoration:none; color:var(--ink); background:linear-gradient(145deg,#eef2f8,#dbe2ee);
  border-radius:18px; padding:18px 20px; box-shadow:var(--out-sm); transition:transform .15s ease}
.doclink:hover{transform:translateY(-2px)}
.doclink b{display:block; color:var(--accent); font-size:13.5px; margin-bottom:4px}
.doclink span{font-size:11.5px; color:var(--mute)}
.langs{display:flex; flex-wrap:wrap; gap:8px}
.lang{font:600 12px "Inter"; padding:7px 12px; border-radius:12px; background:#e3e8f0; box-shadow:var(--in-sm); color:#3e4c5d; direction:ltr; unicode-bidi:isolate}
.lang b{color:var(--accent); font-family:ui-monospace,Consolas,monospace; margin-left:5px; direction:ltr; unicode-bidi:isolate}
.foot{text-align:center; color:var(--mute); font-size:11.5px; margin-top:8px}
.foot a{color:var(--accent); text-decoration:none}
.rawlinks a{color:var(--accent); text-decoration:none; border-bottom:1px solid rgba(74,125,240,.32)}
.rawlinks a:hover{border-bottom-color:var(--accent)}
.btn, .doclink{transition:transform .15s ease}
.btn:hover{transform:translateY(-1px)}
@media (max-width:640px){
  body{padding:20px 12px 40px}
  .card{padding:18px 16px; border-radius:18px}
  .top{flex-wrap:wrap; gap:10px}
  .tags{margin-left:0; order:3; width:100%; flex-wrap:wrap}
  .hero h2{font-size:22px}
  .hero h2 br{display:none}
  .hero p.lead{font-size:13.5px}
  .stats{gap:10px}
  .stat{padding:12px 13px; border-radius:14px}
  .stat b{font-size:20px}
  .docs{grid-template-columns:1fr 1fr; gap:12px}
  .docs .doclink:last-child{grid-column:1/-1}
  .doclink{padding:14px 15px}
  .btn{padding:10px 14px; font-size:12.5px}
}
</style></head>
<body><div class="app">

  <header class="top">
    <div class="logo">◆</div>
    <div class="brand"><h1>param2-decide</h1><p>typed decisions · Param 2 Embedding</p></div>
    <div class="tags"><span class="tag con">1 model call</span><span class="tag">no LLM</span><span class="tag">no training</span></div>
  </header>

  <section class="card hero">
    <h2>A typed decision model built on Param&nbsp;2 Embedding —<br>no LLM, no training.</h2>
    <p class="lead">Send a state and typed questions — <b>choice</b>, <b>noul</b>, <b>score</b> — and get calibrated
    probabilities for every option, a confidence, and (when the answer is factual) the verbatim span it was
    checked against. One embedding call per decision; everything else is linear algebra.</p>
    <div class="row">
      <a class="btn primary" href="https://param2-decide.mdproject.workers.dev/" target="_blank" rel="noopener">▶ Open the live demo</a>
      <a class="btn" href="/source.zip">⬇ Download source · 305 KB</a>
      <a class="btn" href="/readme">Read the README</a>
      <a class="btn" href="/evaluation">Evaluation</a>
    </div>
  </section>

  <section class="card">
    <span class="lbl">at a glance <small>— held-out · live Param 2 API</small></span>
    <div class="stats">
      <div class="stat"><b>93.3</b><span>BANKING77 skill · Decoice 93.9</span></div>
      <div class="stat"><b>94.6</b><span>CLINC150 skill · Decoice 97.0</span></div>
      <div class="stat g"><b>11</b><span>Indian languages measured</span></div>
      <div class="stat g"><b>58.0</b><span>HoVer skill · was 4.8</span></div>
      <div class="stat"><b>0.863</b><span>SMS-spam F1 · TF-IDF+LR 0.796</span></div>
      <div class="stat"><b>215 ms</b><span>decision latency</span></div>
      <div class="stat"><b>0.02 ms</b><span>repeat-state cache hit</span></div>
      <div class="stat"><b>1.35</b><span>cost per 1k decisions</span></div>
    </div>
  </section>

  <section class="card">
    <span class="lbl">three primitives <small>— what one call returns</small></span>
    <div class="cards3">
      <div class="small"><h4>choice</h4><p>pick one of named options<br><code>{"choice":"refund","confidence":0.55,"probabilities":{…}}</code></p></div>
      <div class="small"><h4>noul</h4><p>is the statement true?<br><code>{"noul":0.71,"confidence":0.71}</code></p></div>
      <div class="small"><h4>score</h4><p>rate on an ordered rubric<br><code>{"score":1.58,"probabilities":{"L0"…"L3"}}</code></p></div>
    </div>
  </section>

  <section class="card">
    <span class="lbl">11 Indian languages <small>— zero-shot, same English descriptions</small></span>
    <div class="langs">
      <span class="lang">English<b>0.820</b></span><span class="lang">हिन्दी<b>0.752</b></span><span class="lang">বাংলা<b>0.725</b></span>
      <span class="lang">ಕನ್ನಡ<b>0.590</b></span><span class="lang">മലയാളം<b>0.613</b></span><span class="lang">தமிழ்<b>0.580</b></span>
      <span class="lang">తెలుగు<b>0.600</b></span><span class="lang">اردو<b>0.590</b></span><span class="lang">मराठी<b>0.813</b></span>
      <span class="lang">ગુજરાતી<b>0.883</b></span><span class="lang">ਪੰਜਾਬੀ<b>0.950</b></span><span class="lang">ଓଡ଼ିଆ<b>0.903</b></span>
      <span class="lang">অসমীয়া<b>0.563</b></span>
    </div>
    <p class="hint" style="margin:12px 0 0">Same English option descriptions work in every language — the Param 2 space is shared. Per-language conformal τ holds accuracy on accepted items at ~90%.</p>
  </section>

  <section class="card">
    <span class="lbl">documentation</span>
    <div class="docs">
      <a class="doclink" href="/readme"><b>README</b><span>what the product does · every model call</span></a>
      <a class="doclink" href="/evaluation"><b>Evaluation</b><span>how well it works · honest limits</span></a>
      <a class="doclink" href="/rules"><b>Rules audit</b><span>compliance with the Embeddathon rules</span></a>
      <a class="doclink" href="/submission"><b>Submission</b><span>the one-page submission text</span></a>
      <a class="doclink" href="https://github.com/null422303/param2-decide" target="_blank" rel="noopener"><b>GitHub ↗</b><span>full source repository · 95 files</span></a>
    </div>
    <p class="hint rawlinks" style="margin:14px 0 0">Raw files for download:
      <a href="/README.md">README.md</a> · <a href="/EVALUATION.md">EVALUATION.md</a> ·
      <a href="/RULES.md">RULES.md</a> · <a href="/source.zip">source.zip</a></p>
  </section>

  <div class="foot">param2-decide · <b>Param 2 Embedding</b> is the only model called ·
    <a href="https://bharatgen.com/events/embeddathon/" target="_blank" rel="noopener">BharatGen Embeddathon 2026</a></div>
</div></body></html>
"""

DOC_CSS = BASE_CSS + """
.tabs{display:flex; gap:10px; flex-wrap:wrap; margin:0 6px 18px}
.tabs a{font:600 12.5px "Inter"; text-decoration:none; color:var(--ink); padding:9px 16px; border-radius:12px;
  background:linear-gradient(145deg,#eef2f8,#d5dce8); box-shadow:var(--out-sm)}
.tabs a:hover{color:var(--accent)}
.tabs a.on{color:#fff; background:linear-gradient(145deg,#5b8cff,#3d6be0)}
.doc{background:linear-gradient(145deg,#eef2f8,#dfe5f0); border-radius:24px; padding:28px 34px; box-shadow:var(--out); min-width:0}
.doc h1{font-size:24px; margin:0 0 16px}
.doc h2{font-size:17px; margin:28px 0 10px; padding-top:10px; border-top:1px solid rgba(160,174,196,.4)}
.doc h3{font-size:14px; margin:20px 0 8px}
.doc p,.doc li{font-size:13.5px; color:#3e4c5d; direction:ltr; unicode-bidi:isolate; overflow-wrap:break-word}
.tw{overflow-x:auto; margin:12px 0; max-width:100%}
.doc table{border-collapse:collapse; width:100%; margin:0; font-size:12.5px; font-variant-numeric:tabular-nums}
.doc th{text-align:left; font-size:10.5px; text-transform:uppercase; letter-spacing:.8px; color:var(--mute);
  padding:8px 10px; border-bottom:1px solid rgba(160,174,196,.65)}
.doc td{padding:7px 10px; border-bottom:1px solid rgba(160,174,196,.3)}
.doc code{font-family:ui-monospace,Consolas,monospace; font-size:12px; background:#e3e8f0; padding:2px 5px; border-radius:5px}
.doc pre{background:#141b29; color:#cfe3ff; border-radius:14px; padding:14px 16px; overflow:auto; box-shadow:var(--in);
  font:12px/1.55 ui-monospace,Consolas,monospace}
.doc pre code{background:none; padding:0; color:inherit}
.doc blockquote{margin:12px 0; padding:8px 16px; border-left:3px solid var(--accent); color:#4e5c6d; background:#e9eef6; border-radius:8px}
.doc a{color:var(--accent); text-decoration:none}
.doc hr{border:none; border-top:1px solid rgba(160,174,196,.4); margin:22px 0}
@media (max-width:640px){
  .doc{padding:20px 16px; border-radius:18px}
  .doc h1{font-size:20px}
  .doc h2{font-size:15.5px}
  .tabs{gap:8px}
  .tabs a{padding:8px 12px; font-size:12px}
}
"""

DOCS = [("README.md", "readme.html", "README"),
        ("EVALUATION.md", "evaluation.html", "Evaluation"),
        ("RULES.md", "rules.html", "Rules audit"),
        ("SUBMISSION.md", "submission.html", "Submission")]

def render_doc(src, title, cur):
    md = MarkdownIt("commonmark").enable("table")
    body = md.render(pathlib.Path(src).read_text(encoding="utf-8"))
    body = body.replace("<table>", '<div class="tw"><table>').replace("</table>", "</table></div>")
    import re as _re
    body = _re.sub(r'<a href="(https?://[^"]+)"', r'<a href="\1" target="_blank" rel="noopener"', body)
    tabs = "".join(f'<a class="{"on" if href==cur else ""}" href="/{href.replace(".html","")}">{name}</a>' for _, href, name in DOCS)
    tabs += '<a href="/">← home</a><a href="https://param2-decide.mdproject.workers.dev/" target="_blank" rel="noopener">live demo ↗</a>'
    canon = "https://param2-decide.pages.dev/" + cur.replace(".html", "")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — param2-decide</title>
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="canonical" href="{canon}">
<style>{DOC_CSS}</style></head>
<body><div class="app">
<header class="top"><div class="logo">◆</div>
  <div class="brand"><h1>param2-decide</h1><p>typed decisions · Param 2 Embedding</p></div></header>
<nav class="tabs">{tabs}</nav>
<article class="doc">{body}</article>
<div class="foot">param2-decide · Param 2 Embedding is the only model called</div>
</div></body></html>"""

FAVICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="16" fill="#e3e8f0"/><path d="M32 13 51 32 32 51 13 32z" fill="#4a7df0"/></svg>"""

def main():
    (SITE / "favicon.svg").write_text(FAVICON, encoding="utf-8")
    (SITE / "index.html").write_text(INDEX.replace("__CSS__", BASE_CSS), encoding="utf-8")
    for src, href, name in DOCS:
        (SITE / href).write_text(render_doc(src, name, href), encoding="utf-8")
        pathlib.Path(SITE / src).write_text(pathlib.Path(src).read_text(encoding="utf-8"), encoding="utf-8")
        print("rendered", href)
    print("site files:", sorted(p.name for p in SITE.iterdir()))

if __name__ == "__main__":
    main()
