"""Build src/cloudflare/worker/worker.js from page.html (custom questions; no preset bank)."""
import json, pathlib, base64

html = pathlib.Path("src/cloudflare/worker/page.html").read_text()
og_b64 = base64.b64encode(pathlib.Path("src/cloudflare/worker/og.png").read_bytes()).decode()

JS = r'''
const API = "https://api-3cf4b59f.bharatgen.com/v1/embeddings";

function dot(a,b){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;}
function norm(a){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*a[i];s=Math.sqrt(s)||1;const o=new Float32Array(a.length);for(let i=0;i<a.length;i++)o[i]=a[i]/s;return o;}
function softmax(x,T){const m=Math.max(...x);let s=0;const e=x.map(v=>Math.exp((v-m)/T));for(const v of e)s+=v;return e.map(v=>v/s);}

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    if (url.pathname === "/") return new Response(HTML, {headers: {"content-type": "text/html; charset=utf-8", "cache-control": "no-store"}});
    if (url.pathname === "/og.png") return new Response(ogBytes(), {headers: {"content-type": "image/png", "cache-control": "public, max-age=86400"}});
    if (url.pathname === "/api/decide" && req.method === "POST") {
      let body; try { body = await req.json(); } catch (e) { return json({error: "bad json"}, 400); }
      const state = String(body.state || "").slice(0, 8000);
      if (!state.trim()) return json({error: "empty state"}, 400);
      if (!body.questions || typeof body.questions !== "object" || Array.isArray(body.questions) || !Object.keys(body.questions).length)
        return json({error: 'questions required: {"state":"…","questions":{"q":{"type":"choice","instructions":"…","criteria":{"a":"…","b":"…"}}}}'}, 400);
      const userKey = String(req.headers.get("x-param-key") || body.apiKey || "").trim().slice(0, 400);
      const key = userKey || String(env.PARAM_API_KEY || "").trim();
      if (!key) return json({error: "no API key — add your own Param 2 key in the page, or send header x-param-key"}, 400);
      return decideCustom(state, body.questions, env, key);
    }
    return new Response("not found", {status: 404});
  }
};

/* caller-supplied questions: any options, any type (same semantics as the Python engine) */
async function decideCustom(state, questions, env, key) {
  const items = [];
  for (const [qid, q] of Object.entries(questions)) {
    const type = q.type || "choice";
    let opts = [];
    if (type === "choice") {
      const c = q.criteria || {};
      if (Array.isArray(c)) { for (const x of c) opts.push({key: String(x), text: String(x)}); }
      else { for (const [k, v] of Object.entries(c)) opts.push({key: k, text: (v && v !== k) ? (k + ": " + v) : String(k)}); }
    } else if (type === "noul") {
      const c = q.criteria || {};
      const st = (c.true && c.true !== true) ? c.true : (q.instructions || "the statement holds");
      const sf = (c.false && c.false !== false) ? c.false : ("it is not the case that " + st);
      opts = [{key: "true", text: "true: " + st}, {key: "false", text: "false: " + sf}];
    } else if (type === "score") {
      let c = q.criteria || [];
      if (!Array.isArray(c) && typeof c === "object") c = Object.entries(c).sort((a, b) => parseFloat(a[0]) - parseFloat(b[0])).map(x => x[1]);
      c.forEach((lv, i) => opts.push({key: String(i), text: "level " + (i + 1) + ": " + lv}));
    }
    if (!opts.length) continue;
    items.push({qid, type, opts});
  }
  if (!items.length) return json({error: "no usable questions"}, 422);
  const texts = [state, ...items.flatMap(it => it.opts.map(o => o.text))];
  const r = await fetch(API, {method: "POST",
    headers: {"Authorization": `Bearer ${key}`, "Content-Type": "application/json"},
    body: JSON.stringify({model: "param2-embedding", input: texts, dimensions: 512})});
  if (!r.ok) return json({error: "embedding API " + r.status + ((r.status === 401 || r.status === 403) ? " — check your Param 2 API key" : "")}, 502);
  const d = await r.json();
  const vecs = d.data.slice().sort((a, b) => a.index - b.index).map(x => norm(new Float32Array(x.embedding)));
  const v = vecs[0]; let k = 1; const answers = {};
  for (const it of items) {
    const sims = it.opts.map(o => dot(v, vecs[k++]));
    const p = softmax(sims, 0.08);
    const probs = {}; it.opts.forEach((o, i) => probs[o.key] = p[i]);
    if (it.type === "choice") {
      const bi = p.indexOf(Math.max(...p));
      answers[it.qid] = {type: "choice", choice: it.opts[bi].key, confidence: p[bi], probabilities: probs};
    } else if (it.type === "noul") {
      answers[it.qid] = {type: "noul", noul: probs["true"] ?? p[0], confidence: Math.max(...p), probabilities: probs};
    } else {
      let e = 0; p.forEach((x, i) => e += i * x);
      answers[it.qid] = {type: "score", score: e, confidence: Math.max(...p), probabilities: probs};
    }
  }
  return json({model: "param2-decide", answers, usage: d.usage});
}
function ogBytes(){const s=atob(OG_B64);const u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return u;}
function json(o, code = 200) { return new Response(JSON.stringify(o), {status: code, headers: {"content-type": "application/json"}}); }
'''

out = "const OG_B64 = " + json.dumps(og_b64) + ";\nconst HTML = " + json.dumps(html) + ";\n" + JS
pathlib.Path("src/cloudflare/worker/worker.js").write_text(out)
print("worker.js bytes:", len(out))
