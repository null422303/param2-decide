"""Build cloudflare/worker/worker.js from page.html + demo_bank_b64.json."""
import json, pathlib

bank = pathlib.Path("demo_bank_b64.json").read_text()
html = pathlib.Path("cloudflare/worker/page.html").read_text()

JS = r'''
const API = "https://api-3cf4b59f.bharatgen.com/v1/embeddings";

function f32(b64){const s=atob(b64);const u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new Float32Array(u.buffer);}
const VEC = {};
for (const q of Object.keys(BANK)) { VEC[q]={}; for (const o of BANK[q].options) VEC[q][o]=f32(BANK[q].vectors[o]); }

function dot(a,b){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;}
function norm(a){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*a[i];s=Math.sqrt(s)||1;const o=new Float32Array(a.length);for(let i=0;i<a.length;i++)o[i]=a[i]/s;return o;}
function softmax(x,T){const m=Math.max(...x);let s=0;const e=x.map(v=>Math.exp((v-m)/T));for(const v of e)s+=v;return e.map(v=>v/s);}

function decide(v){
  const out={};
  for (const q of Object.keys(BANK)) {
    const b=BANK[q]; const sims=b.options.map(o=>dot(v,VEC[q][o]));
    const p=softmax(sims,0.08);
    const probs={}; b.options.forEach((o,i)=>probs[o]=p[i]);
    if (b.type==="choice"){const i=p.indexOf(Math.max(...p));out[q]={type:"choice",choice:b.options[i],confidence:p[i],probabilities:probs};}
    else if (b.type==="noul"){out[q]={type:"noul",noul:probs["true"]??p[1],confidence:Math.max(...p),probabilities:probs};}
    else {let e=0;p.forEach((x,i)=>e+=i*x);out[q]={type:"score",score:e,confidence:Math.max(...p),probabilities:probs};}
  }
  return out;
}

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    if (url.pathname === "/") return new Response(HTML, {headers: {"content-type": "text/html; charset=utf-8", "cache-control": "no-store"}});
    if (url.pathname === "/api/decide" && req.method === "POST") {
      let body; try { body = await req.json(); } catch (e) { return json({error: "bad json"}, 400); }
      const state = String(body.state || "").slice(0, 8000);
      if (!state.trim()) return json({error: "empty state"}, 400);
      // caller-supplied questions: arbitrary options, embedded on the fly
      if (body.questions && typeof body.questions === "object" && Object.keys(body.questions).length) {
        return decideCustom(state, body.questions, env);
      }
      const r = await fetch(API, {method: "POST",
        headers: {"Authorization": `Bearer ${env.PARAM_API_KEY}`, "Content-Type": "application/json"},
        body: JSON.stringify({model: "param2-embedding", input: state, dimensions: 512})});
      if (!r.ok) return json({error: "embedding API " + r.status}, 502);
      const d = await r.json();
      const v = norm(new Float32Array(d.data[0].embedding));
      return json({model: "param2-decide", answers: decide(v), usage: d.usage});
    }
    return new Response("not found", {status: 404});
  }
};

/* caller-supplied questions: any options, any type (same semantics as the Python engine) */
async function decideCustom(state, questions, env) {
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
    headers: {"Authorization": `Bearer ${env.PARAM_API_KEY}`, "Content-Type": "application/json"},
    body: JSON.stringify({model: "param2-embedding", input: texts, dimensions: 512})});
  if (!r.ok) return json({error: "embedding API " + r.status}, 502);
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
function json(o, code = 200) { return new Response(JSON.stringify(o), {status: code, headers: {"content-type": "application/json"}}); }
'''

out = "const BANK = " + bank + ";\nconst HTML = " + json.dumps(html) + ";\n" + JS
pathlib.Path("cloudflare/worker/worker.js").write_text(out)
print("worker.js bytes:", len(out))
