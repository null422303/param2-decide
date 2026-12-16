import json, pathlib
bank = pathlib.Path("demo_bank_b64.json").read_text()
JS = r'''
const BANK = __BANK__;
const API = "https://api-3cf4b59f.bharatgen.com/v1/embeddings";

function f32(b64){const s=atob(b64);const u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new Float32Array(u.buffer);}
const VEC = {};
for (const q of Object.keys(BANK)) { VEC[q]={}; for (const o of BANK[q].options) VEC[q][o]=f32(BANK[q].vectors[o]); }

function dot(a,b){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;}
function norm(a){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*a[i];s=Math.sqrt(s)||1;const o=new Float32Array(a.length);for(let i=0;i<a.length;i++)o[i]=a[i]/s;return o;}
function softmax(x,T){const m=Math.max(...x);let s=0;const e=x.map(v=>Math.exp((v-m)/T));for(const v of e)s+=v;return e.map(v=>v/s);}

function decide(state, v){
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

const HTML = `<!doctype html><meta charset=utf-8><title>param2-decide</title>
<style>body{font:15px system-ui;max-width:760px;margin:2rem auto;padding:0 1rem}
textarea{width:100%;padding:.6rem;font:inherit}pre{background:#f4f4f4;padding:1rem}
.b{background:#0a7;color:#fff;border:0;padding:.6rem 1rem;border-radius:6px;cursor:pointer}
.bar{display:inline-block;height:10px;background:#0a7}</style>
<h2>param2-decide — a decision model on Param 2 Embedding</h2>
<p>Type a message. One embedding call; no LLM.</p>
<textarea id=s rows=3>I was charged twice for the same order and I want my money back.</textarea><br>
<button class=b onclick=go()>Decide</button> <button class=b onclick=ex(1)>Hindi</button> <button class=b onclick=ex(2)>Angry</button>
<pre id=r>—</pre>
<script>
const EX={1:"मुझे दो बार पैसे कट गए, रिफंड चाहिए।",2:"This is the third time I am writing, I am absolutely furious!"};
function ex(n){document.getElementById('s').value=EX[n];go();}
async function go(){
 const t0=performance.now();
 const res=await fetch('/api/decide',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({state:document.getElementById('s').value})});
 const j=await res.json(); if(j.error){document.getElementById('r').textContent=j.error;return;}
 let s='';
 for(const [q,a] of Object.entries(j.answers)){
   s+=q+': '; if(a.type==='choice') s+=a.choice+' ('+Math.round(a.confidence*100)+'%)\\n';
   else if(a.type==='noul') s+=(a.noul>=0.5?'yes':'no')+' p(yes)='+a.noul.toFixed(2)+'\\n';
   else s+='level '+a.score.toFixed(2)+'\\n';
   for(const [o,p] of Object.entries(a.probabilities)) s+='  '+o+': '+Math.round(p*100)+'%\\n';
 }
 document.getElementById('r').textContent=s+'\\n'+Math.round(performance.now()-t0)+' ms (incl. embedding API)';
}
</script>`;

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    if (url.pathname === "/") return new Response(HTML, {headers: {"content-type": "text/html; charset=utf-8"}});
    if (url.pathname === "/api/decide" && req.method === "POST") {
      let body; try { body = await req.json(); } catch (e) { return json({error: "bad json"}, 400); }
      const state = String(body.state || "").slice(0, 8000);
      if (!state.trim()) return json({error: "empty state"}, 400);
      const r = await fetch(API, {method: "POST",
        headers: {"Authorization": `Bearer ${env.PARAM_API_KEY}`, "Content-Type": "application/json"},
        body: JSON.stringify({model: "param2-embedding", input: state, dimensions: 512})});
      if (!r.ok) return json({error: "embedding API " + r.status}, 502);
      const d = await r.json();
      const v = norm(new Float32Array(d.data[0].embedding));
      return json({model: "param2-decide", answers: decide(state, v), usage: d.usage});
    }
    return new Response("not found", {status: 404});
  }
};
function json(o, code = 200) { return new Response(JSON.stringify(o), {status: code, headers: {"content-type": "application/json"}}); }
'''
pathlib.Path("cloudflare/worker/wrangler.toml").parent.mkdir(parents=True, exist_ok=True)
