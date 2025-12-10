import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Tuple
from ngram_model import NGramModel, normalize_text, tokenize

HOST = "127.0.0.1"
PORT = 8000

MODEL = NGramModel(n=3, laplace_k=1.0)
TOP_K = 5
LAST_LOADED_PATH = ""

INDEX_HTML = """
<!doctype html>
<html lang=\"en\" data-theme=\"light\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Predictive Text Generator</title>
  <link rel=\"preconnect\" href=\"https://fonts.googleapis.com\"> 
  <link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin>
  <link href=\"https://fonts.googleapis.com/css2?family=Montserrat:wght@600;700&family=Roboto:wght@400;500;700&display=swap\" rel=\"stylesheet\">
  <style>
    :root { --bg: #f8fafc; --text: #0f172a; --card-bg: #ffffff; --border: #e2e8f0; --primary: #0b3d91; --accent: #2dd4bf; --muted: #64748b; }
    html[data-theme="dark"] { --bg: #0b1020; --text: #e5e7eb; --card-bg: #0f172a; --border: #1f2937; --primary: #3b82f6; --accent: #14b8a6; --muted: #94a3b8; }
    body { font-family: 'Roboto', system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif; margin: 0; background: var(--bg); color: var(--text); }
    .container { max-width: 1100px; margin: 0 auto; padding: 24px; }
    .topbar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px; }
    .title { font-family: 'Montserrat', sans-serif; font-size: 20px; font-weight: 700; }
    .row { display: flex; gap: 12px; flex-wrap: wrap; }
    .card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 14px; padding: 16px; margin-bottom: 16px; box-shadow: 0 2px 4px rgba(0,0,0,0.06); }
    .card h1 { font-family: 'Montserrat', sans-serif; font-size: 24px; margin: 0 0 6px 0; }
    .card h2 { font-size: 14px; color: var(--muted); margin: 0; }
    .card h3 { margin: 0 0 8px 0; font-size: 16px; }
    label { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 6px; }
    input, textarea { border: 1px solid var(--border); background: transparent; color: var(--text); border-radius: 10px; padding: 10px 12px; }
    input[type=number] { width: 110px; }
    textarea { width: 100%; resize: vertical; }
    button { appearance: none; border: 1px solid var(--border); background: var(--card-bg); color: var(--text); border-radius: 10px; padding: 10px 14px; font-weight: 600; cursor: pointer; transition: background .2s, transform .05s; }
    button:hover { background: rgba(45, 212, 191, 0.08); }
    button:active { transform: scale(0.98); }
    button.primary { background: var(--primary); border-color: var(--primary); color: #fff; }
    button.alt { background: var(--accent); border-color: var(--accent); color: #0b1020; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .pillbox { display: flex; flex-wrap: wrap; gap: 8px; max-height: 180px; overflow-y: auto; }
    .pill { display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; border: 1px solid var(--border); border-radius: 999px; background: var(--card-bg); color: var(--text); cursor: pointer; }
    .pill.active { outline: 2px solid var(--accent); }
    .status { font-size: 12px; color: var(--muted); margin-left: 8px; }
    .footer { font-size: 12px; color: var(--muted); text-align: center; margin-top: 8px; }
    .inputs { display: grid; grid-template-columns: repeat(4, minmax(140px, 1fr)); gap: 12px; }
    .inputs .field { display: flex; flex-direction: column; gap: 6px; }
    .compose { position: relative; }
    .compose-input { width: 100%; }
    .clear-btn { position: absolute; right: 12px; top: 12px; border-radius: 999px; padding: 6px 10px; }
    .toolbar { display: flex; gap: 8px; align-items: center; }
    .info { display:inline-flex; align-items:center; justify-content:center; width:18px; height:18px; border-radius:999px; background: var(--accent); color:#0b1020; font-size:12px; font-weight:700; }
    .has-tip { position: relative; }
    .has-tip:hover::after { content: attr(data-tip); position: absolute; left: 0; top: 120%; background: var(--text); color: var(--bg); padding: 6px 8px; border-radius: 8px; font-size: 12px; white-space: nowrap; }
    .predicting { display:none; align-items:center; gap:8px; font-size:12px; color: var(--muted); }
    .spinner { width:14px; height:14px; border-radius:999px; border:2px solid var(--border); border-top-color: var(--accent); animation: spin .8s linear infinite; }
    @keyframes spin { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
  <div class=\"container\">
    <div class=\"topbar\">
      <div class=\"title\">🧠 Predictive Text Generator</div>
      <div class=\"toolbar\">
        <button id=\"themeBtn\" onclick=\"toggleTheme()\">Toggle Theme</button>
      </div>
    </div>

    <div class=\"card\">
      <h1 style=\"margin:0 0 4px 0\">Predictive Text Generator</h1>
      <h2 style=\"margin:0; font-size:14px; color: var(--muted);\">Smart Autocomplete powered by N-gram NLP</h2>
    </div>

    <details class=\"card\" id=\"settings\">
      <summary style=\"cursor:pointer; font-weight:600;\">Configure Model</summary>
      <div style=\"margin-top:12px\" class=\"inputs\">
        <div class=\"field has-tip\" data-tip=\"N-gram order; model uses 3\">
          <label>N-Gram Value (N)<span class=\"info\">i</span></label>
          <input id=\"n\" type=\"number\" value=\"3\" readonly aria-readonly=\"true\" />
        </div>
        <div class=\"field has-tip\" data-tip=\"Laplace smoothing to avoid zero probabilities\">
          <label>Laplace Smoothing (k)<span class=\"info\">i</span></label>
          <input id=\"k\" type=\"number\" min=\"0\" step=\"0.1\" value=\"1.0\" />
        </div>
        <div class=\"field has-tip\" data-tip=\"Number of suggestions to display\">
          <label>Top-K Suggestions<span class=\"info\">i</span></label>
          <input id=\"topk\" type=\"number\" min=\"1\" max=\"10\" value=\"5\" />
        </div>
        <div class=\"field\" style=\"align-self:end\">
          <button id=\"applyBtn\" class=\"primary\" onclick=\"applyParams()\">Apply Settings</button>
        </div>
      </div>
      <div id=\"status\" class=\"status\"></div>
    </details>

    <div class=\"card\">
      <h3>Corpus</h3>
      <textarea id=\"corpus\" rows=6 placeholder=\"Paste text corpus here...\"></textarea>
      <div style=\"margin-top:8px\" class=\"row\">
        <button id=\"ingestBtn\" class=\"primary\" onclick=\"ingestCorpus()\">Ingest Corpus</button>
        <div id=\"corpusInfo\" class=\"status\"></div>
      </div>
    </div>

    <div class=\"card compose\">
      <h3>Compose</h3>
      <textarea id=\"text\" class=\"compose-input\" rows=\"4\" placeholder=\"Start typing your sentence here...\" oninput=\"debounceUpdate()\" aria-label=\"Type your text\" role=\"textbox\"></textarea>
      <button class=\"clear-btn\" onclick=\"clearInput()\" aria-label=\"Clear input\">×</button>
      <div id=\"predicting\" class=\"predicting\"><div class=\"spinner\"></div><span>Predicting...</span></div>
      <div id=\"suggs\" class=\"pillbox\" style=\"margin-top:8px\" aria-live=\"polite\" aria-label=\"Suggestions\"></div>
      <div id=\"errorBox\" class=\"status\" style=\"color:#b91c1c;\"></div>
    </div>

    <div class=\"card\" id=\"infoPanel\">
      <h3>Information</h3>
      <div class=\"row\">
        <div class=\"field\"><label>Model Status</label><div id=\"modelPath\" class=\"status\"></div></div>
        <div class=\"field\"><label>Corpus Size</label><div id=\"corpusSize\" class=\"status\"></div></div>
        <div class=\"field\"><label>Custom Dictionary</label><div id=\"dictStatus\" class=\"status\"></div></div>
      </div>
      <div style=\"margin-top:8px\" class=\"row\">
        <div class=\"field\">
          <label>Add Custom Word/Phrase</label>
          <input id=\"customWord\" type=\"text\" placeholder=\"e.g., 'machine learning'\" />
        </div>
        <div class=\"field\" style=\"align-self:end\"><button id=\"addCustomBtn\" onclick=\"addCustomWord()\">Add to Dictionary</button></div>
        <div class=\"field\" style=\"align-self:end\"><button id=\"viewDictBtn\" onclick=\"toggleDictView()\">View/Edit Custom Dictionary</button></div>
      </div>
      <div id=\"dictView\" style=\"display:none; margin-top:8px\"></div>
    </div>

    <div class=\"card\">
      <h3>Boosts</h3>
      <div class=\"row\">
        <div class=\"field\">
          <label>Global word</label>
          <input id=\"gword\" type=\"text\" />
        </div>
        <div class=\"field\">
          <label>Value</label>
          <input id=\"gval\" type=\"number\" step=\"0.1\" />
        </div>
        <div class=\"field\" style=\"align-self:end\"><button id=\"gAddBtn\" onclick=\"addGlobalBoost()\">Add</button></div>
      </div>
      <div class=\"row\" style=\"margin-top:8px\">
        <div class=\"field\">
          <label>Context</label>
          <input id=\"ctx\" type=\"text\" />
        </div>
        <div class=\"field\">
          <label>Word</label>
          <input id=\"cword\" type=\"text\" />
        </div>
        <div class=\"field\">
          <label>Value</label>
          <input id=\"cval\" type=\"number\" step=\"0.1\" />
        </div>
        <div class=\"field\" style=\"align-self:end\"><button id=\"cAddBtn\" onclick=\"addContextBoost()\">Add</button></div>
      </div>
    </div>

    <div class=\"card\">
      <h3>Model Persistence</h3>
      <div class=\"row\">
        <div class=\"field\">
          <label>Path</label>
          <input id=\"path\" type=\"text\" value=\"model.json\" />
        </div>
        <div class=\"field\" style=\"align-self:end\"><button id=\"saveBtn\" onclick=\"saveModel()\">Save</button></div>
        <div class=\"field\" style=\"align-self:end\"><button id=\"loadBtn\" onclick=\"loadModel()\">Load</button></div>
      </div>
    </div>

    <div class=\"footer\">Local, zero-dependency web UI</div>
  </div>

  <script>
    let selIdx = -1;
    let lastTokens = 0;
    let updateTimer = null;
    function setLoading(btn, loading){ if(!btn) return; btn.disabled = !!loading; }
    function setTheme(t){ document.documentElement.setAttribute('data-theme', t); localStorage.setItem('theme', t); }
    function toggleTheme(){ const t = localStorage.getItem('theme') === 'dark' ? 'light' : 'dark'; setTheme(t); }
    (function(){ const t = localStorage.getItem('theme') || 'light'; setTheme(t); })();

    function debounceUpdate(){ if(updateTimer) clearTimeout(updateTimer); updateTimer = setTimeout(updateSuggestions, 200); }
    function clearInput(){ const t = document.getElementById('text'); t.value=''; updateSuggestions(); }

    async function applyParams(){
      const btn = document.getElementById('applyBtn'); setLoading(btn, true);
      const n = parseInt(document.getElementById('n').value);
      const k = parseFloat(document.getElementById('k').value);
      const topk = parseInt(document.getElementById('topk').value);
      window.TOPK = topk;
      const resp = await fetch('/params', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({n, laplace_k:k})});
      const j = await resp.json();
      document.getElementById('status').textContent = j.ok ? 'Parameters applied' : 'Failed to apply';
      setLoading(btn, false);
      updateSuggestions();
      refreshStatus();
    }

    async function ingestCorpus(){
      const btn = document.getElementById('ingestBtn'); setLoading(btn, true);
      const text = document.getElementById('corpus').value;
      const resp = await fetch('/ingest', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({text})});
      const j = await resp.json();
      lastTokens = j.tokens || 0;
      document.getElementById('corpusInfo').textContent = j.ok ? ('Tokens: '+lastTokens) : 'Failed to ingest';
      document.getElementById('status').textContent = j.ok ? 'Corpus ingested' : 'Failed to ingest';
      setLoading(btn, false);
      updateSuggestions();
      refreshStatus();
    }

    async function updateSuggestions(){
      const text = document.getElementById('text').value || '';
      const topk = window.TOPK || parseInt(document.getElementById('topk').value);
      const predictBox = document.getElementById('predicting');
      const err = document.getElementById('errorBox');
      err.textContent = '';
      predictBox.style.display = 'flex';
      let j = { suggestions: [] };
      try{
        const resp = await fetch('/suggest?'+new URLSearchParams({text, top_k: topk}).toString());
        j = await resp.json();
      } catch(e){
        err.textContent = 'Error fetching predictions. Please try again.';
      }
      const box = document.getElementById('suggs');
      box.innerHTML = '';
      selIdx = -1;
      if (!j.suggestions || j.suggestions.length === 0){ box.textContent = 'No suggestions'; predictBox.style.display = 'none'; return; }
      j.suggestions.forEach(([w, s], i) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'pill';
        btn.textContent = w+' ('+s.toFixed(3)+')';
        btn.dataset.idx = String(i);
        btn.setAttribute('role','button');
        btn.setAttribute('tabindex','0');
        btn.setAttribute('aria-label','Suggestion '+w);
        btn.onclick = () => { document.getElementById('text').value = (document.getElementById('text').value.trim() + ' ' + w).trim(); updateSuggestions(); };
        btn.onkeydown = (e) => { if (e.key === 'Enter'){ btn.click(); } };
        box.appendChild(btn);
      });
      predictBox.style.display = 'none';
    }

    function moveSelection(delta){
      const pills = Array.from(document.querySelectorAll('#suggs .pill'));
      if (pills.length === 0) return;
      selIdx = Math.max(0, Math.min(pills.length - 1, selIdx + delta));
      pills.forEach(p => p.classList.remove('active'));
      const p = pills[selIdx];
      if (p) p.classList.add('active');
    }

    function acceptSelection(){
      const pills = Array.from(document.querySelectorAll('#suggs .pill'));
      if (selIdx < 0 || selIdx >= pills.length) return;
      const txt = document.getElementById('text');
      const label = pills[selIdx].textContent || '';
      const w = label.split(' ')[0];
      txt.value = (txt.value.trim() + ' ' + w).trim();
      updateSuggestions();
    }

    async function addGlobalBoost(){
      const btn = document.getElementById('gAddBtn'); setLoading(btn, true);
      const word = document.getElementById('gword').value.trim();
      const value = parseFloat(document.getElementById('gval').value);
      const resp = await fetch('/boost', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({word, value})});
      const j = await resp.json();
      document.getElementById('status').textContent = j.ok ? 'Global boost added' : 'Failed to boost';
      setLoading(btn, false);
      updateSuggestions();
      refreshStatus();
    }

    async function addContextBoost(){
      const btn = document.getElementById('cAddBtn'); setLoading(btn, true);
      const context = document.getElementById('ctx').value.trim();
      const word = document.getElementById('cword').value.trim();
      const value = parseFloat(document.getElementById('cval').value);
      const resp = await fetch('/cboost', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({context, word, value})});
      const j = await resp.json();
      document.getElementById('status').textContent = j.ok ? 'Context boost added' : 'Failed to context boost';
      setLoading(btn, false);
      updateSuggestions();
      refreshStatus();
    }

    async function saveModel(){
      const btn = document.getElementById('saveBtn'); setLoading(btn, true);
      const path = document.getElementById('path').value.trim();
      const resp = await fetch('/save', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({path})});
      const j = await resp.json();
      document.getElementById('status').textContent = j.ok ? ('Saved to '+path) : 'Failed to save';
      setLoading(btn, false);
    }

    async function loadModel(){
      const btn = document.getElementById('loadBtn'); setLoading(btn, true);
      const path = document.getElementById('path').value.trim();
      const resp = await fetch('/load', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({path})});
      const j = await resp.json();
      document.getElementById('status').textContent = j.ok ? ('Loaded from '+path) : 'Failed to load';
      setLoading(btn, false);
      updateSuggestions();
      refreshStatus();
    }

    async function addCustomWord(){
      const btn = document.getElementById('addCustomBtn'); setLoading(btn, true);
      const word = document.getElementById('customWord').value.trim();
      if (!word){ setLoading(btn, false); return; }
      const resp = await fetch('/add_custom', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({word})});
      const j = await resp.json();
      document.getElementById('status').textContent = j.ok ? 'Custom word added' : 'Failed to add custom word';
      setLoading(btn, false);
      refreshStatus();
    }

    function toggleDictView(){
      const el = document.getElementById('dictView');
      const showing = el.style.display !== 'none';
      el.style.display = showing ? 'none' : 'block';
      if (!showing){ refreshStatus(true); }
    }

    async function refreshStatus(showDict){
      try{
        const resp = await fetch('/status');
        const j = await resp.json();
        document.getElementById('modelPath').textContent = j.model_path ? ('Model Loaded from: '+j.model_path) : 'Model not loaded';
        document.getElementById('corpusSize').textContent = 'Corpus Tokens: '+(j.corpus_tokens || 0);
        document.getElementById('dictStatus').textContent = 'User Dictionary: '+(j.global_boost_count||0)+' global, '+(j.context_entry_count||0)+' contexts';
        if (showDict){
          const ud = j.user_dict || {};
          const pre = document.getElementById('dictView');
          pre.innerHTML = '';
          const h = document.createElement('div'); h.className='status'; h.textContent='Global boosts:'; pre.appendChild(h);
          const gb = document.createElement('div'); gb.className='pillbox'; pre.appendChild(gb);
          Object.entries(ud.global_boosts || {}).forEach(([w,v])=>{
            const s = document.createElement('span'); s.className='pill'; s.textContent = w+' ('+v+')'; gb.appendChild(s);
          });
          const hc = document.createElement('div'); hc.className='status'; hc.textContent='Context boosts:'; pre.appendChild(hc);
          const cb = document.createElement('div'); cb.className='pillbox'; pre.appendChild(cb);
          Object.entries(ud.context_boosts || {}).forEach(([ctx,map])=>{
            const s = document.createElement('span'); s.className='pill'; s.textContent = ctx; cb.appendChild(s);
          });
        }
      } catch(e){ /* ignore */ }
    }

    window.addEventListener('load', () => {
      applyParams();
      const input = document.getElementById('text');
      input.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowDown'){ e.preventDefault(); moveSelection(1); }
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp'){ e.preventDefault(); moveSelection(-1); }
        else if (e.key === 'Enter'){ e.preventDefault(); acceptSelection(); }
      });
      refreshStatus();
    });
  </script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    def _json(self, obj: dict, code: int = 200):
        data = json.dumps(obj).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _text(self, data: str, code: int = 200):
        self.send_response(code)
        bdata = data.encode('utf-8')
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(bdata)))
        self.end_headers()
        self.wfile.write(bdata)

    def do_GET(self):
        if self.path == '/' or self.path.startswith('/index.html'):
            return self._text(INDEX_HTML)
        if self.path.startswith('/suggest'):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            text = qs.get('text', [''])[0]
            try:
                top_k = int(qs.get('top_k', ['5'])[0])
            except Exception:
                top_k = TOP_K
            tokens = tokenize(normalize_text(text))
            suggestions = MODEL.predict_next_interpolated(tokens, top_k=top_k)
            return self._json({'suggestions': suggestions})
        if self.path.startswith('/status'):
            gb = MODEL.user_dict.get('global_boosts', {})
            cb = MODEL.user_dict.get('context_boosts', {})
            ctx_entry_count = sum(len(v) for v in cb.values()) if isinstance(cb, dict) else 0
            return self._json({
                'model_path': LAST_LOADED_PATH,
                'corpus_tokens': sum(MODEL.unigram_counts.values()),
                'global_boost_count': len(gb) if isinstance(gb, dict) else 0,
                'context_entry_count': ctx_entry_count,
                'user_dict': MODEL.user_dict,
            })
        self.send_error(404, 'Not Found')

    def do_POST(self):
        length = int(self.headers.get('Content-Length', '0'))
        raw = self.rfile.read(length) if length > 0 else b''
        try:
            payload = json.loads(raw.decode('utf-8') or '{}')
        except Exception:
            payload = {}
        if self.path == '/ingest':
            text = payload.get('text', '')
            if not isinstance(text, str) or len(text.strip()) == 0:
                return self._json({'ok': False, 'error': 'empty_text'}, 400)
            MODEL.fit([text])
            return self._json({'ok': True, 'tokens': sum(MODEL.unigram_counts.values())})
        if self.path == '/params':
            n = int(payload.get('n', MODEL.n))
            k = float(payload.get('laplace_k', MODEL.laplace_k))
            MODEL.n = max(2, min(4, n))
            MODEL.laplace_k = max(0.0, k)
            return self._json({'ok': True, 'n': MODEL.n, 'laplace_k': MODEL.laplace_k})
        if self.path == '/boost':
            word = str(payload.get('word', '')).lower()
            try:
                val = float(payload.get('value', 0.0))
            except Exception:
                val = 0.0
            if not word:
                return self._json({'ok': False, 'error': 'word_required'}, 400)
            MODEL.update_user_dict(global_boosts={word: val})
            return self._json({'ok': True})
        if self.path == '/cboost':
            ctx = normalize_text(str(payload.get('context', ''))) or ''
            word = str(payload.get('word', '')).lower()
            try:
                val = float(payload.get('value', 0.0))
            except Exception:
                val = 0.0
            if not ctx or not word:
                return self._json({'ok': False, 'error': 'ctx_and_word_required'}, 400)
            MODEL.update_user_dict(context_boosts={ctx: {word: val}})
            return self._json({'ok': True})
        if self.path == '/save':
            path = payload.get('path', 'model.json')
            try:
                MODEL.save_model(path)
                return self._json({'ok': True, 'path': path})
            except Exception as e:
                return self._json({'ok': False, 'error': str(e)}, 500)
        if self.path == '/load':
            path = payload.get('path', 'model.json')
            try:
                MODEL.load_model(path)
                global LAST_LOADED_PATH
                LAST_LOADED_PATH = path
                return self._json({'ok': True, 'path': path})
            except Exception as e:
                return self._json({'ok': False, 'error': str(e)}, 500)
        if self.path == '/add_custom':
            word = str(payload.get('word', '')).strip().lower()
            if not word:
                return self._json({'ok': False, 'error': 'word_required'}, 400)
            # Store with 0 boost so it's part of user dict/vocab
            MODEL.update_user_dict(global_boosts={word: 0.0})
            return self._json({'ok': True})
        self.send_error(404, 'Not Found')


def run_server() -> Tuple[str, int]:
    server = HTTPServer((HOST, PORT), Handler)
    print(f"Serving on http://{HOST}:{PORT}/")
    server.serve_forever()

if __name__ == '__main__':
    run_server()
