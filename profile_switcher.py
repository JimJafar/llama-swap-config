#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, subprocess, threading, urllib.request

ROOT = Path(__file__).parent
SCRIPT = ROOT / "switch-profile.sh"
# Profile -> the GPU models it leaves loaded (keep in step with switch-profile.sh).
PROFILES = {
    # 2026-12-20: the pinned layouts; `subagent` moves with them (switch-profile.sh).
    'nano-deepseek': ['Basalt-Mistral-5-Nano', 'maya-deepseek'],
    'glimmer-deepseek': ['Basalt-Muse-Glimmer-1.5', 'maya-deepseek'],
    'hy4-deepseek': ['Basalt-Hy4.1-Flash', 'maya-deepseek'],
    'qwen4-glm': ['Basalt-Qwen4-35B-MXFP8', 'maya-glm'],
    'fn-glm': ['Basalt-Q4KXL', 'maya-glm'],
    'qwen4-deepseek': ['Basalt-Qwen4-35B-MXFP8', 'maya-deepseek'],
    'fn-deepseek': ['Basalt-Q4KXL', 'maya-deepseek'],
    'deepseek-max': ['maya-deepseek-max'],
}
LOCK = threading.Lock()
PAGE = '''<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%20100%20100'%3E%3Ctext%20y='.9em'%20font-size='90'%3E🔌%3C/text%3E%3C/svg%3E"><title>llama-swap profiles</title><style>html,body{height:100%;margin:0;overflow:hidden;font:16px system-ui;background:#101416;color:#eef2f6}header{height:56px;display:flex;gap:12px;align-items:center;padding:0 18px;background:#182129}label{font-weight:600}select,button{font:inherit;padding:6px 10px}#status{color:#b8c6d1}iframe{display:block;width:100%;height:calc(100vh - 56px);border:0;background:white}</style></head><body><header><label for="profile">Profile</label><select id="profile"><option value="nano-deepseek">Mistral 5 Nano (subagent) + DeepSeek, pinned</option><option value="glimmer-deepseek">Muse Glimmer 1.5 (subagent) + DeepSeek, pinned</option><option value="hy4-deepseek">Hy4.1 Flash (subagent) + DeepSeek, pinned</option><option value="qwen4-glm">Qwen4 35B + GLM</option><option value="fn-glm">Qwen 3.8 Flash-Next + GLM</option><option value="qwen4-deepseek">Qwen4 35B + DeepSeek</option><option value="fn-deepseek">Qwen 3.8 Flash-Next + DeepSeek</option><option value="deepseek-max">DeepSeek Max (all four cards)</option></select><button id="switch">Switch</button><span id="status" role="status"></span></header><iframe title="llama-swap" src="https://marvin.akita-betelgeuse.ts.net:8033/"></iframe><script>const s=document.querySelector('#status'),p=document.querySelector('#profile');fetch('/current').then(r=>r.json()).then(x=>{if(x.profile){p.value=x.profile;s.textContent='Active: '+p.selectedOptions[0].text+(x.pinned?' [pin: '+x.pinned+']':'')}else s.textContent='Loaded: '+(x.running.join(', ')||'nothing')}).catch(()=>{});document.querySelector('#switch').onclick=async()=>{s.textContent='Switching; this can take several minutes…';try{const r=await fetch('/switch',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({profile:p.value})});const x=await r.json();if(!r.ok)throw Error(x.error);s.textContent='Active: '+p.selectedOptions[0].text}catch(e){s.textContent='Switch failed: '+e.message}};</script></body></html>'''
class App(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/current':
            try:
                with urllib.request.urlopen('http://127.0.0.1:8033/running', timeout=5) as r:
                    running=sorted(m['model'] for m in json.load(r)['running'])
            except Exception: running=[]
            gpu={m for m in running if m.startswith(('Basalt-','maya-'))}
            profile=next((k for k,v in PROFILES.items() if set(v)==gpu), None)
            try: pinned=(ROOT/'pinned').read_text().strip()
            except OSError: pinned=''
            body=json.dumps({'profile':profile,'running':running,'pinned':pinned}).encode()
            self.send_response(200); self.send_header('content-type','application/json'); self.send_header('content-length',str(len(body))); self.end_headers(); self.wfile.write(body); return
        if self.path != '/': self.send_error(404); return
        self.send_response(200); self.send_header('content-type','text/html; charset=utf-8'); self.end_headers(); self.wfile.write(PAGE.encode())
    def do_POST(self):
        if self.path != '/switch': self.send_error(404); return
        try:
            profile=json.loads(self.rfile.read(int(self.headers.get('content-length', '0'))))['profile']
            if profile not in PROFILES: raise ValueError('invalid profile')
            if not LOCK.acquire(blocking=False): raise RuntimeError('a switch is already running')
            try:
                r=subprocess.run([str(SCRIPT), profile],capture_output=True,text=True,timeout=1900)
                if r.returncode: raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else f'exit {r.returncode}')
            finally: LOCK.release()
            payload={'profile':profile}
            code=200
        except Exception as e: payload={'error':str(e)}; code=500
        body=json.dumps(payload).encode(); self.send_response(code); self.send_header('content-type','application/json'); self.send_header('content-length',str(len(body))); self.end_headers(); self.wfile.write(body)
if __name__ == '__main__': ThreadingHTTPServer(('127.0.0.1',8041),App).serve_forever()
