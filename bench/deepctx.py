#!/usr/bin/env python3
"""Deep-context decode test for maya-deepseek-max: prompts of growing depth built from
Maya's source (each one extends the last, so the prompt cache reuses the shared part),
then reads the engine's own 'request N:' line for read and decode speed.
Usage: deepctx.py LABEL DEPTH_K [DEPTH_K ...]   (depths in thousands of tokens)"""
import json, os, re, sys, time, urllib.request

BASE = "http://127.0.0.1:8033"
LOG = os.path.expanduser("~/lab/project-maya/maya-ds4-max.log")
SRC = os.path.expanduser("~/lab/project-maya")
CHARS_PER_TOK = 2.6  # measured on the first request, then corrected

files = []
for root, dirs, names in os.walk(SRC):
    dirs[:] = sorted(d for d in dirs if not d.startswith(("build", ".venv", ".git")))
    for n in sorted(names):
        f = os.path.join(root, n)
        if n.endswith((".cpp", ".hpp", ".cu", ".cuh", ".c", ".h", ".py", ".md")) and os.path.getsize(f) < 400000:
            files.append(os.path.join(root, n))
corpus = []
for f in files:
    try:
        corpus.append(f"\n===== {os.path.relpath(f, SRC)} =====\n" + open(f, errors="replace").read())
    except OSError:
        pass
corpus = "".join(corpus)

QUESTION = ("\n\nAbove is part of an inference engine's source. Without thinking at length, "
            "write a detailed tour of the files above: what each major component does and how they fit together.")

def last_request_line():
    with open(LOG, "rb") as fh:
        fh.seek(max(0, os.path.getsize(LOG) - 400000))
        lines = [l for l in fh.read().decode(errors="replace").splitlines() if re.search(r"serve: request \d+:", l)]
    return lines[-1] if lines else ""

label, depths = sys.argv[1], [int(x) for x in sys.argv[2:]]
cpt = CHARS_PER_TOK
for k in depths:
    target = k * 1000
    text = corpus[: int(target * cpt)]
    if len(text) < int(target * cpt):
        sys.exit(f"corpus too small for {k}K")
    before = last_request_line()
    body = {"model": "maya-deepseek-max", "max_tokens": 1500, "temperature": 0.6,
            "messages": [{"role": "user", "content": text + QUESTION}]}
    t0 = time.time()
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        resp = json.load(r)
    wall = time.time() - t0
    time.sleep(1)
    line = last_request_line()
    pt = resp.get("usage", {}).get("prompt_tokens")
    if pt:
        cpt = len(text) / pt * (1 if True else 1)
    out = {"label": label, "target_k": k, "prompt_tokens": pt,
           "completion_tokens": resp.get("usage", {}).get("completion_tokens"),
           "wall_s": round(wall, 1), "log": line if line != before else "(no new log line)"}
    print(json.dumps(out), flush=True)
