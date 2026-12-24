#!/usr/bin/env python3
"""A/B of maya-deepseek settings through llama-swap, one arm at a time, beside whatever else is loaded.

Usage: bench/ds4_tune.py ARM [ARM...] [--reps 3] [--out results.jsonl] [--tag TEXT]

Each arm restarts the model from the same saved run config, overrides and expert profile, warms up, then runs
llm_bench.py's essay and 30K read plus a coding answer, --reps times. The nonces are fixed, so every arm gets the
same prompts. `round_ms` (decode time / drafting rounds) separates engine speed from how many drafts happened to be
kept. All three files are put back at the end and the model is unloaded; the next request loads it as it was.

Another model working on the other cards slows this one by 8-14%, so each run waits for those cards to go quiet and is
redone (up to 5 times) if they were busy for more than 5% of it; `other_busy` is that share for the run kept.
"""
import argparse, json, pathlib, shutil, statistics as st, subprocess, sys, tempfile, threading, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_bench import TESTS

MODEL, BASE = "maya-deepseek", "http://127.0.0.1:8033"
CONFIG = pathlib.Path.home() / "lab/project-maya/maya-deepseek-1214-maya-s.json"
OVERRIDES = HERE.parent / "maya/maya-deepseek-1214-maya-s.overrides.json"
PROFILE = pathlib.Path("/mnt/data1/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-S/maya-ds4/expert-profile.bin")
OTHER_GPUS = "GPU-d64df8cf-c877-b43d-d9a5-d6b0e38e504a,GPU-57bbb375-a61a-6662-e9c8-447b948f0833"   # the other model's
CCD = [range(0, 6), range(6, 12), range(12, 18), range(18, 24)]   # EPYC 7443: 4 chiplets of 6 cores


def spread(n):
    """n cores, the ones left out taken from the ends of the chiplets in turn."""
    keep = [list(c) for c in CCD]
    for i in range(24 - n):
        keep[i % 4].pop()
    return {"env": {"MAYA_DS4_CPU_LANE_CPUS": ",".join(str(c) for k in keep for c in k)},
            "args": {"--cpu-threads": str(n)}}


ARMS = {
    "base": {},
    "sample": {"env": {"DS4_DSPARK_SAMPLE": "1"}},
    "cost": {"env": {"MAYA_DS4_DRAFT_COST": "1"}},
    "cpu22": spread(22),
    "cpu20": spread(20),
}
TESTS = {**TESTS, "code": dict(
    prompt=("Write a complete Python module, with type hints, docstrings and unit tests, for an asyncio job queue: "
            "priorities, retries with exponential backoff, per-key rate limits, cancellation and graceful shutdown."),
    max_tokens=1536)}


def post(path, body=None, timeout=1800):
    req = urllib.request.Request(BASE + path, json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ask(prompt, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "seed": 42}
    t = json.loads(post("/v1/chat/completions", body))["timings"]
    rounds = t["predicted_n"] - (t.get("draft_n_accepted") or 0)
    return dict(tokens=t["predicted_n"], decode=round(t["predicted_per_second"], 1), prompt_n=t["prompt_n"],
                read=round(t["prompt_per_second"], 1), round_ms=round(t["predicted_ms"] / rounds, 2),
                tok_round=round(t["predicted_n"] / rounds, 2),
                kept=round(t["draft_n_accepted"] / t["draft_n"], 3) if t.get("draft_n") else None)


def others_busy():
    out = subprocess.run(["nvidia-smi", "-i", OTHER_GPUS, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return max(int(x) for x in out.split()) > 5


def ask_alone(prompt, max_tokens, tries=5, patience=900):
    for left in reversed(range(tries)):
        quiet, t0 = 0, time.time()
        while quiet < 8 and time.time() - t0 < patience:
            quiet = 0 if others_busy() else quiet + 1
            time.sleep(1)
        seen, stop = [], threading.Event()

        def watch():
            while not stop.wait(0.5):
                seen.append(others_busy())
        w = threading.Thread(target=watch)
        w.start()
        try:
            res = ask(prompt, max_tokens)
        finally:
            stop.set()
            w.join()
        res["other_busy"] = round(sum(seen) / max(len(seen), 1), 3)
        if res["other_busy"] <= 0.05 or not left:
            return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="names from ARMS; join with + to combine")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=str(HERE / "results/llm-ds4-tune.jsonl"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    for arm in a.arms:
        for part in arm.split("+"):
            if part not in ARMS:
                sys.exit(f"no arm {part}; have {', '.join(ARMS)}")
    keep = pathlib.Path(tempfile.mkdtemp(prefix="ds4_tune-"))
    post(f"/api/models/unload/{MODEL}")
    time.sleep(8)
    for f in (CONFIG, OVERRIDES, PROFILE):
        shutil.copy2(f, keep / f.name)
    try:
        for arm in a.arms:
            post(f"/api/models/unload/{MODEL}")
            time.sleep(8)
            for f in (CONFIG, OVERRIDES, PROFILE):
                shutil.copy2(keep / f.name, f)
            over = json.loads(OVERRIDES.read_text())
            for part in arm.split("+"):
                for k in ("env", "args"):
                    over.setdefault(k, {}).update(ARMS[part].get(k, {}))
            OVERRIDES.write_text(json.dumps(over, indent=2) + "\n")
            t0 = time.time()
            ask("Reply with OK.", 8)
            load = round(time.time() - t0, 1)
            ask("Explain how a sailing boat can travel upwind.", 512)          # warm-up, not counted
            runs = []
            for r in range(a.reps):
                for name, t in TESTS.items():
                    res = dict(arm=arm, tag=a.tag, rep=r, test=name, load_s=load, date=time.strftime("%Y-%m-%d %H:%M"),
                               **ask_alone(f"[run tune-{r}-{name}]\n{t['prompt']}", t["max_tokens"]))
                    runs.append(res)
                    with open(a.out, "a") as f:
                        f.write(json.dumps(res) + "\n")
            for name in TESTS:
                x = [q for q in runs if q["test"] == name]
                print(f"{a.tag} {arm:18} {name:21} decode {[q['decode'] for q in x]} mean "
                      f"{st.mean(q['decode'] for q in x):.1f} | round {st.mean(q['round_ms'] for q in x):.1f} ms, "
                      f"{st.mean(q['tok_round'] for q in x):.2f} tok, kept {st.mean(q['kept'] or 0 for q in x):.2f} | "
                      f"read {st.mean(q['read'] for q in x):.0f} | others busy "
                      f"{max(q['other_busy'] for q in x):.0%}", flush=True)
    finally:
        post(f"/api/models/unload/{MODEL}")
        time.sleep(8)
        for f in (CONFIG, OVERRIDES, PROFILE):
            shutil.copy2(keep / f.name, f)


if __name__ == "__main__":
    main()
