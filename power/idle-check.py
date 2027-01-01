#!/usr/bin/env python3
"""Switch Marvin off after 60 idle minutes, and log when and what it was needed for again.

It powers off only while ~/.config/idle-check/enabled exists; without that file it just logs
"would shut down now". Run every 5 minutes by idle-check.timer (user unit). Colin powers
Marvin back on (wake-marvin). `idle-check.py --report` sums up the log.

Activity restarts the idle count: a POST to llama-swap, a busy GPU or CPU, typing in a
terminal, a Claude / Codex / Pi transcript being written. A session that is merely open does
not count (one Claude session is always open in tmux).
Blockers only hold a shutdown back: backups, prune, package updates, big downloads. Marvin's
backup runs hourly, so counting it as activity would mean never being idle for 60 minutes.
Not seen: Samba clients and ClipCascade.
"""
import collections, datetime, glob, json, os, re, subprocess, sys, time

IDLE_MIN = int(os.environ.get("IDLE_MIN", "60"))
HOME = os.path.expanduser("~")
STATE_DIR = f"{HOME}/.local/state/idle-check"
ENABLED = f"{HOME}/.config/idle-check/enabled"
STATE, LOG = f"{STATE_DIR}/state.json", f"{STATE_DIR}/events.jsonl"
SWAP_LOG = f"{HOME}/.pm2/logs/llama-swap-out.log"
TRANSCRIPTS = [f"{HOME}/.claude/projects", f"{HOME}/.codex/sessions", f"{HOME}/.pi/agent/sessions"]
UNITS = ["marvin-backup.service", "restic-prune.service"]
PROGRAMS = ["restic", "pacman", "makepkg", "aria2c", "curl", "wget", "rsync"]
GPU_BUSY_PCT, CPU_BUSY_CORES = 10, 2.0


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout


def requests_since(state):
    """New POST lines in llama-swap's log (its lines carry no time), as 'ip client' counts."""
    st = os.stat(SWAP_LOG)
    pos = state.get("log_pos", st.st_size)
    if state.get("log_inode", st.st_ino) != st.st_ino or pos > st.st_size:
        pos = 0  # rotated or truncated
    seen = collections.Counter()
    with open(SWAP_LOG, "rb") as f:
        f.seek(pos)
        for raw in f:
            if not raw.endswith(b"\n"):
                break
            pos += len(raw)
            m = re.search(r'Request (\S+) "POST (\S+)[^"]*" \d+ \d+ "([^" ]*)', raw.decode(errors="replace"))
            if m:
                seen[f"{m[1]} {m[3] or '?'} {m[2]}"] += 1
    state["log_pos"], state["log_inode"] = pos, st.st_ino
    return seen


def cpu_times():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    return sum(v), v[3] + v[4]


def process_times():
    """{pid: (CPU seconds used, name)}"""
    times = {}
    for path in glob.glob("/proc/[0-9]*/stat"):
        try:
            stat = open(path).read()
        except OSError:
            continue  # ended meanwhile
        name, rest = stat[stat.index("(") + 1:stat.rindex(")")], stat[stat.rindex(")") + 2:].split()
        times[path.split("/")[2]] = ((int(rest[11]) + int(rest[12])) / os.sysconf("SC_CLK_TCK"), name)
    return times


def busy(samples=5):
    """Highest GPU utilisation, mean busy cores and the busiest program, over about five seconds."""
    start, before = time.monotonic(), process_times()
    total, idle = cpu_times()
    gpu = 0
    for _ in range(samples):
        out = run("nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits")
        gpu = max([gpu] + [int(x) for x in out.split() if x.isdigit()])
        time.sleep(1)
    t2, i2 = cpu_times()
    took = time.monotonic() - start
    used, name, pid = max(((t - before.get(pid, (0,))[0]) / took, name, pid)
                          for pid, (t, name) in process_times().items())
    return gpu, (1 - (i2 - idle) / max(1, t2 - total)) * os.cpu_count(), f"{name} pid {pid} {used:.1f}"


def newest_transcript():
    best = (0, "")
    for root in TRANSCRIPTS:
        for d, _, files in os.walk(root):
            for f in files:
                if f.endswith(".jsonl"):
                    try:
                        best = max(best, (os.stat(f"{d}/{f}").st_mtime, f"{root.split('/')[3]} {os.path.basename(d)}"))
                    except FileNotFoundError:
                        pass
    return best


def blockers():
    found = [u for u in UNITS if run("systemctl", "is-active", u).strip() in ("active", "activating")]
    found += [p for p in PROGRAMS if run("pgrep", "-x", p).strip()]
    # Colin's backup: an established connection (state 01) to port 8000 in the container
    tcp = run("docker", "exec", "restic-rest-server", "cat", "/proc/net/tcp", "/proc/net/tcp6")
    if any(len(c) > 3 and c[1].endswith(":1F40") and c[3] == "01" for c in map(str.split, tcp.splitlines())):
        found.append("Colin's backup")
    return found


def log(event, **data):
    rec = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "event": event, **data}
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(event, json.dumps(data), flush=True)


def save(state):
    with open(STATE + ".tmp", "w") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(STATE + ".tmp", STATE)


def power_off():
    """Allowed without a password by 50-idle-check-poweroff.rules (polkit)."""
    return subprocess.run(["systemctl", "--no-ask-password", "poweroff"], capture_output=True, text=True)


def check():
    os.makedirs(STATE_DIR, exist_ok=True)
    now = time.time()
    try:
        state = json.load(open(STATE))
    except (FileNotFoundError, ValueError):
        state = {"last_active": now, "off_since": None}
        log("started", idle_minutes=IDLE_MIN)
    prev = state.get("last_check", now)
    why, last = [], state["last_active"]

    reqs = requests_since(state)
    if reqs:
        why += [f"{n}x {who}" for who, n in reqs.most_common(5)]
        last = now
    for tty in glob.glob("/dev/pts/[0-9]*"):
        typed = os.stat(tty).st_atime
        if typed > max(prev, last):
            why.append(f"typing in {tty}")
        last = max(last, min(typed, now))
    wrote, agent = newest_transcript()
    if wrote > prev:
        why.append(f"agent {agent}")
    last = max(last, min(wrote, now))
    held = blockers()
    if not held:  # a running backup uses the CPU itself
        gpu, cores, top = busy()
        if gpu >= GPU_BUSY_PCT:
            why.append(f"GPU {gpu}%")
            last = now
        if cores >= CPU_BUSY_CORES:
            why.append(f"CPU {cores:.1f} cores, most by {top}")
            last = now
    boot = now - float(open("/proc/uptime").read().split()[0])
    if boot > prev:
        why.append("booted")
        last = max(last, boot)

    print(f"active: {'; '.join(why)}" if why else f"quiet for {(now - last) / 60:.0f} min", flush=True)

    if state["off_since"] and last > state["off_since"]:
        log("back on" if state.get("real") else "would be needed",
            off_hours=round((last - state["off_since"]) / 3600, 2), why=why)
        state["off_since"], state["real"] = None, False
    state.update(last_active=last, last_check=now)
    live = os.path.exists(ENABLED)
    if live and state["off_since"] and not state.get("real"):
        state["off_since"] = None  # switched to real shutdowns during a dry-run spell
    if not state["off_since"] and now - last >= IDLE_MIN * 60:
        if held:
            print("idle, held back by", ", ".join(held), flush=True)
        elif live:
            save({**state, "off_since": now, "real": True})
            done = power_off()
            if done.returncode:
                save(state)
                sys.exit(f"power-off refused: {done.stderr.strip()}")
            log("shutting down", idle_minutes=round((now - last) / 60))
            return
        else:
            log("would shut down now", idle_minutes=round((now - last) / 60))
            state["off_since"] = now
    save(state)


def report():
    recs = [json.loads(l) for l in open(LOG)]
    state = json.load(open(STATE))
    days = (time.time() - datetime.datetime.fromisoformat(recs[0]["time"]).timestamp()) / 86400
    ends = [r for r in recs if r["event"] in ("would be needed", "back on")]
    off = sum(r["off_hours"] for r in ends)
    if state["off_since"]:
        off += (time.time() - state["off_since"]) / 3600
    per_day = off / max(days, 1e-9)
    print(f"{days:.1f} days logged; off {off:.1f} h ({per_day:.1f} h a day); needed again {len(ends)} times")
    print(f"at 175 W idle: {per_day * 0.175 * 365:.0f} kWh a year, before the few watts it uses while off")
    for r in ends:
        print(f"  {r['time'][:16]}  after {r['off_hours']:5.2f} h: {'; '.join(r['why']) or 'unknown'}")


if __name__ == "__main__":
    report() if "--report" in sys.argv else check()
