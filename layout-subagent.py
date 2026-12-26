#!/usr/bin/env python3
"""layout-subagent.py HOLDER MODEL... : point `subagent` at one model and set the startup preload.

Run by switch-profile.sh for the pinned layouts (2026-12-20). In config.yaml, every entry whose
aliases line ends with `# layout: subagent` loses `subagent`, and HOLDER gets it first in its list.
Each such entry has a marked block (`# layout: subagent-voice >>>` ... `# <<< layout: subagent-voice`)
under its filters: HOLDER's gets the `subagent-voice` setParamsByID (Home Assistant's voice alias,
reasoning_effort none), the others are emptied. The marked preload block becomes MODEL... .
Prints "unchanged" and writes nothing when the file already matches; otherwise writes it (llama-swap
then reloads its config) and prints "changed".
"""
import re
import sys
from pathlib import Path

CONFIG = Path("/home/jim/llama-swap/config.yaml")
VOICE = ['      setParamsByID:',
         '        # Home Assistant\'s voice alias (moves with `subagent`): reasoning_effort none, which',
         '        # Glimmer and Nano run as low (they can\'t switch thinking off) and Hy4.1 as off.',
         '        "subagent-voice":',
         '          reasoning_effort: none']


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    holder, preload = sys.argv[1], sys.argv[2:]
    lines = CONFIG.read_text().split("\n")
    out, entry, skipping, seen = [], None, False, set()
    for line in lines:
        m = re.match(r"^  ([A-Za-z0-9._-]+):\s*$", line)
        if m:
            entry = m.group(1)
        if skipping:
            if line.strip() in ("# <<< layout: subagent-voice", "# <<< layout: preload"):
                skipping = False
                out.append(line)
            continue
        a = re.match(r"^(    aliases: \[)(.*)(\]  # layout: subagent)$", line)
        if a:
            names = [n.strip() for n in a.group(2).split(",") if n.strip() and n.strip() != "subagent"]
            if entry == holder:
                names.insert(0, "subagent")
                seen.add(entry)
            out.append(a.group(1) + ", ".join(names) + a.group(3))
            continue
        if line.strip() == "# layout: subagent-voice >>>":
            out.append(line)
            if entry == holder:
                out.extend(VOICE)
            skipping = True
            continue
        if line.strip() == "# layout: preload >>>":
            out.append(line)
            out.extend("      - " + m for m in preload)
            skipping = True
            continue
        out.append(line)
    if holder not in seen:
        print(f"{holder} has no `# layout: subagent` aliases line in {CONFIG}", file=sys.stderr)
        return 1
    new = "\n".join(out)
    if new == CONFIG.read_text():
        print("unchanged")
        return 0
    CONFIG.write_text(new)
    print("changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
