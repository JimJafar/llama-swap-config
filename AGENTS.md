# Agent instructions: llama-swap config

## Always commit and push

Standing order from Jim: every change you make in this directory, and every change Jim accepts
(including one he asked for or approved mid-task), gets committed and pushed to `origin`
(github.com/JimJafar/llama-swap-config) as soon as it's done. Don't ask first, and don't leave work
uncommitted at the end of a task. This directory is outside `~/code`, so unpushed work
exists only on Marvin's disk.

- Commit on `main`, matching the style of the existing commit subjects.
- Commit only files that belong in the repo; check `git status` for stray logs or backups first.
- If a push fails (offline, rejected), say so in your reply rather than leaving it silently unpushed.

## Always run sync-models after a model-list change

Standing order from Jim: whenever an accepted change touches the models clients see (a model added,
removed or renamed in `config.yaml`, an alias moved, a context window, vision or thinking levels
changed, an entry listed or unlisted), run `./sync-models.py` straight away, without asking. It
rebuilds pi's `models.json` and Codex's catalog from `config.yaml` and copies them to every machine
in its `REMOTE_MACHINES` (ssdnodes, guybrush, colin, the Macs). Until it runs, pi and Codex on those
machines don't see the change.

- Run `./sync-models.py --dry-run` first and read the diff. A new model often needs a line in the
  script itself: its Basalt/Strata config in `BASALT_CONFIGS` (or its context is read as 32K), an
  image marker, or a `THINKING_WIRING` spec matching its real reasoning levels.
- Then run it for real, commit `sync-models.py` and `models.json` with the config change, and push.
- Report any machine whose copy failed (asleep, unreachable, key refused) rather than skipping it.

