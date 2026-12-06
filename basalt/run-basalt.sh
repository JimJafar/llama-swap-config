#!/bin/sh
# Basalt (Qwen3.8-Flash-Next) under llama-swap:  run-basalt.sh PORT CONFIG GPU-UUID
#
# The card is named by UUID (nvidia-smi numbering changes whenever a card is added or
# pulled): CUDA_VISIBLE_DEVICES makes it the only card the process sees, and the config's
# "gpu": "0" is that card. Basalt is in ~/lab/basalt (built from github.com/jesdga95/basalt),
# with its own .venv; the config's --port is overridden by llama-swap's. BASALT_DIR picks another
# build (2026-12-04..06: ~/lab/basalt-next for Qwen4-35B-A3B; since Basalt 0.7.0 every Basalt entry
# runs from ~/lab/basalt and none sets it).
. /home/jim/llama-swap/pin-check.sh   # 2026-11-24: refuse while another model holds the pin (pin.sh)
PORT="${1:?usage: run-basalt.sh PORT CONFIG GPU-UUID}"
CONFIG="${2:?usage: run-basalt.sh PORT CONFIG GPU-UUID}"
UUID="${3:?usage: run-basalt.sh PORT CONFIG GPU-UUID}"
export CUDA_VISIBLE_DEVICES="$UUID"
# On a config reload llama-swap starts this before the previous Basalt has exited and freed
# the card; wait (up to 60 s) for it. The [b] pattern can't match this script itself.
i=0
# 2026-12-06: also the engine ('bin/basalt --serve') and the server ('serve.server'), which outlive the
# wrapper; only 'bin/basalt serve' was matched, so a reload started on cards still held (exit at load).
while pgrep -f '[b]in/basalt serve|[b]in/basalt --serve|[s]erve\.server --engine-bin' >/dev/null && [ $i -lt 60 ]; do sleep 1; i=$((i + 1)); done
cd "${BASALT_DIR:-$HOME/lab/basalt}" || exit 1
exec bin/basalt serve --config "$CONFIG" --port "$PORT"
