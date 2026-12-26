#!/usr/bin/env bash
# switch-profile.sh PROFILE: load one of the card layouts (profile_switcher.py's dropdown).
#
#   nano-deepseek    Basalt-Mistral-5-Nano (5070 Ti + MSI) as `subagent` + maya-deepseek (3090 + ZOTAC),
#                    pinned  <- the default (2026-12-20)
#   glimmer-deepseek Basalt-Muse-Glimmer-1.5 as `subagent` + maya-deepseek, pinned
#   hy4-deepseek     Basalt-Hy4.1-Flash as `subagent` + maya-deepseek, pinned (2026-12-26)
#   qwen4-glm        Basalt-Qwen4-35B-MXFP8 (5070 Ti + MSI)  + maya-glm (3090 + ZOTAC)
#   fn-glm           Basalt-Q4KXL (Qwen 3.8 Flash-Next)       + maya-glm
#   qwen4-deepseek   Basalt-Qwen4-35B-MXFP8                   + maya-deepseek
#   fn-deepseek      Basalt-Q4KXL                             + maya-deepseek
#   deepseek-max     maya-deepseek-max on all four cards (pinned; see pin.sh)
#
# The entries swap each other out themselves: the two Basalt entries' cmds unload each other
# (free-models.sh), maya-glm and maya-deepseek share the swap group "beside-basalt", and
# maya-deepseek-max's cmd unloads everything and sets the pin. Leaving deepseek-max takes an
# explicit unload and `pin.sh off`, since its group is persistent and the pin stops the others.
# (2026-12-14, replaced the Qwen 3.8 27B profiles, whose models were removed.)
#
# The three pinned layouts (2026-12-20, Jim's call): layout-subagent.py moves `subagent` and `subagent-voice`
# to the layout's subagent and sets the startup preload in config.yaml (llama-swap then reloads it, which
# stops what is loaded), the pin (pin.sh layout) lets only the layout's two models start, and they load.
# The config change is committed and pushed, and sync-models.py updates pi and Codex, in the background.
# The other profiles lift the pin and leave `subagent` where the last layout put it.
set -euo pipefail

ROOT=/home/jim/llama-swap
BASE_URL=${LLAMA_SWAP_URL:-http://127.0.0.1:8033}

case "${1:-}" in
nano-deepseek) MODELS=(Basalt-Mistral-5-Nano maya-deepseek) ;;
glimmer-deepseek) MODELS=(Basalt-Muse-Glimmer-1.5 maya-deepseek) ;;
hy4-deepseek) MODELS=(Basalt-Hy4.1-Flash maya-deepseek) ;;
qwen4-glm) MODELS=(Basalt-Qwen4-35B-MXFP8 maya-glm) ;;
fn-glm) MODELS=(Basalt-Q4KXL maya-glm) ;;
qwen4-deepseek) MODELS=(Basalt-Qwen4-35B-MXFP8 maya-deepseek) ;;
fn-deepseek) MODELS=(Basalt-Q4KXL maya-deepseek) ;;
deepseek-max) MODELS=(maya-deepseek-max) ;;
*)
	echo "Usage: $0 {nano-deepseek|glimmer-deepseek|hy4-deepseek|qwen4-glm|fn-glm|qwen4-deepseek|fn-deepseek|deepseek-max}" >&2
	exit 64
	;;
esac

if [ "${MODELS[0]}" != maya-deepseek-max ]; then
	if curl -s -m 5 "$BASE_URL/running" | grep -q '"model":"maya-deepseek-max"'; then
		echo "Unloading maya-deepseek-max..."
		curl --fail --silent --show-error -m 300 -X POST "$BASE_URL/api/models/unload/maya-deepseek-max" >/dev/null
	fi
fi
# Lift any pin first (a layout's, or Max's): Max's own start refuses while another pin is set.
"$ROOT/pin.sh" off

case "$1" in
nano-deepseek | glimmer-deepseek | hy4-deepseek)
	change=$("$ROOT/layout-subagent.py" "${MODELS[0]}" "${MODELS[@]}")
	if [ "$change" = changed ]; then
		echo "subagent -> ${MODELS[0]}; waiting for llama-swap to reload its config..."
		sleep 10
		for _ in $(seq 60); do curl -s -m 5 -o /dev/null "$BASE_URL/running" && break; sleep 2; done
		(
			cd "$ROOT"
			./sync-models.py >/dev/null 2>&1
			git commit -q -m "layout $1: subagent -> ${MODELS[0]} (switch-profile.sh)" -- config.yaml models.json &&
				git push -q origin main
		) >"$ROOT/profile_switcher.layout.log" 2>&1 &
	fi
	"$ROOT/pin.sh" layout "$1" "${MODELS[@]}"
	;;
esac

# A GET through llama-swap's upstream proxy starts the entry and returns once it is ready.
for m in "${MODELS[@]}"; do
	echo "Loading $m..."
	curl --fail-with-body --silent --show-error -m 900 "$BASE_URL/upstream/$m/v1/models" >/dev/null
done
echo "Active profile: $1"
