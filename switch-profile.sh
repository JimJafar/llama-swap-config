#!/usr/bin/env bash
# switch-profile.sh PROFILE: load one of the card layouts (profile_switcher.py's dropdown).
#
#   qwen4-glm        Basalt-Qwen4-35B-MXFP8 (5070 Ti + MSI)  + maya-glm (3090 + ZOTAC)  <- the default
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
set -euo pipefail

ROOT=/home/jim/llama-swap
BASE_URL=${LLAMA_SWAP_URL:-http://127.0.0.1:8033}

case "${1:-}" in
qwen4-glm) MODELS=(Basalt-Qwen4-35B-MXFP8 maya-glm) ;;
fn-glm) MODELS=(Basalt-Q4KXL maya-glm) ;;
qwen4-deepseek) MODELS=(Basalt-Qwen4-35B-MXFP8 maya-deepseek) ;;
fn-deepseek) MODELS=(Basalt-Q4KXL maya-deepseek) ;;
deepseek-max) MODELS=(maya-deepseek-max) ;;
*)
	echo "Usage: $0 {qwen4-glm|fn-glm|qwen4-deepseek|fn-deepseek|deepseek-max}" >&2
	exit 64
	;;
esac

if [ "${MODELS[0]}" != maya-deepseek-max ]; then
	if curl -s -m 5 "$BASE_URL/running" | grep -q '"model":"maya-deepseek-max"'; then
		echo "Unloading maya-deepseek-max..."
		curl --fail --silent --show-error -m 300 -X POST "$BASE_URL/api/models/unload/maya-deepseek-max" >/dev/null
	fi
	"$ROOT/pin.sh" off
fi

# A GET through llama-swap's upstream proxy starts the entry and returns once it is ready.
for m in "${MODELS[@]}"; do
	echo "Loading $m..."
	curl --fail-with-body --silent --show-error -m 900 "$BASE_URL/upstream/$m/v1/models" >/dev/null
done
echo "Active profile: $1"
