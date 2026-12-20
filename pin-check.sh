# pin-check.sh (sourced, 2026-11-24): refuse to start while another model holds the pin.
# See pin.sh. The pinned model's own cmd runs under `pin.sh on`, which sets PIN_OWNER.
# 2026-12-20: a layout pin (pin.sh layout NAME MODEL...) writes "layout:NAME MODEL..." and lets
# the models it names start; each such entry sets LS_MODEL (its own config key) in its env.
if [ -s /home/jim/llama-swap/pinned ]; then
    read -r _pin_name _pin_models < /home/jim/llama-swap/pinned
    if [ "$_pin_name" != "${PIN_OWNER:-}" ]; then
        case " $_pin_models " in
            *" ${LS_MODEL:-<none>} "*) ;;
            *)
                echo "pinned: $(cat /home/jim/llama-swap/pinned) holds the GPUs; not starting." \
                     "Lift the pin with ~/llama-swap/pin.sh off" >&2
                exit 1 ;;
        esac
    fi
fi
