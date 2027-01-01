# GPU power limits

`gpu-power-limits.sh` sets each GPU's power limit by UUID. Installed copies:

```sh
sudo install -m 755 gpu-power-limits.sh /usr/local/sbin/
sudo install -m 644 gpu-power-limits.service gpu-power-limits.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nvidia-persistenced gpu-power-limits.service gpu-power-limits.timer
```

After editing the script here, re-run the first and last lines. Check with
`journalctl -u gpu-power-limits` or `nvidia-smi --query-gpu=name,power.limit --format=csv`.

Replaced LACT (`lactd`, `/etc/lact/config.yaml`), whose limits were keyed by PCI address and
silently fell back to stock when the EPYC upgrade moved the cards (2026-10-30). The reasons
for each value are in the script.

# Switching Marvin off when idle

Marvin idles at about 175 W. The board has no suspend-to-RAM (only `s2idle`), so it shuts down
fully, and Colin powers it on through the BMC (192.168.1.72, reserved in the router). Power-on to
first model took 142 s on 2026-12-25; `maya-deepseek` about 2.5 minutes more.

**`idle-check.py`** runs every 5 minutes as a user timer and powers off after 60 idle minutes (30 from 2026-12-26 to 2027-01-01).
What counts as activity, and what only holds a shutdown back, is at the top of the script. It
runs from this folder, so edits take effect at once. Install:

```sh
cp idle-check.service idle-check.timer ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now idle-check.timer
sudo install -m 644 50-idle-check-poweroff.rules /etc/polkit-1/rules.d/   # power off without a password
mkdir -p ~/.config/idle-check && touch ~/.config/idle-check/enabled       # real shutdowns on
```

- Keep Marvin on (back to logging only): `rm ~/.config/idle-check/enabled`; `touch` it to resume.
- What each check saw (activity, minutes quiet, anything delaying a shutdown):
  `journalctl --user -u idle-check -o cat -n 40`
- Hours off, and when it was needed again: `./idle-check.py --report`

**`wake-marvin`** runs on Colin: `scp wake-marvin colin:.local/bin/`. It pins the BMC's public
key; to read a new one after a BMC firmware update:

```sh
openssl s_client -connect 192.168.1.72:443 </dev/null 2>/dev/null | openssl x509 -pubkey -noout |
  openssl pkey -pubin -outform der | openssl dgst -sha256 -binary | base64
```

Also using `wake-marvin`: Home Assistant's "Wake Marvin" button (`~/code/alexa-marvin/ha` on
Colin) and Colin's daily backup (`~/code/marvin-backup/colin`).
