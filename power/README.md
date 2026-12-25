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

Marvin idles at about 175 W. The board has no suspend-to-RAM (only `s2idle`), so the plan is a
full shutdown, with Colin powering it on through the BMC (192.168.1.72, reserved in the router).

**`idle-check.py`: log only, it cannot shut Marvin down.** Every 5 minutes it records when Marvin
had been idle for 60 minutes, and what would have needed it again. Installed on Marvin as a user
timer; it runs from this folder, so edits take effect at once:

```sh
cp idle-check.service idle-check.timer ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now idle-check.timer
./idle-check.py --report      # hours it would have been off, and what ended each spell
```

**`wake-marvin`** runs on Colin: `scp wake-marvin colin:.local/bin/`. It pins the BMC's public
key; to read a new one after a BMC firmware update:

```sh
openssl s_client -connect 192.168.1.72:443 </dev/null 2>/dev/null | openssl x509 -pubkey -noout |
  openssl pkey -pubin -outform der | openssl dgst -sha256 -binary | base64
```

Before real shutdowns: test a power-on from off, move Colin's 03:45 backup (it writes to Marvin's
USB drive), and deal with whatever the report shows using Marvin unattended.
