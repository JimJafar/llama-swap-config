# Marvin's drives

What is in Marvin (Supermicro H12SSL-NT, BIOS 3.6, EPYC 7443, 251 GB RAM), how each drive is connected,
what was measured, and the SlimSAS adapter fault found on 2026-12-17/18. Written so the work isn't lost to a
context reset.

## Current state (2026-12-18)

| Drive | Serial | Slot | Link | Holds |
|---|---|---|---|---|
| WD_BLACK SN7100 1 TB (Western Digital, fw 7615M0WD) | 25473U807053 | board M.2 | PCIe 4.0 x4 | the OS: btrfs `/`, `/home`, `/boot` |
| ADATA XPG SX8200 Pro 2 TB (`ADATA SX8200PNP`, fw SS0411BB) | 2J4320057483 | board M.2 | PCIe 3.0 x4 (its maximum) | xfs, label `adata`, UUID `379d4ef3-5e00-4575-a8b5-a1b4ed8a12af`: a full copy of the KIOXIA (models, games, SteamLibrary, ACE-Step-1.5) |
| KIOXIA EXCERIA BASIC 1 TB (fw A1RA0104) | YFTPSKVFZ2W0 | SlimSAS adapter (faulty) | PCIe 4.0 x4 | xfs, label `kioxia`, UUID `7431057a-d46f-4a85-a0d4-22cf10425705`: the original `/mnt/data`; **off**, waiting for a working adapter |
| Samsung Portable SSD T3 250 GB | S2WBNP0HC01278R | USB | | btrfs `BACKUP`, `/mnt/t3-backup` |

**Since 2026-12-18 the ADATA is mounted at `/mnt/data`** instead of the KIOXIA (fstab: the KIOXIA's line
commented out, the ADATA's moved from `/mnt/data2` to `/mnt/data`; `/mnt/data2` removed). Its layout is
identical, so llama-swap, Maya, ComfyUI and everything else keep their paths; `rsync -a` kept every file's
timestamp to the nanosecond, so Maya's pack (`maya-ds4/sources.json`: size + `mtime_ns`) still matches.
Checked: h2o-lightning-4b and `subagent` (Basalt-Qwen4-35B-MXFP8) load and answer from it.

Linux renumbers the NVMe drives (`nvme0`-`nvme2`) differently on most boots: refer to them by serial or by
`/dev/disk/by-id/nvme-<model>_<serial>`, never by `nvmeN`.

## Settings made for the ADATA

- `/etc/udev/rules.d/90-adata-no-apst.rules` turns its power saving (APST) off at every boot:
  `ACTION=="add", SUBSYSTEM=="nvme", ATTR{model}=="ADATA SX8200PNP*", ATTR{power/pm_qos_latency_tolerance_us}="0"`.
  Added while chasing the fault; it turned out not to be the cause (the adapter was). Harmless (a few watts at
  idle); remove it if wanted. Note `udevadm trigger` replays "change", not "add": after installing it, either
  reboot or write the sysfs value directly.
- The kernel already applies `no_deepest_ps` and `ignore_dev_subnqn` quirks to this drive (PCI 1cc1:8201).
- It has its own DRAM (no host memory buffer). The KIOXIA and WD are DRAM-less and use 64 / 32 MB of host memory.
- **Heat:** after 18 minutes of solid writing it reached 68-69 C (warning point 75 C, critical 80 C). Normal use
  (model loads, Engram reads) stays far below that, but a heatsink or airflow over that M.2 slot is worth adding.
- SMART on arrival (2026-12-17): health passed, 3 % used, 100 % spare, 5,746 power-on hours, 2,129 power
  cycles, 29.1 TB written, 44.5 TB read, 63 unsafe shutdowns, 0 media errors. Sold as new but clearly used;
  the return request for that was cancelled once the adapter turned out to be the fault.

## Measurements

fio, O_DIRECT, Maya not running. Random = 4 KB reads from 64 threads (psync), the pattern Maya's Engram reader
uses; sequential = 1 MB reads at queue depth 32.

| Drive | Sequential read | Sequential write | Random 4 KB read |
|---|---|---|---|
| KIOXIA (board slot, PCIe 4.0) | 5.6 GB/s | | 185,000 IOPS (0.76 GB/s, mean 345 us), on the real Engram file |
| ADATA (board slot, PCIe 3.0) | 3.2-3.5 GB/s | 3.26 GB/s, falling to ~0.45-0.5 GB/s once its write cache fills (after ~300 GB) | ~360,000 IOPS on written data (409,000 on unwritten blocks, which is flattering) |

**Is PCIe 3.0 fast enough for DeepSeek's Engram tables?** Yes. The two tables (layers 1 and 14, 80.6 GB each, in
Maya-S shards 5 and 6) stay on disk and are read as needed: about 35 rows a token beyond Maya's row cache, each a
random 4 KB read. Generation (~60 tok/s) needs ~2,100 reads/s (~1 % of either drive); prefill (~2,000 tok/s)
~70,000 reads/s uncached (~40 % of the KIOXIA, ~20 % of the ADATA). Random reads are limited by the drive, never
by the link: 185,000-360,000 reads/s is 0.76-1.5 GB/s against ~3.9 GB/s for PCIe 3.0 x4. Model loads are
sequential, so they take longer on PCIe 3.0 (~3.3 vs ~5.6 GB/s).

PCIe x4 bandwidth for reference: 4.0 ~7.9 GB/s, 3.0 ~3.9 GB/s, 2.0 ~2.0 GB/s (8b/10b encoding).

## The SlimSAS adapter fault (2026-12-17/18)

A two-socket SlimSAS-to-M.2 NVMe adapter (SATA power, its own cable) on the board's SlimSAS port. The port had
to be switched from SATA to NVMe mode in the BIOS first; until then the drive did not appear and the board's two
AHCI controllers (16 SATA ports) all showed "link down". Bifurcation was correct (every drive trained at x4).

**Symptom:** under full-speed load the drive on the adapter stops answering: `I/O tag ... timeout, aborting`,
then `reset controller`, then `Device not ready; aborting reset, CSTS=0x1` (ADATA) or `controller is down; will
reset: CSTS=0x3` and `Disabling device after reset failure: -19` (KIOXIA, which Linux then drops: state `dead`,
and XFS shuts the filesystem down). Only a full power-off recovers the drive. XFS replayed its journal cleanly
each time.

| Test (soak script: big write, read it back, random reads, mixed, rewrites, idle gaps 0.5-45 s) | Result |
|---|---|
| ADATA on adapter, full power | hung on reads after a 24 GB write (~1 min) |
| ADATA on adapter, APST off | hung on reads after a 24 GB write (~1 min) |
| ADATA on adapter, capped at 4.6 W (power state 1) | hung during a write (~2 min) |
| ADATA on adapter, 64 KB max request size | hung on reads after a 24 GB write (~1 min) |
| ADATA on adapter, capped at 3.8 W (power state 2, ~65 MB/s writes) | stable 21 min |
| **ADATA in a board M.2 slot, full power** | **passed: 7 cycles, ~10 min, ~70 GB written and read back, no errors** |
| KIOXIA on adapter, socket 1 | controller crashed and dropped in ~2 min (writes crawled at 0.21 GB/s) |
| KIOXIA on adapter, socket 2: `rsync` of all 700 GB to the ADATA (0.45-1.3 GB/s) | **completed**, 18 min, no errors |
| KIOXIA on adapter, socket 2, full-speed soak (~7 GB/s reads) | controller crashed and dropped in ~1 min |
| KIOXIA on adapter, after reseating its SATA power (2026-12-18 evening; brought back by a PCI remove + rescan of port 40:01.2, no reboot; trained at PCIe 4.0 x4) | **crashed and dropped again after 68 s**, during the opening 24 GB write (`controller is down; will reset: CSTS=0x3`, then disabled) |
| KIOXIA on adapter, power cycled again and remounted (adapter warm to the touch), before a planned model-load test | **crashed after ~2 min under almost no load** (a file-list compare and deleting two test files: metadata only, no `discard`); `Unable to change power state from D3cold to D0, device inaccessible`: it left the bus |

**Conclusion:** reseating the power made no difference (2026-12-18 evening retests). The failures cluster at 1-2 min
and the adapter is warm after them, so heat on the adapter path is the likely cause; once warm it failed at near-idle
too, so it is not safe even for light use (downloads, games). Stop testing it; the adapter (or its cable) cannot carry a stable PCIe link at full speed on either socket; both
drives are fine. It survives moderate throughput, which fits a signal-integrity fault. Being returned; if the
replacement adapter fails the same way, return the cable too. A loose, wide cable route was ruled out as a
cause (no tight bends; the pairs are individually shielded, so crosstalk from overlapping runs is negligible).
Forcing that port to PCIe 2.0 in the BIOS would probably make it usable at ~2 GB/s, but the ADATA failed at
3.0, so 3.0 is not enough.

**Not checked / caveats:**
- This board's firmware keeps PCIe error reporting to itself (`AER-` in the kernel log), so Linux's AER counters
  read 0 whatever happens on the link. "No link errors" from Linux proves nothing here.
- The adapter is untested at PCIe 2.0 and with a different cable.
- ADATA firmware updates aren't available from Linux (not on LVFS; ADATA's tool is Windows-only).

### Leftovers

- `~/adata-sx8200-fault-report.txt` was written for an ADATA return that was cancelled. It blames the drive and
  claims the PCIe link was clean, both wrong (see above); delete it.
- After the 2026-12-18 evening retest the KIOXIA is `dead` again and `/mnt/kioxia` is still mounted on its shut-down
  filesystem: `sudo umount /mnt/kioxia`. The soak's partial `.soak-test` file could not be deleted; remove it the next time
  the drive is mounted. A dead drive comes back without a reboot: `echo 1 | sudo tee /sys/bus/pci/devices/0000:42:00.0/remove`,
  then `echo 1 | sudo tee /sys/bus/pci/devices/0000:40:01.2/rescan` (the adapter's port; the board has no PCIe hot-plug,
  so Linux never notices a power cycle on its own).
- To bring the KIOXIA back on a working adapter: uncomment its fstab line and give it a new mount point (it holds
  the same data as the ADATA as of 2026-12-18 09:55), or reformat it as spare space.

### Testing a replacement adapter

The tests above are in [`bench/drives/`](bench/drives/); no root needed, the drive is found by serial:

- `soak.sh <serial> <test file> [seconds]`: write 24 GB, read it straight back, then cycle sequential reads,
  64-thread 4 KB random reads, 80/20 random read/write at 64 KB and 8 GB rewrites, with idle gaps of 0.5-45 s.
  e.g. `bench/drives/soak.sh YFTPSKVFZ2W0 /mnt/kioxia/.soak-test 360`
- `soak-with-model-reads.sh <serial> <test file> <existing large file> [seconds]`: the same with sequential and
  random reads of an existing file (read-only), as run on the KIOXIA.

Both stop with `HANG` if a step overruns or the controller leaves `live`, and delete the test file. Every failure
on the faulty adapter came within 2 minutes, so 6 minutes is enough. Test a drive whose data is copied elsewhere:
a crash shuts its filesystem down until a full power-off.
