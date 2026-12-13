# Marvin hardware upgrade: benchmarks

Baseline measured on **2026-10-09**, before the move to the EPYC platform. To repeat the
tests, follow [`bench/README.md`](bench/README.md): same scripts, same prompts and the
same seeds. Add the "after" numbers as a new column.

## Hardware

| | Before (2026-10-09) | After (planned) |
|---|---|---|
| CPU | Intel Core Ultra 7 265KF, 20 cores / 20 threads, up to 5.5 GHz (has an NPU) | AMD EPYC 7443, 24 cores / 48 threads, 128 PCIe 4.0 lanes (no NPU) |
| Board | MSI MPG Z890 CARBON WIFI (MS-7E17), BIOS 1.AB0 (2026-06-26) | Supermicro H12SSL-NT (2 × 10 GbE) |
| RAM | 64 GB: 4 × 16 GB DDR5-6000 (Corsair CMK32GX5M2E6000Z36 + CMK5X16G1E60Z36A2), dual channel, 96 GB/s theoretical | 256 GB DDR4-2666 2Rx4 RDIMM, 8 channels, 170 GB/s theoretical |
| GPU 0 | MSI RTX 5060 Ti 16 GB, CPU M.2-adapter slot, Gen4 **x4**, 150 W | Gen4 x8 |
| GPU 1 | RTX 3090 24 GB, CPU slot, Gen4 **x8**, 280 W | Gen4 x16 |
| GPU 2 | RTX 5070 Ti 16 GB, CPU slot, Gen4 **x8**, 260 W | Gen4 x16 |
| GPU 3 | ZOTAC RTX 5060 Ti 16 GB, **chipset** slot, Gen4 **x4**, 150 W | Gen4 x8 |
| SSD 1 | WD_BLACK SN7100 1 TB (fw 7615M0WD), chipset Gen4 x4, btrfs: `/`, `/home` | |
| SSD 2 | KIOXIA EXCERIA BASIC 1 TB (fw A1RA0104), chipset Gen4 x4, xfs `/mnt/models`, `/mnt/shared` | |

The 5060 Tis and the 5070 Ti are Gen5 cards, but every slot today is Gen4, and so are
the H12SSL's. So the gain comes from link width, not link speed.

## Software

| | Version |
|---|---|
| OS | CachyOS, kernel 7.2.7-1-cachyos, THP `always` |
| NVIDIA driver / CUDA toolkit | 615.71.09 / nvcc 13.4.92 |
| Docker | 29.8.1 |
| llama-swap | v258 (69cb75a); config at repo commit `8da268c` |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp:server-cuda13`, build 11515 (commit 3d65c90d0), pulled 2026-10-09 |
| Strata | marvin-tuned fork on upstream **v0.1.41**: `~/Strata-marvin`, branch `marvin-tuned-0.1.41`, commit `d7b05f7`, engine built 2026-10-09 (sm 86;120) |
| ComfyUI | 0.38.0 (`b65d1ffa`), PyTorch 2.14.1+cu130, ComfyUI-GGUF `6ea2651` |
| Input checksums (sha256, first 16) | `test-30K.md` 0280e0223ac0ac62 · `llm_bench.py` 513606232264132f (0a0601696d414146 before the unload step was added) · `image_bench.py` d6dc5cf1faaaad02 · `disk.sh` 783c64869c076d8b · `mem_bw.c` c3c5fe58ac6ec3f9 · `pcie_bw.py` 42b19046af083b9c |

Conditions:
- The machine was otherwise idle. An orphaned headless Chromium burning 15 cores since
  2026-10-01 was killed first.
- Strata and ComfyUI were unloaded except during their own tests.
- The voice stack stayed loaded on the ZOTAC: s1-mini and chatterbox, about 3.4 GB,
  plus whisper on the NPU.

## RAM bandwidth (`bench/mem_bw.c`, STREAM-style, GB/s)

| Threads | Copy | Scale | Add | Triad |
|---|---|---|---|---|
| 20 (all cores) | 53.8 | 53.7 | 60.4 | **58.8** |
| 8 | 51.8 | 51.7 | 57.8 | 56.9 |
| 1 | 28.3 | 28.2 | 31.9 | 32.3 |

Triad reaches about 61% of the 96 GB/s theoretical. That share is typical for client
DDR5 measured with STREAM's byte counting.

**After the upgrade (2026-10-30):** EPYC 7443, 8 × 32 GB DDR4-2666 RDIMM, NPS1. Same
`mem_bw.c` (checksum unchanged), 2 GiB arrays, best of 10.

| Threads | Copy | Scale | Add | Triad | Triad vs old |
|---|---|---|---|---|---|
| 48 (`nproc`) | 79.7 | 79.2 | 88.7 | **88.6** | +51% (vs 20 threads) |
| 24 (one per core) | 79.7 | 79.2 | 87.5 | 86.7 | |
| 8 | 80.1 | 86.5 | 88.6 | 89.1 | +57% |
| 1 | 31.5 | 31.1 | 32.5 | 33.0 | +2% |

Triad is about 52% of the 170 GB/s theoretical, and it is already flat at 8 threads.
The 7443 has four CCDs, and each CCD's link to the I/O die caps what its cores can pull,
so four-CCD EPYCs measure well below eight-CCD ones on STREAM; at DDR4-2666 this is
roughly what to expect. One thread is unchanged: per-core bandwidth is about the same as
the old DDR5 box.
`dmidecode` confirms all eight channels populated (DIMMA1-DIMMH1, 32 GiB dual-rank each),
every stick at 2667 MT/s, so the memory itself isn't holding it back.

### Later findings (2026-10-31 to 2026-11): STREAM undercounts, and what limits CPU decode

Recorded here on 2026-12-12 from the session notes; the read-only test that produced the
~143 GB/s figure is not in `bench/mem_bw.c`.

- **STREAM triad undercounts this machine's bandwidth.** Ordinary stores do a write-allocate
  read of each cache line first, so a triad step moves 32 bytes while STREAM counts 24. The
  ~102 GB/s triad at DDR4-3200 is really about 140-150 GB/s of traffic. Non-temporal
  (streaming) stores close the gap.
- **Read-only bandwidth: ~143 GB/s** on the 4-CCD 7443 at DDR4-3200, all four CCDs. That is the
  ceiling that matters for inference, which mostly reads weights. Two CCDs alone reach ~100 GB/s.
  No 8-CCD chip was measured for comparison (8 channels at 3200 are 205 GB/s theoretical).
- **RAM speed vs Maya GLM decode** (DDR4-2666 RDIMMs run at 3200; memtester 16 x 5 GB, 0 failures,
  ECC 0/0): triad 88.6 / 94.7 / 101.4 GB/s at 2666 / 2933 / 3200; GLM decode (3 cards, short /
  after 29K) 36.4/35.2, 38.1/36.6, 37.4/37.0 tok/s; prefill ~1,050-1,060 throughout.
- **CPU-lane threads vs GLM decode** (`STRATA_GLM_CPU_LANE`, default 22): 22 threads 37.4/37.0,
  16 38.9/37.3, 12 37.1/34.5, 8 32.9/30.6 tok/s. Flat above ~16.
- **Where GLM's time goes:** the CPU expert lane takes ~20 of ~27 ms per token. GLM decode is
  bound by CPU compute (AVX2; Zen 3 has no AVX-512), not RAM bandwidth.
- **CCD pinning:** GLM confined to 2 CCDs loses ~60% decode (it is starved below its compute
  limit at ~100 GB/s). Basalt gains 13-17% decode, and runs steadier, with fewer CPU workers
  pinned to one CCD. So the two need opposite treatment; an even core split between them is wrong.
- **CPU upgrade verdict:** an 8-CCD Milan (74F3, 75F3, 7543, 7643; 256 MB L3 against the 7443's
  128 MB) would add clock and cache, not much for a compute-bound lane: a few percent on GLM,
  nothing on Basalt (GPU-bound: the MXFP8 subagent ran as fast on two cards with ~17% of its
  experts in RAM as on three with none). DeepSeek's CPU lane (~69% of expert work in
  maya-deepseek-max) was never swept this way. Decided 2026-12-12: no CPU swap; spend on a GPU,
  which moves experts off the CPU lane instead.

## PCIe host↔GPU bandwidth (`bench/pcie_bw.py`, pinned memory, GB/s)

| GPU | Link while copying | Host→GPU | GPU→host |
|---|---|---|---|
| 0 MSI 5060 Ti | 16 GT/s x4 | 6.4 | 7.1 |
| 1 RTX 3090 | 16 GT/s x8 | 12.8 | 13.2 |
| 2 RTX 5070 Ti | 16 GT/s x8 | 13.6 | 14.3 |
| 3 ZOTAC 5060 Ti | 16 GT/s x4 (via chipset) | 7.1 | 7.1 |

Expected after the upgrade: about 13–14 GB/s on the 5060 Tis and about 25 GB/s on the
3090 and 5070 Ti.

**After the upgrade (2026-10-30, ZOTAC out of the machine):**

| GPU | Link while copying | Host→GPU | GPU→host |
|---|---|---|---|
| MSI 5060 Ti | 16 GT/s x8 | 14.1 | 14.1 |
| RTX 3090 | 16 GT/s x16 | 26.6 | 26.4 |
| RTX 5070 Ti | 16 GT/s x16 | 28.3 | 28.3 |

As expected: about double on every card. The IOMMU was in its default translated mode
then (`iommu: Default domain type: Translated`); bulk transfers don't suffer from it. Since
2026-10-31 it is in passthrough (`iommu=pt`, see the 27B section).

**27B Q6 tensor parallel after the upgrade** (`Q3.8-27B-Q6KM`, 3090 + 5070 Ti, 280 / 260 W):

| | Old box | EPYC | Change |
|---|---|---|---|
| `llm_bench.py` (9 Oct baseline, older llama.cpp image): short decode / 29K prefill / 29K decode | 63.0 / 1281 / 75.5 | 63.3–70.5 / 1104–1115 / 74.5–100.1 (2 runs) | prefill −13% |
| `strata/ab/powertest.py` (29 Oct, same image as now): 62K prefill / short decode / long decode, warm | 1142 / ~71 / ~77 | 993 / ~67 / ~78 | prefill −13%, short decode −5% |

The GPUs ran at the same power and clocks (3090 273 W, ~1,600 MHz), so the loss is on the
host. It is probably not single-thread CPU speed, as first assumed: decode, which leans on
the CPU most, held up, while prefill lost 13%. More likely it is the relay between the
cards: with no P2P, NCCL passes each layer's results through system RAM, and the two cards
now sit on different quadrants of the I/O die (`NODE` in `nvidia-smi topo -m`).

**Tuning tried (2026-10-31), 62K prefill, warm:**

| Setting | Prefill | Result |
|---|---|---|
| Baseline (llama.cpp b12004, IOMMU translated) | 997 / 997 | |
| `NCCL_SHM_USE_CUDA_MEMCPY=1` (copy engines for the relay) | – | **hangs**: the first request never completes. Don't use |
| **`iommu=pt`** on the kernel command line (Limine, `/etc/default/limine`) | 1,041 cold / 1,030 warm | **+3.5%**, decode unchanged. Kept |
| **+ BIOS** (2026-11-01): APBDIS 1 with fixed SOC P-state P0, determinism Power, Resizable BAR on (BAR1 was 256 MiB, now full VRAM), PCIe Ten Bit Tag on | 1,080 cold / 1,070 warm | **another +4%** (+7% in all), decode unchanged. Kept; which of the four helped wasn't separated |

| **+ `-ub 1024`** (was 512) with `--tensor-split 1.00,0.70` (was 0.80; 1024 OOMs the 5070 Ti at 0.80) | 1,131 cold / 1,120 warm | **another +5%**; short decode ~−3%. Kept (config.yaml) |

Prefill is now ~2% below the old box (1,146): a bigger micro-batch halves the relays
between the cards per prompt.

The other tensor-parallel entries, one cold run each (64K prefill / decode, short decode):

| Entry | `-ub 512` | `-ub 1024` | Result |
|---|---|---|---|
| `Swift-1.5-27B-Q6KS` (split 1.00,0.65 both) | 1,024 / 66.1, 64.1 | 1,112 / 65.3, 63.4 | **+9% prefill**, decode same. Changed to 1024 |
| `Hemmingway` (1024 needs split 0.95, was 1.00) | 1,195 / 79.3, 77.5 | 1,201 / 69.4, 74.0 | no gain, decode −4%. Kept 512 |
| `Q3.8-27B-IQ4XS` (`-c 393216`, `-np 4`) | – | doesn't fit | 0.65 OOMs the 5070 Ti at load, 0.60 the 3090 on the first prompt. Kept 512 |
Results: `strata/ab/results/power-Q6-epyc-iommu-pt-20261031-224357.jsonl`,
`power-Q6-epyc-bios-apbdis-rebar-20261101-000707.jsonl`, `power-Q6-epyc-bios-perfgov-20261101-003035.jsonl`
(performance governor: no change, reverted), `power-Q6-epyc-ub1024-ts070-20261101-004347.jsonl`.

## SSD (`bench/disk.sh`, fio O_DIRECT, 4 GiB file)

| Drive | Seq read 1M QD32 | Seq write 1M QD32 | Rand 4K read QD32×4 | Rand 4K read QD1 |
|---|---|---|---|---|
| WD SN7100 (`/home`, btrfs) | 7097 MB/s | 2622 MB/s | 418 MB/s · 102K IOPS | 46 MB/s · 11.2K IOPS (83 µs) |
| KIOXIA (`/mnt/models`, xfs) | 7085 MB/s | 6582 MB/s | 4038 MB/s · 986K IOPS | 88 MB/s · 21.4K IOPS (44 µs) |

The WD's weaker write and random results are probably btrfs (checksums and
copy-on-write under O_DIRECT) more than the drive itself.

**Since 2026-10-20 the KIOXIA is one xfs filesystem at `/mnt/data`** (932 GB). Windows
was removed, and the old `/mnt/models` and `/mnt/shared` partitions were merged into it:
models are in `/mnt/data/models`, everything else from `/mnt/shared` sits directly under
`/mnt/data`. The tables above were measured on the old `/mnt/models` partition of the same
drive. To repeat the disk test, use `bench/disk.sh /home/jim /mnt/data`.

**After the upgrade (2026-10-30):** the same drives in the H12SSL-NT's M.2 slots (both
on the CPU's lanes); same test (`disk.sh` changed only in a comment).

| Drive | Seq read 1M QD32 | Seq write 1M QD32 | Rand 4K read QD32×4 | Rand 4K read QD1 |
|---|---|---|---|---|
| WD SN7100 (`/home`, btrfs) | 6855 MB/s (−3%) | 2710 MB/s (+3%) | **1082 MB/s · 264K IOPS (+159%)** | **79 MB/s · 19.3K IOPS (44 µs, +72%)** |
| KIOXIA (`/mnt/data`, xfs) | 7444 MB/s (+5%) | 6477 MB/s (−2%) | 3427 MB/s · 837K IOPS (−15%) | 91 MB/s · 22.1K IOPS (39 µs, +3%) |

Sequential speeds are unchanged: both drives were already at their limits. The WD's random
reads are much faster: its btrfs checksum work now gets more cores and lower latency. The
KIOXIA's QD32 random read dropped from ~990K to ~840K IOPS: at that rate the test is
limited by per-core speed (Zen 3 ~4 GHz against Arrow Lake 5.5 GHz), not the drive.

## Images (ComfyUI, `bench/image_bench.py`)

Time is ComfyUI's own execution time per image. The first image of each model is cold:
ComfyUI unloaded everything first, so it includes loading the models.

| Model | 1024×1024 (cold) | 1920×1088 (warm) |
|---|---|---|
| FLUX.2 Klein 9B Q8 GGUF, 8 steps (MSI + encoder on ZOTAC) | 38.1 s | 33.3 s |
| Qwen Image 2.1 int8, 25 steps | 25.2 s | 43.9 s |

## LLMs (`bench/llm_bench.py`, through llama-swap)

The speeds are the server's own figures, in tokens per second. The first five rows
were measured at 21:04–21:10 and the last four at 22:15–22:23. The DF2 entry and the
second gemma-4-E4B run used the version of `llm_bench.py` that unloads other models
first; for the earlier rows the other models were unloaded by hand.

| Model | GPUs | Load | Short prompt → 2048 tok: decode (draft accept) | 29K prompt: prefill / time to first token | 29K prompt: decode (draft accept) |
|---|---|---|---|---|---|
| Strata-IQ3S (0.1.41 fork) | 5070 Ti + 3090, experts in RAM | 44.3 s | **113.3** (56%) | **2771** / 10.6 s | **119.2** (80%) |
| Q3.8-27B-IQ4XS (-sm tensor, MTP) | 3090 + 5070 Ti | 12.1 s | 74.2 (43%) | 1332 / 22.5 s | 83.6 (60%) |
| Q3.8-27B-Q6KM (-sm tensor, MTP) | 3090 + 5070 Ti | 19.2 s | 63.0 (41%) | 1281 / 23.2 s | 75.5 (46%) |
| muse-glimmer-30B-dflash-vision | 5070 Ti + MSI | 14.0 s | 43.7 (37%) | 1446 / 20.5 s | 68.2 (79%) |
| gemma-4-31B-Q4-MTP | 5070 Ti + MSI | 35.9 s | 45.5 (48%) | 1417 / 20.3 s | 52.9 (89%) |
| Q3.8-27B-IQ4XS-DF2 (layer split, DFlash2 draft) | MSI + 5070 Ti | 6.0 s | 55.2 (33%) | 1288 / 22.9 s | 69.7 (51%) |
| Q3.8-FN-AC-IQ4XS-MTP | 5070 Ti + MSI + 3090 | 25.0 s | 45.9 (38%) | 544 / 54.0 s | 47.0 (41%) |
| gemma-4-26B-MoE-MTP | MSI | 23.5 s | 43.2 (63%) | 532 / 53.8 s | 48.6 (92%) |
| gemma-4-E4B-MTP | ZOTAC (beside the voice stack) | 4.5 s | 114.6 (42%) | 3959 / 7.3 s | 115.7 (83%) |

Notes:
- **Load times** were measured with the model files probably already in the page
  cache, so they are not cold-disk times. Strata's includes building its RAM expert
  tier.
- **The DF2 draft was missing and has been downloaded again.**
  `/mnt/shared/models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf` is the Q4_K_M from
  [incoai/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF)
  (1,143,006,816 bytes, sha256 `1a25c56858e1ebe9...`), fetched on 2026-10-09.
- **DF2 is slower than its MTP sibling.** The DFlash2 draft (layer split) decodes at
  55 and 70 t/s, against 74 and 84 t/s for Q3.8-27B-IQ4XS (tensor split, MTP).
- **The Flash-Next and gemma-26B models read long prompts slowly** (about 540 t/s).
- **Decode speed with speculative decoding depends on the content.** A summary of
  provided text drafts well (up to 89% accepted), while the open-ended essay drafts
  poorly. Compare like with like.

## GLM-5.3-Flash in Project Maya (measured 2026-10-15)

Measured six days after the rest, so not part of the 2026-10-09 baseline. Run it again
after the upgrade the same way.

- **Engine:** Project Maya v1.0.34 (`~/lab/project-maya`, commit `bdd4167`), a Strata
  fork for GLM-5.3-Flash. It keeps the experts in three tiers: VRAM, pinned RAM and the
  NVMe drive.
- **Model:** Maya-L (IQ3_S, 156.3 GB) in `/mnt/models/Maya-L`, with 32K context and
  thinking set to "high". The MTP draft is used.
- **Placement:** all four GPUs, with the auto layer split: layers 0–17 on the 3090,
  18–26 on the MSI, 27–36 on the 5070 Ti and 37–44 on the ZOTAC.
- **Conditions:** everything in llama-swap was unloaded first, the voice stack too,
  and ComfyUI was freed.

To repeat it:

1. Unload everything: `curl -X POST localhost:8033/api/models/unload`.
2. Start Maya: `~/lab/project-maya/run-maya-maya-l.sh`.
3. Run the benchmark:
   `bench/llm_bench.py glm-5.3-flash --base http://127.0.0.1:8080 --no-unload --out bench/results/llm-maya.jsonl`.

| | Load | Short prompt → 2048 tok: decode (draft accept) | 29K prompt: prefill / time to first token | 29K prompt: decode (draft accept) |
|---|---|---|---|---|
| Maya-L, 4 GPUs | ~60 s (engine start + tier warm-up) | **9.7** (70%) | **577** / 50.9 s | **8.2** (78%) |

Why it's slow:
- **RAM:** with 64 GB, the engine could pin only ~37 GB of RAM for experts.
- **VRAM:** the four cards hold ~55 GB of experts, so about 70% of the 156 GB model
  lives in VRAM and RAM. The rest is read from the KIOXIA drive.
- **The engine's own per-token statistics:**

  | | 2048-token essay | 29K prompt |
  |---|---|---|
  | VRAM hit | 78% | 72% |
  | Disk reads per token | 21 | 27 |
  | Time waiting on disk | 82 of 103 ms per token | 108 of 121 ms per token |

- **Expected after the upgrade:** with 256 GB of RAM the whole model fits in VRAM plus
  RAM, so the disk waits go away. That is most of the per-token time today. Compare the
  engine's `glm stat` lines in `~/lab/project-maya/maya-maya-l.log`.

## DeepSeek-V4.1-Flash-1017 in Project Maya (measured 2026-10-21)

Measured twelve days after the rest, so not part of the 2026-10-09 baseline. Run it again
after the upgrade the same way.

- **Engine:** Project Maya v1.1.20 (`~/lab/project-maya`, commit `35bb2b2`), its DeepSeek
  engine `build/maya-ds4`. It keeps the experts in VRAM, reads the rest from the model
  files (page cache, then the NVMe), and runs some of them on the CPU.
- **Model:** Maya-S (experts IQ2_XXS / IQ3_XXS, dense weights Q8_0, Engram tables Q6_K;
  339.5 GB: 178 GB of weights + 161 GB of Engram tables) in
  `/mnt/data/models/DeepSeek-V4.1-Flash-1017-GGUF/Maya-S`, 32K context, thinking "high".
  The DSpark drafter is used.
- **Placement:** all four GPUs, the auto layer split: 0–7 and 42 on the MSI, 8–19 on the
  3090, 20–30 on the 5070 Ti, 31–39 and the head on the ZOTAC. The cards hold 4,213 of
  15,744 experts (49 GB); the other ~127 GB are read from the files, with 40 GB of the
  most-routed read ahead into RAM.
- **Conditions:** everything in llama-swap was unloaded first, the voice stack too, and
  ComfyUI was freed. The run started with empty caches, as the GLM run did.

To repeat it:

1. Unload everything: `curl -X POST localhost:8033/api/models/unload`.
2. Start Maya: `~/lab/project-maya/run-maya-ds4.sh`.
3. Run the benchmark:
   `bench/llm_bench.py deepseek-v4.1-flash --base http://127.0.0.1:8080 --no-unload --out bench/results/llm-maya-ds4.jsonl`.

| | Load | Short prompt → 2048 tok: decode (draft accept) | 29K prompt: prefill / time to first token | 29K prompt: decode (draft accept) |
|---|---|---|---|---|
| Maya-S, 4 GPUs | ~45 s (engine start) | **9.3** (71%) | **320** / 91.2 s | **6.8** (67%) |
| **Maya-S, 4 GPUs, after the upgrade (2026-10-30)** | 60 s | **27.2** (69%) | **674** / 43.3 s | **27.5** (76%) |

After the upgrade (same Maya v1.1.20, same pack and config): all ~125 GB of experts that
VRAM doesn't hold now fit in RAM (the engine reported 248 GB free and read every one
ahead), so nothing waits on the SSD. Decode is ~2.9x faster on a short prompt and ~4x after
the 29K prompt; prefill ~2.1x. The CPU ran 17% of the experts during the 2048-token answer
(2% during the 29K prompt). GLM Maya-L wasn't re-run yet: the session was interrupted
when a card was pulled.

Why it's slow:
- **Most of the model isn't in fast memory.** VRAM holds 49 GB of the 178 GB of weights,
  and RAM only had ~49 GB free for the rest, so many experts come off the KIOXIA each
  token. The CPU ran 20% of the experts during the 2048-token answer.
- **The PCIe link doesn't help yet.** At start the engine measured streaming disk experts
  to the GPUs against running them on the CPU, and the CPU was 2–4× faster on every card,
  so it streams none.
- **Expected after the upgrade:** with 256 GB of RAM all 178 GB of weights fit in VRAM
  plus RAM, leaving only the Engram rows on the NVMe. A T5810 with 256 GB of quad-channel
  DDR4 and two 3060s is reported at ~11 tok/s; the EPYC's 8 channels and the 72 GB of VRAM
  should do clearly better. Compare the engine's lines in
  `~/lab/project-maya/maya-ds4.log`.

## What to watch after the upgrade

- **Prefill on the split models** (Q3.8-27B tensor-parallel, muse, gemma). These move
  data between cards over PCIe, so they should gain the most from x8 → x16.
- **Strata.** Experts stream from RAM over PCIe. It should gain from both the wider
  links and the RAM: 256 GB means the whole expert set can be pinned. Note the version:
  the baseline above is 0.1.41, but Strata was updated to **0.2.7** on 2026-10-27, which
  decodes ~10% slower on this machine (code 143 → 126 tok/s; prompts level). Compare
  post-upgrade runs against the 0.2.7 figures in `strata/README.md`, not only the 0.1.41
  row, so the upgrade isn't blamed for the version change.
- **Single-thread speed.** It drops: Zen 3 at 4.0 GHz against Arrow Lake at
  5.5 GHz. Watch the 1-thread RAM number and anything bound by the CPU.
- **The whisper-npu-asr model will not run.** The NPU belongs to the Core Ultra CPU,
  so speech-to-text needs a new home: parakeet-asr on a GPU, or whisper on the CPU.

## Tuning DeepSeek-V4.1-Flash after the upgrade

Notes from a post (saved 2026-10-26) that tuned Strata v0.2.6 for DeepSeek-V4.1-Flash-1017
IQ1_M on one L40S 48 GB, two EPYC 9754 and ~1 TB of RAM. Against stock Strata, prefill went
from 1,147 to 1,975 tok/s at a 510K prompt (842 → 1,025 at 10K), and decode from 26–36 to
69–77 tok/s. An AI agent made the changes overnight as a local build; the patches aren't
published, and the machine holds every expert in RAM, so the numbers don't carry over.

What applies here:

- **BIOS: NPS1.** Their first gain was keeping CPU expert threads and expert memory on one
  NUMA node. The 7443P is one socket, so this only matters if the BIOS splits it into NUMA
  zones (NPS2/NPS4). Set NPS1, or pin the engine to one node if a split is kept.
- **Prefill chunk size.** They used 16,384-token chunks (Strata's DSpark run used 8,192).
  Maya already grows its chunks to 16K or 32K where VRAM allows; check what it picks in
  `~/lab/project-maya/maya-ds4.log`.
- **Drafting.** They set DSpark's confidence threshold to 0.15 (aggressive) and cut the
  draft model's GPU expert slots from 384 to 192 to give the target model more. Judge by
  total time per output token, and check answer quality, not only speed: they report
  floating-point differences from the larger chunks.
- **Engine tuning.** Run Maya's own `--calibrate` (CPU lane, PCIe share, disk reads) and
  `--speed-calibration` (drafter on or off) once the RAM is in, before benchmarking.
- **Engine changes worth watching for upstream** (in Strata or Maya): reusing idle prefill
  scratch VRAM for extra decode experts (~3.7 GB, ~500 experts in their case), a cache of
  reconstructed FP16 weights for prefill (384 MiB), and running each CPU expert's
  gate/up → quantize → down chain as soon as its inputs are ready.
- **The method.** The real lesson is to give an agent the engine source and a benchmark
  harness and let it optimise overnight. With 256 GB in place, the same could be done for
  Maya or Strata on this exact machine, using `bench/llm_bench.py` and the agent benchmark
  (`bench/agent/`) to check speed and quality.

Also compare quants once the RAM is in: Maya-S (current, 339.5 GB) against ISTA-DASLab's
GSQ-RCO IQ2_XXS (249 GB, run by Strata 0.2.4's `strata-dsv41` engine). Keep whichever
does better on the same tests; there was no direct comparison as of 2026-10-24.

**`strata/yield-strata.sh` is gone (2026-10-30).** From 2026-10-26 it made Flint and the
gemma-26B entries unload Strata first, because beside it they ran the 62 GB machine out of
RAM. With 251 GB they run alongside it.