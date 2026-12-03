# Performance ceiling of the tensor-parallel program on the W7900

What the Inkling-2-Mini two-card program could reach on a Radeon Pro W7900 (gfx1100) if every kernel ran at the limit of the hardware, how that limit was derived, and which inputs to it are still unknown and must be measured with `harness/bench/`.

Three labels are used throughout and never mixed.

- **fact** was read from a file in this repository (cited as `file:line`), from the host's device query, or from a command run on the host for this document.
- **derived** was computed from facts with the arithmetic shown. `harness/ceiling_model.py` reproduces every derived figure.
- **UNKNOWN** is a device ceiling that nothing here has measured. Each one is listed in the last section with the benchmark that measures it.

Vendor peak figures are not cited. The only peak figures used are computed from the device query output and are labelled *peak, not achievable*.

## Facts about the device

Read from `/sys/class/kfd/kfd/topology/nodes/{1..4}` and `/sys/bus/pci/devices` on the W7900 host. Reading sysfs opens no GPU.

| item | value |
|---|---|
| compute units | 96 (`simd_count` 192, `simd_per_cu` 2) |
| wave size, max waves per SIMD | 32, 16 |
| LDS per workgroup | 64 KiB |
| L2, last-level cache | 6144 KiB, 98304 KiB (cache nodes at level 2 and 3) |
| VRAM | 48,301,604,864 bytes (46064 MiB) |
| memory bus, reported maximum memory clock | 384 bit, 1124 MHz |
| reported maximum engine clock | 1760 MHz |
| PCIe link of every card | 16 GT/s, x16 (current and maximum) |
| PCIe location ids | 58112, 49920, 768, 1536 (0xE300, 0xC300, 0x0300, 0x0600) |

Derived from those:

- peak memory bandwidth = 384 / 8 bytes x 1124 MHz x 16 transfers per clock = **863.2 GB/s**, *peak, not achievable*. The 16 transfers per clock is an assumption about GDDR6; the device query reports only the clock.
- PCIe 4.0 x16 = 16 GT/s x 16 lanes x 128/130 / 8 = **31.5 GB/s per direction**, *peak, not achievable*.
- The kernel's topology also reports an `io_link` `max_bandwidth` of 64000 (MB/s). It does not match a PCIe 4.0 x16 link and is not used.

Which loom ordinal sits on which PCIe address was not read. The location ids suggest the nodes map to the addresses in the order 0xE300, 0xC300, 0x0300, 0x0600, which would put loom ordinals 0 and 3 on different root complexes. That mapping is **UNKNOWN** until a run prints it.

## Facts about the program

Shapes, with the line each is read from. Two shards, shard 0, unless stated.

| quantity | value | source |
|---|---|---|
| layers, visits | 24, 48 | `program/config.loom:1`, `:3` |
| hidden, query heads, KV heads, head dim | 2304, 24, 8, 128 | `program/config.loom:5-11` |
| experts, active per token, expert hidden | 128, 8, 1152 | `program/config.loom:13-17` |
| window, global visits, local visits | 1024, 8, 40 | `program/config.loom:19`, `:29`, `:31` |
| vocabulary rows | 200058 | `program/config.loom:25` |
| loop body | layers 6 to 17, three passes | `program/dispatch/model.loom:117-118`, `program/dispatch/visit.loom:13-20` |
| global attention layers | 5, 11, 17, 23 (8 visits) | `program/dispatch/visit.loom:3-11` |
| dense-expert layers (Q8_0) | 20 to 23 | `program/dispatch/visit.loom:22-33` |
| reduce points | two per visit, 96 per token | `program/dispatch/layer.loom:187`, `:223` |
| exchange payload | bf16, `rows x 2304` | `program/kernel/peer_sync.loom:454-460`, `:537` |
| per-card query heads, KV heads | 12, 4 | `program/prepare.loom:374-381` (heads and KV heads divided by the shard count), as set in `harness/bench/config/tp2_decode.json` |
| decode projections | Q8_0 q 3072, rel 384, gate 3072, k 1024, v 1024 rows; BF16 sink 24 and, on global visits, conv 32 + 32 rows; 2304 columns; a Q8_0 row is 2448 bytes, a BF16 row 4608 | `program/kernel/dense/gemv.loom:210`, `:284-285` |
| rows per card | proportional to heads: 1536, 192, 1536, 512, 512, 12 (+16 +16 on global visits) | `program/kernel/dense/gemv.loom:246-256`, `program/prepare.loom:374-381` |
| output projection | 2304 rows over this card's 1536 columns, Q8_0, 48 blocks of 34 bytes | `program/dispatch/hooks_dense.loom:643-653` |
| decode dense path | used when rows <= 8 and the dense type is Q8_0 | `program/dispatch/hooks_dense.loom:251-255` |
| expert rows | gate_up 2304 rows per expert split in half per card (1152); a row is 1296 bytes NVFP4, 2448 Q8_0; down 2304 rows holding half the 72 units of 16 channels, 9 bytes per unit NVFP4, 17 Q8_0 | `program/dispatch/hooks_experts.loom:158-176`, `program/prepare.loom:220-262` |
| router matrix | 128 x 2304 f32, read whole on every card | `program/dispatch/hooks_experts.loom:82-88` |
| loop controllers | per controlled visit q, k, v and ffn: down 64x4608, forget 2304x64, gain 2304x64, f32 when the dense type is Q8_0; controlled visits are layers 6-17 on passes 1 and 2 (24 visits) | `program/dispatch/hooks_mix.loom:249`, `:378`, `program/dispatch/layer.loom:77` |
| output head | Q8_0, 200058 rows of 2448 bytes, held whole unless `inkling.sampling_decomposable` is set; no deployment descriptor in `deploy/` or `package/llm_config.json` sets it | `program/dispatch/hooks_dense.loom:165-181`, `program/prepare.loom:296-330` |
| K/V per position | 32768 bytes on one card, divided by the shard count; 4 KV heads x 512 bytes x 8 global visits = 16384 on each of two cards | `program/storage.loom:32-52`, `program/dispatch/hooks_attn.loom:54-69` |
| local attention reads | keys from `max(pos, 1023) - 1023` to `pos`, in 64-key blocks, at most 17 blocks | `program/kernel/attn/attn_tile.loom:296-299`, `program/dispatch/hooks_attn.loom:130-132` |
| global attention reads | keys from 0 | `program/kernel/attn/attn_tile.loom:299` |
| per-row private slot | 171,606,016 bytes (local-window rings and conv state), independent of context | `program/storage.loom:35`, `program/config.loom:41` |
| prefill capacity | 2048 tokens | `package/model.json:372` |
| single-card weights, resident per card at two shards | 17,617,780,736 bytes file; 18.7 GiB and 12.3 GiB resident | `package/model.json:370`, `docs/HANDOFF.md:45` |
| transient beyond weights | 2.95 GB (Q4, prefill 2048) | `package/model.json:372` |
| window ring per local visit | 4 MiB, the stride of a local visit plane | `program/dispatch/hooks_attn.loom:70-71` |

Measured on this host and quoted: decode at 8 streams on a TP2 pair 378-382 tok/s (best candidate about 402), one stream 110-112; one card 290 tok/s at 8 streams and 101.9 at one; prefill 4750-4800 pps on a pair and 3317 on one card. The benchmark prompt length is not recorded in the repository (`harness/bench.py:28` builds 60 sentences), so the prefill figures are used at an assumed position of 450 where an anchor is needed.

## Decode model

For one card, one decode step that advances B streams by one token each:

```
step_bytes(B, L) = dense + router + small + controllers
                 + 44 x D(B) x expert_nvfp4 + 4 x D(B) x expert_q8
                 + head
                 + B x (embedding_row + kv_read(L))

D(B)        = 128 x (1 - (1 - 8/128)^B)
kv_read(L)  = 2048 x (8 x L + 40 x min(L, 1024))
```

- `D(B)` assumes each stream chooses its 8 experts uniformly from 128, independently of the other streams and of the layer. Real routing is skewed and correlated between adjacent tokens, which lowers the true distinct count and raises the benchmark's apparent ceiling. The benchmark reads 8 B distinct experts, so it brackets the model from above.
- Dense weights are read once per step for any B up to 8, because the GEMV kernels tile 8 columns (`program/prepare.loom:425-431`). The benchmarks `qkv_group_*`, `oproj_decode` and `head_decode_*` run with 8 live columns.
- K/V is not shared between streams. Each stream's context adds `kv_read(L)`.
- Activations (a few kilobytes per row per kernel) are not modelled.

Ceilings:

```
memory-bound tok/s (aggregate) = B x achievable_bandwidth / step_bytes(B, L)
```

`achievable_bandwidth` is **UNKNOWN** and is measured by `stream_read_1gib`. The tables give the value at the 863.2 GB/s peak (*not achievable*) and the coefficient per 100 GB/s achieved.

### Bytes per step per card, two shards, head held whole, B = 1, L = 1024

| component | MB (derived) |
|---|---|
| attention dense (Q8_0 q, rel, gate, k, v, o; BF16 sink, conv) | 688.2 |
| router matrices | 56.6 |
| small vectors (norms, clips, conv taps, biases; upper estimate) | 11.6 |
| loop controllers | 228.3 |
| experts NVFP4, 44 visits | 788.3 |
| experts Q8_0, 4 visits | 135.4 |
| output head | 489.7 |
| embedding row and K/V | 100.7 |
| **total** | **2498.8** |

Per-expert bytes per card: NVFP4 2,239,488 (1152 x 1296 + 2304 x 324), Q8_0 4,230,144 (1152 x 2448 + 2304 x 612). Per visit, attention dense is 14,312,448 bytes on a local visit and 14,459,904 on a global visit.

About 31 percent of the step (head, controllers, router, embedding) is read in full on both cards and does not shrink with sharding.

### Ceilings by batch and context, two shards, head whole

| B | distinct experts | context | MB per step per card | MB per token | tok/s at 863.2 GB/s (*not achievable*) | tok/s per 100 GB/s |
|---|---|---|---|---|---|---|
| 1 | 8.0 | 1024 | 2498.8 | 2498.8 | 345 | 40 |
| 1 | 8.0 | 8192 | 2616.2 | 2616.2 | 330 | 38 |
| 1 | 8.0 | 32768 | 3018.9 | 3018.9 | 286 | 33 |
| 1 | 8.0 | 262144 | 6777.0 | 6777.0 | 127 | 15 |
| 2 | 15.5 | 1024 | 3465.4 | 1732.7 | 498 | 58 |
| 2 | 15.5 | 8192 | 3700.3 | 1850.1 | 467 | 54 |
| 2 | 15.5 | 32768 | 4505.6 | 2252.8 | 383 | 44 |
| 2 | 15.5 | 262144 | 12021.8 | 6010.9 | 144 | 17 |
| 4 | 29.1 | 1024 | 5239.6 | 1309.9 | 659 | 76 |
| 4 | 29.1 | 8192 | 5709.4 | 1427.4 | 605 | 70 |
| 4 | 29.1 | 32768 | 7320.0 | 1830.0 | 472 | 55 |
| 4 | 29.1 | 262144 | 22352.4 | 5588.1 | 154 | 18 |
| 8 | 51.6 | 1024 | 8239.8 | 1030.0 | 838 | 97 |
| 8 | 51.6 | 8192 | 9179.3 | 1147.4 | 752 | 87 |
| 8 | 51.6 | 32768 | 12400.5 | 1550.1 | 557 | 65 |
| 8 | 51.6 | 262144 | 42465.3 | 5308.2 | 163 | 19 |

The same table for one card (and the component split at B = 8) is printed by `python3 -I harness/ceiling_model.py`. One card at B = 1, L = 1024 reads 4211.3 MB per step; at B = 8, 15693.2 MB.

Splitting the head (`inkling.sampling_decomposable`) removes 244.9 MB per step per card; the benchmark `head_decode_split` measures that half.

### Cross-check against the measured throughput

Implied bandwidth = step bytes x measured steps per second, at an assumed context of 1024 (the context of the throughput runs is not recorded).

| configuration | measured tok/s | steps per second | implied GB/s (derived) | share of the 863.2 GB/s peak |
|---|---|---|---|---|
| TP2, one stream | 110-112 | 110-112 | 275-280 | 32 percent |
| TP2, 8 streams | 378-382 | 47.3-47.8 | 390-393 | 45 percent |
| TP2, 8 streams, best candidate | about 402 | 50.3 | 414 | 48 percent |
| one card, one stream | 101.9 | 101.9 | 429 | 50 percent |
| one card, 8 streams | 290 | 36.3 | 569 | 66 percent |

No row exceeds the peak, so the byte count is not contradicted. The two-card rows sit well below the one-card rows although each card reads fewer bytes: the pair is not bandwidth-bound. This agrees with `docs/HANDOFF.md:392` (the byte-carrying stages already split at 1.85-1.87x and the deficit is elsewhere). The one-card rate at 8 streams shows that 569 GB/s is reachable by this program on this device, which makes **achievable bandwidth at least 569 GB/s** if the byte model is right (derived, conditional on the assumed context and on D(8)).

## Prefill model

Per token, per card, two shards (derived, multiply-adds counted as 2 FLOPs):

| term | FLOPs per token |
|---|---|
| projections, router, experts, controllers, 48 visits | 4.491 G |
| attention at position p | `4 x 12 x 128 x (8 x (p + 1) + 40 x min(p + 1, 1024))` = 0.29 M at p = 0, 302 M at 1023, 654 M at 8191, 1862 M at 32767, 13137 M at 262143 |

One card holds 24 heads: 8.841 GFLOP per token plus attention at twice the per-key cost.

- Weight bytes per pass of 2048 tokens per card: all 128 experts are touched by 16384 routes, so 15.76 GB (one card: 31.23 GB). At the 863.2 GB/s peak that is 18.3 ms of a pass that takes 427 ms at 4800 pps, so prefill is not memory-bound.
- `compute-bound pps = achievable FLOP/s / FLOPs_per_token`. The achievable matrix FLOP/s is **UNKNOWN** and is measured by `wmma_1536x2304x2048` and `wmma_8192x4096x2048`. The measured 4800 pps at position 450 implies **22.2 TFLOP/s per card** on a pair, and 3317 pps implies **30.2 TFLOP/s** on one card (derived; this counts only matrix FLOPs). The pair runs each card at 73 percent of the one-card matrix rate.
- Peak FLOP/s is not stated: the rate per compute unit per clock is not in the repository, and the device query gives only the 1760 MHz clock.
- Exchange per pass: 2048 x 4608 bytes x 96 = 906.0 MB per direction (442,368 bytes per token per direction). At the 31.5 GB/s PCIe peak that is at least 28.8 ms, 6.7 percent of a 427 ms pass (*peak, not achievable*; measured peer bandwidth is **UNKNOWN**).

### Prefill at long context

Attention FLOPs for a prompt of N tokens (no earlier context) per card: `4 x 12 x 128 x (8 x N(N+1)/2 + 40 x window terms)`. Holding the implied 22.2 TFLOP/s constant for every kernel (an assumption: the attention kernel's efficiency is **UNKNOWN**):

| prompt tokens | total TFLOP per card | attention share | rate (pps) | time (s) | time at a constant 4800 pps (s) |
|---|---|---|---|---|---|
| 2048 | 9.7 | 5% | 4692 | 0.4 | 0.4 |
| 8192 | 40.4 | 9% | 4504 | 1.8 | 1.7 |
| 32768 | 181.7 | 19% | 4003 | 8.2 | 6.8 |
| 65536 | 416.3 | 29% | 3495 | 18.8 | 13.7 |
| 131072 | 1043.7 | 44% | 2787 | 47.0 | 27.3 |
| 262144 | 2932.0 | 60% | 1984 | 132.1 | 54.6 |

A 262,144-token prefill is 128 passes of 2048 tokens and takes about 132 s, 2.4 times the constant-rate figure of 54.6 s, because attention overtakes the dense work near 96,000 tokens of context (derived: 4.74 GFLOP of other work per token divided by 49152 FLOPs per key per token).

## The 262,144-token context

Per user, derived from `program/storage.loom:32-52`, `program/dispatch/hooks_attn.loom:54-69`, `program/config.loom:41`:

- K/V pool: 16384 bytes per position per card, so 4096 MiB per card and 8 GiB per user across a pair; 64 users need 512 GiB. HANDOFF section 7g quotes the same 4096 MiB per card (`docs/HANDOFF.md:462`) and the model package quotes 32768 bytes per position on one card (`package/model.json:372`). Both agree with the code: 32768 = 8 global visits x 8 KV heads x 128 x 2 x 2 (`program/storage.loom:32-33`), divided by the shard count (`:46-49`). Verified against the code, not only quoted.
- Each user also owns a private slot of 171,606,016 bytes (163.7 MiB per card) that the pool figure omits (`program/storage.loom:35`). The slot is the local-window rings plus conv state. Whether a parked snapshot copies the whole slot or only valid ranges is **UNKNOWN** (it depends on the serving layer, not on this program).
- Decode read per token per card at context 262144: global visits 8 x 2048 x 262144 = 4.295 GB, local visits 40 x 2048 x 1024 = 83.9 MB. Only the 8 global visits read the full context; the 40 local visits read at most 17 blocks of 64 keys (`attn_tile.loom:296-302`, `hooks_attn.loom:130-132`). At that context decode is bound by K/V traffic, not weights: K/V is 4.38 GB of the 6.78 GB read at B = 1.
- Memory-bound decode ceiling (derived): one stream 127 tok/s at the 863.2 GB/s peak (*not achievable*) and 15 tok/s per 100 GB/s achieved; 8 streams 163 tok/s aggregate at the peak, 20 tok/s per stream, 19 aggregate per 100 GB/s. Every stream adds its own 4.38 GB, so adding streams stops helping: B = 2, 4, 8 give 144, 154, 163 tok/s at the peak.
- Prefill of 262,144 tokens: 128 passes, about 132 s at constant matrix FLOP/s (table above) against 54.6 s at the constant short-context rate.

Capacity at two shards, derived. VRAM per card 46064 MiB (device query), weights 12.3 GiB (`docs/HANDOFF.md:45`), transient 2.95 GB (`package/model.json:372`), leaving 30,655 MiB per card for K/V and slots. Host RAM is 498 GiB (`free -g` on the host), spill budget `spill_ram_percent` default 25 of MemTotal per process (`docs/SERVICE.md:206`), up to 35 percent as stated by the owner, two processes. Disk has 3.4 TB free on the filesystem holding the home directory.

| tier | capacity | users at 262,144 tokens (8.32 GiB per pair) | users at 32,768 tokens (1.32 GiB per pair) |
|---|---|---|---|
| VRAM, one pair | 30,655 MiB per card | 7 | 45 |
| VRAM, two pairs | | 14 | 90 |
| host RAM, one process at 25 percent | 124.5 GiB | 14 | 94 |
| host RAM, one process at 35 percent | 174.3 GiB | 20 | 132 |
| host RAM, two processes | 249 to 349 GiB | 29 to 41 | 188 to 264 |
| disk | about 3.4 TB | about 380 | about 2400 |

64 users at 262,144 tokens need 532 GiB (8.32 GiB each). Two pairs hold 14 users on the GPUs, two processes hold 29 to 41 in RAM, and the remaining 9 to 21 users (75 to 175 GiB) would sit on disk. Whether the policy defaults, the pool size (`context_capacity` is 32768 in `deploy/gfx1100/deploy-s0.json:12`) and the serving layer allow 262,144-token users at all is a configuration question outside this document.

## K/V parking cost

Parked state per card for N tokens at two shards: `16384 x N + 171,606,016` bytes, and `32768 x N + 171,606,016` on one card. The restore of a pair reads both cards' snapshots.

### Measured on the host, this document

All measurements ran on the W7900 host with no GPU involved, one after another, with `uptime -s` unchanged (2026-12-02 22:25:31) before and after. The CPU is a Threadripper PRO 7975WX with 8 channels of DDR5-4800 (peak 307 GB/s, stated by the owner). The host also had a `loom-serve` process of another user running idle at the time of the first run; the DRAM figures are therefore a floor.

DRAM, `harness/bench/dram_copy.c`, 256 MiB per thread, 20 passes, threads not pinned. Figures count bytes read, written or copied once.

| threads | copy GB/s | read GB/s | write GB/s |
|---|---|---|---|
| 1 | 18.4 | 38.3 | 29.7 |
| 2 | 27.9 | 51.4 | 29.8 |
| 4 | 28.5 | 52.2 | 39.7 |
| 8 | 28.5 | 52.1 | 59.5 |
| 16 | 56.8 | 101.7 | 61.5 |
| 32 | 112.5 | 192.5 | 115.1 |

The staircase (flat from 2 to 8 threads, then doubling) was not investigated; it is consistent with threads sharing one core complex until the scheduler spreads them, but that was not checked.

Filesystem, `harness/bench/disk_bench.sh`, `/dev/nvme1n1p2` ext4, 4 MiB blocks, direct I/O bypasses the page cache, `buffered write` includes `fdatasync`, `cold` read drops the file's cache with `iflag=nocache` first, `warm` read is served from RAM. MB/s are 10^6 bytes per second of aggregate wall time.

| file | streams | direct write | direct read | buffered write | cold read | warm read |
|---|---|---|---|---|---|---|
| 64 MiB | 1 | 2645 | 3010 | 1599 | 1686 | 4330 |
| 64 MiB | 4 | 5209 | 5613 | 3439 | 4385 | 13375 |
| 256 MiB | 1 | 4629 | 4954 | 2565 | 1835 | 10988 |
| 256 MiB | 4 | 6489 | 6910 | 4061 | 5329 | 41891 |
| 1 GiB | 1 | 5600 | 5914 | 3089 | 2153 | 20678 |
| 1 GiB | 4 | 6702 | 7308 | 4475 | 5878 | 44459 |

Each cell is a single short run (0.02 to 1 s); writes of at most 4 GiB may land in the drive's fast cache, so sustained write bandwidth is not established. The drive is rated for about 7 GB/s sequential by the owner; direct reads reached 7.3 GB/s with four streams.

### Not measured: host to device

No tool in this repository or on the host copies between pinned host memory and a card: ROCm utilities are absent (`/opt/rocm/bin` missing), and the stock `peer_bandwidth_benchmark` copies between the first two endpoints only (`runtime/src/iree/hal/driver/amd/cts/peer_bandwidth_benchmark.cc:178`). Host-to-device and device-to-host bandwidth, small-copy latency and the two-card concurrency test are therefore **UNKNOWN** and are specified in `harness/bench/RUN.md`. What can be tested directly and what only by inference:

- one card (ordinal 0 or 3) with a pinned buffer: directly;
- cards 0 and 3 at once: directly, with implied host DRAM traffic of twice the copy rate counted at the DMA read side;
- "RAM feeds four cards": only by inference. The runbook may use ordinals 0 and 3 only. The four-card figure is bounded above by four times the single-card rate, by the measured 192 GB/s host DRAM read rate and by four times 31.5 GB/s = 126 GB/s of PCIe peak, so the claim is feasible on the DRAM side (126 < 192 GB/s) and unproven on the root-complex side.

### Restore against recompute (derived)

Recompute is N divided by 4800 pps (pair) or 3317 pps (one card), a lower bound because attention grows with context (the prefill table above). RAM columns use the stated 10 GB/s and the PCIe 4.0 x16 peak per card (the two cards restore in parallel); NVMe columns read both cards' bytes from one drive at the measured 1 GiB single-stream rates (direct 5.914 GB/s, buffered cold 2.153 GB/s) and at the policy default of 1 GB/s.

Two shards:

| tokens | snapshot per card (MiB) | recompute (s) | RAM 10 GB/s (s) | RAM at PCIe peak (s) | NVMe direct (s) | NVMe cold buffered (s) | disk 1 GB/s (s) |
|---|---|---|---|---|---|---|---|
| 1024 | 180 | 0.2 | 0.02 | 0.01 | 0.06 | 0.17 | 0.38 |
| 4096 | 228 | 0.9 | 0.02 | 0.01 | 0.08 | 0.22 | 0.48 |
| 16384 | 420 | 3.4 | 0.04 | 0.01 | 0.15 | 0.41 | 0.88 |
| 65536 | 1188 | 13.7 | 0.12 | 0.04 | 0.42 | 1.16 | 2.49 |
| 262144 | 4260 | 54.6 | 0.45 | 0.14 | 1.51 | 4.15 | 8.93 |

One card:

| tokens | snapshot (MiB) | recompute (s) | RAM 10 GB/s (s) | RAM at PCIe peak (s) | NVMe direct (s) | NVMe cold buffered (s) | disk 1 GB/s (s) |
|---|---|---|---|---|---|---|---|
| 1024 | 196 | 0.3 | 0.02 | 0.01 | 0.03 | 0.10 | 0.21 |
| 4096 | 292 | 1.2 | 0.03 | 0.01 | 0.05 | 0.14 | 0.31 |
| 16384 | 676 | 4.9 | 0.07 | 0.02 | 0.12 | 0.33 | 0.71 |
| 65536 | 2212 | 19.8 | 0.23 | 0.07 | 0.39 | 1.08 | 2.32 |
| 262144 | 8356 | 79.0 | 0.88 | 0.28 | 1.48 | 4.07 | 8.76 |

Break-even prompt length above which restoring beats recomputing, from `(slot + 16384 N) / bandwidth < N / pps` (pair):

| restore bandwidth | break-even tokens, pair | break-even tokens, one card |
|---|---|---|
| 1 GB/s (policy default for disk) | 894 | 639 |
| 2.153 GB/s (measured, cold buffered read) | 397 | 278 |
| 5.914 GB/s (measured, direct read) | 141 | 98 |
| 10 GB/s (policy default for RAM) | 83 | 58 |

Reading: at every size in the table a restore from RAM at 10 GB/s, and from NVMe at the measured rates, is much faster than recomputing; even the 1 GB/s disk default wins beyond about 900 tokens. The fixed 163.7 MiB slot dominates short snapshots. The measured NVMe read rates are 2 to 6 times the 1 GB/s disk default, and a single cold buffered stream (2.153 GB/s) is the slowest measured path, 2.7 times slower than direct I/O; the policy defaults are conservative, not wrong in direction. The RAM tier's real rate is **UNKNOWN** until the host-to-device runbook measurement.

## Benchmarks

`harness/bench/` holds `loom-benchmark` modules. Each is linked with the real program files, never copies of them, by `harness/bench/compile_all.sh`. Every benchmark was planned (`--dry-run`) and compiled (`--compile-only --target=amdgpu:gfx11-generic`) on the Linux host without a device, all 36 of them successfully.

Bytes and FLOPs per launch are in `harness/bench/report.py` (`WORK`), which `python3 -I harness/bench/report.py --work` prints as the table below. Bytes are the weight or stream bytes that must cross the memory interface; for GEMV and expert kernels they exclude activations of a few kilobytes. FLOPs count multiply-adds as 2.

| benchmark | what it measures | bytes per launch | FLOPs per launch | calls per step |
|---|---|---|---|---|
| `stream_read_{4,16,64,256}mib`, `_1gib` | read-only sweep, one write per workgroup | 4 MiB to 1 GiB | 0 | |
| `stream_copy_{64,256}mib`, `_1gib` | read + write copy | 2 x size | 0 | |
| `dispatch_empty_{1,96,1024,8192}` | empty kernel, N workgroups | 0 | 0 | |
| `dispatch_chain` | read-modify-write of one word; a dependent chain under `--batch-size` | 0 | 0 | |
| `wmma_1536x2304x2048` | program's BF16 WMMA GEMM at the query-projection shape | 38,535,168 | 14,495,514,624 | |
| `wmma_8192x4096x2048` | same kernel at a large shape | 167,772,160 | 137,438,953,472 | |
| `qkv_group_local` | grouped projections, local visit, 8 columns | 10,552,320 | 158,515,200 | 40 |
| `qkv_group_global` | same with the conv projections | 10,699,776 | 159,694,848 | 8 |
| `oproj_decode` | Q8_0 GEMV 2304 x 1536 | 3,760,128 | 56,623,104 | 48 |
| `head_decode_whole` | Q8_0 GEMV 200058 x 2304 | 489,741,984 | 7,374,938,112 | 1 |
| `head_decode_split` | half of it | 244,870,992 | 3,687,469,056 | 1 |
| `rms_norm_decode` | norm, 8 rows | 156,672 | 0 | 49 |
| `gemm_q_prefill` | Q8_0 GEMM 1536 x 2304 x 2048 | 35,217,408 | 14,495,514,624 | 48 per pass |
| `gemm_oproj_prefill` | Q8_0 GEMM 2304 x 1536 x 2048 | 35,217,408 | 14,495,514,624 | 48 per pass |
| `experts_decode_nvfp4_n{1,2,4,8}` | routes, gate_up, down, combine over 8 n distinct experts | 17,915,904 x n | 63,700,992 x n | 44 |
| `experts_decode_q8_n{1,8}` | same with Q8_0 experts | 33,841,152 x n | 63,700,992 x n | 4 |
| `experts_prefill_nvfp4_n2048` | WMMA routes, gate_up, down for 16384 routes | 286,654,464 | 130,459,631,616 | 44 per pass |
| `router_logits_n{1,8,2048}` | router matrix and f16 copy | 1.19 MB to 20.1 MB | 0.59 M to 1.21 G | 48 |
| `ctrl_qkv_decode_{global,local}` | controller down_msg and apply_z, three weight sets | 7,077,888 | 28,311,552 | 4 and 20 |
| `ctrl_ffn_decode` | one weight set | 2,359,296 | 9,437,184 | 24 |

Chained benchmarks (`experts_*`, `ctrl_*`) time all their dispatches together; the per-dispatch split comes from the profile replay described in the runbook.

### Static facts from the compile reports (gfx11-generic, wave32)

From `loom-compile --compile-report=summary` on each captured request, produced by `harness/bench/compile_all.sh`. `gfx11-generic` is the target the program also uses for its `@inkling_rdna3` providers; the exact gfx1100 code is produced only at run time on the device. No kernel reports private memory or spilled storage.

| kernel (benchmark) | VGPR | SGPR | LDS bytes | workgroup | occupancy | code bytes | WMMA instrs |
|---|---|---|---|---|---|---|---|
| `bench_stream_read` | 32 | 16 | 32 | 256 | 100% | 1020 | 0 |
| `bench_stream_copy` | 24 | 14 | 0 | 256 | 100% | 472 | 0 |
| `bench_dispatch_empty` / `_chain` | 0 / 2 | 0 / 4 | 0 | 64 / 1 | 100% | 4 / 56 | 0 |
| `inkling_gemm_wmma_bf16` | 112 to 120 | 30 | 27648 | 256 | 50% | 11552 to 12592 | 16 |
| `inkling_gemm_q8_0` (prefill q, o) | 112 | 30 | 27648 | 256 | 50% | 12144 | 16 |
| `inkling_gemv_attn_group` | 173 | 54 to 55 | 16384 | 256 | 31% | 11104 to 11152 | 0 |
| `inkling_gemv_q8_0` (o, head) | 168 | 30 to 34 | 16384 | 256 | 31% | 5320 to 5396 | 0 |
| `inkling_rms_norm` | 34 | 12 | 32 | 256 | 100% | 1152 | 0 |
| `inkling_experts_routes` | 12 | 20 | 1040 | 128 | 100% | 1040 | 0 |
| `inkling_experts_gate_up` NVFP4 / Q8_0 | 80 / 57 | 54 / 30 | 0 | 128 | 75% / 100% | 9944-10372 / 6268-6620 | 0 |
| `inkling_experts_down` NVFP4 / Q8_0 | 37 / 36 | 46 / 32 | 0 | 128 | 100% | 5416 / 4092 | 0 |
| `inkling_experts_combine` | 9 | 14 to 16 | 0 | 256 | 100% | 412-480 | 0 |
| `inkling_experts_gate_up_wmma`, `_down_wmma` | 192 | 42, 46 | 27648 | 128 | 25% | 13704, 11144 | 32 |
| `inkling_router_logits` | 64 (n=1), 76 | 18, 54 | 0 | 128 | 100%, 75% | 3500, 10116-10124 | 0 |
| `inkling_ctrl_down_msg` | 244 (qkv), 152 (ffn) | 38, 58 | 11520 | 288 | 25%, 37% | 10416-10884, 10644 | 0 |
| `inkling_ctrl_apply_z` | 39 | 38 | 256 | 256 | 100% | 1388-1404 | 0 |

Observations (derived from the table, not from a run): the Q8_0 GEMV and attention-group kernels run at 31 percent occupancy with 168 to 173 vector registers, and the loop controller's first kernel at 25 percent with 244; the decode expert gate_up kernel is at 75 percent. Whether occupancy limits their bandwidth is not known until they are measured against `stream_read_1gib`.

### One compile-time input that is not offline-resolvable

The Q8_0 GEMV family (`inkling_gemv_q8_0`, `inkling_gemv_attn_group`) sizes its grid from `target.execution.unit.count` (`program/lib/inkling/dense_vec.loom:79`). A compile with a generic target has no unit count and fails with "workgroup-count dimension 0 ... is not statically representable". These five benchmarks plan and link offline; to compile them offline `compile_all.sh` accepts `UNIT_COUNT=96`, which substitutes the device-query value (96 compute units) in a scratch copy of the program tree for that one line, leaving the repository's source untouched. On a device the real count is used.

## What could not be authored

- **Attention kernels** (`inkling_attn_prep`, `inkling_attn_tile`, `inkling_attn_post`, and the K/V append): they read a span table with eight-word records, a per-row record of five 64-bit values and a page map, and an arena whose pages follow `program/storage.loom`. `check.generate.fill`, `iota` and `random` cannot produce that structure, and a `check.case` cannot run an authored generator (`check.generate` is only legal inside a scenario trial, and `--compile-only` rejects scenarios). The K/V read cost of attention is proxied by `stream_read_4mib`, `_16mib` and `_64mib`, which are the per-visit K/V bytes of a global visit at about 2k, 8k and 32k positions (2048 bytes per position per visit). Driving the real kernel needs a benchmark-owned initialisation kernel that writes a valid span table, row record and page map; it was not written.
- **Peer exchange** (`inkling_peer_gate`, `_copy`, `_accumulate`): needs two cards with shared ring pools and the flag protocol of `program/kernel/peer_sync.loom:1-70`.
- **Smaller kernels**: `inkling_router_decode`, the head norm and select, embedding, mix states, conv residuals, sampling. They read structured metadata or are one-workgroup kernels; they are listed for a later pass.
- **Per-card shard 1**: the configuration pins shard 0. Shard 1 differs in `heads_first`, `kv_heads_first` and the expert block range and reads the same number of bytes.
- **Compile for exactly gfx1100**: `loom-benchmark --target=amdgpu:gfx1100` compiles the same sources but cannot resolve the unit count, like the generic target.

## UNKNOWN device ceilings

| ceiling | measured by | unlocks |
|---|---|---|
| achievable VRAM read bandwidth | `stream_read_1gib` (and `_256mib`) | memory-bound decode ceiling, percent of ceiling for every GEMV and expert kernel |
| achievable read + write bandwidth | `stream_copy_1gib` | activation traffic, writes |
| cache effect at small footprint | `stream_read_4mib` to `_64mib` against 6 MiB L2 and 96 MiB last-level cache | whether per-visit K/V and small weights are served from cache |
| achievable WMMA throughput | `wmma_8192x4096x2048`, `wmma_1536x2304x2048` | compute-bound prefill ceiling |
| dispatch floor | `dispatch_empty_1` with `--batch-size=1`, then `--batch-size=64` | fixed cost of the roughly 700 launches per step (`docs/HANDOFF.md` cites about 696 hook commands) |
| dependent-dispatch cost | `dispatch_chain` at `--batch-size=64 --input-ring-count=1` | serialisation floor between kernels |
| grid ramp | `dispatch_empty_96` to `_8192` | cost per workgroup wave |
| peer link bandwidth and latency | not measurable with the stock benchmark on cards 0 and 3 (see runbook) | exchange-bound limit; the bytes are 442,368 per token per direction |
| host to device and device to host bandwidth, small-copy latency, two-card concurrency | needs a copy tool that does not exist (see runbook) | K/V restore from RAM |
| distinct experts in real traffic | router counters during serving | whether D(B) is right |
| context of the throughput runs | the benchmark logs | the cross-check rows |
| loom ordinal to PCIe address mapping | device list at start of a run | which cards share a root complex |
