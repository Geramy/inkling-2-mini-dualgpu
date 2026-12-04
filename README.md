# Inkling-2-Mini, tensor-parallel across two AMD GPUs

A tensor-parallel split of the Inkling-2-Mini Loom program across two AMD cards,
served by `loom-serve` from the hrx-system stack. It runs on two hosts:

- **R9700:** Radeon AI PRO R9700 cards (gfx1201).
- **W7900:** four Radeon Pro W7900 cards (gfx1100). This host serves two
  replicas, each a two-card ring, behind `loom-router`.

The model's forward pass is Loom source shipped with the model, not compiled
code. The split is therefore implemented by editing those kernels and the
dispatch that drives them.

## Layout

    program/        the tensor-parallel program. This is the source of record.
    package/        the rest of the served package (weights.loom, model.json, ...).
    harness/        probes, correctness and K/V tests, benchmarks, the scope checker.
    deploy/gfx1100/ the W7900 host: two replicas, loom-router, systemd units.
    deploy/gfx1201/ the R9700 host: two replicas, loom-router, systemd units.
    docs/           SERVICE.md (start, stop, configure), HANDOFF.md, measurements.

The single-card program the split was derived from is on the `upstream` branch:

    git diff upstream main -- program

Two files are new: `kernel/peer_sync.loom`, the cross-card exchange, and
`kernel/weight_slice.loom`, the per-card weight residency slice.

## What the split does

Each card owns half the attention heads, half the expert channels and half the
output head. The two cards exchange partial sums twice per layer visit, which
is 96 exchanges per forward pass over 48 visits.

Each card pushes its bf16 partial into its peer's uncached exchange region. The
cards then agree on the step through system-scope counters, and both reduce
identical inputs.

The sampling head is split too: each card scores half the vocabulary, and the
cards exchange the result for every sampling mode.

loom-serve publishes the ring's options to the program as `loom.shards`,
`loom.shard` and `loom.sampling_decomposable`. The program and `weights.loom`
read those names.

## Serving

`docs/SERVICE.md` has the commands and the full configuration. In brief, on the
W7900 host:

- **Endpoint:** clients call `http://<host>:8000/v1/chat/completions` with model
  `inkling-2-mini`. Streaming (`"stream": true`, server-sent events) works
  through the router.
- **Router:** `loom-router`, configured by `deploy/gfx1100/router.json`, probes
  each replica's `/v1/status` and places requests by reported load and by
  model. It keeps sessions and checkpoints on the replica that holds them.
- **Context:** 262,144 tokens, 8 rows per replica, and up to 128 queued
  requests. Requests beyond capacity wait; they do not fail.
- **Memory:** each card has a 12 GiB model pool for weights and workspace, and
  a separate 30 GiB fixed pool (`state_pool`) for K/V. Neither pool can take
  memory from the other.
- **K/V parking:** when the K/V pool is full, the oldest idle conversation is
  parked to host RAM (`spill_ram_bytes`, 40 GB per deployment). Past that, the
  oldest parked conversations go to disk (`spill_directory`,
  `spill_disk_percent` or `spill_disk_bytes`, and `spill_file_prefix`). A
  returning conversation, named or not, is restored rather than recomputed,
  and so is the prompt it shares with an earlier one.
- **Restarts:** a clean stop writes every idle conversation to disk, and the
  next start restores them.

These serving features are in hrx-system pull requests against ROCm/hrx-system:

| PRs | What they add |
|---|---|
| #3577, #3579, #3578, #3580 | the tensor-parallel ring |
| #3603 to #3609 | ring agreement, uncached ring pools, disk spill, nonspecial tokens, ring checkpoints, spill I/O |
| #3613 | separate model and K/V pools, parking, restart restore |
| #3612 | `loom-router` |

## Measured, correctness-gated

All figures are two-card absolutes on the W7900 host, measured on 2026-12-03 on
cards 0 and 3 with the program on `main`.

**Speed:**

| | |
|---|---|
| decode, 8 streams | 461.5 tok/s |
| decode, 1 stream | 125.0 tok/s |
| prefill | 5,332 pps |

**Correctness and K/V:**

| test | result |
|---|---|
| 64 concurrent users through the router, both replicas, second turn resent without reasoning text | 64/64 correct on both turns, none answered with another user's number, none failed; 291,645 of 297,878 second-turn tokens restored from parked K/V |
| 8 users with prompts of 50k to 256k tokens at a 262,144-token context | 8/8 correct on both turns |
| 16 conversations parked to disk, service stopped and restarted, then all returned | 16/16 correct, 250,878 of 251,166 tokens restored, none recomputed |

On the R9700 pair, an earlier program measured 6,733 pps prefill and 113.7 tok/s
at 1 stream, with 12.3 GiB of resident weights per card. It has not been
re-measured with the current program.

Every speed figure is gated on six fixed prompts whose answers must be
byte-identical to the reference. `harness/kvtest.py` plants a distinct number in
each user's context and checks that every user gets back its own.

## Known limits

- **W7900 host resets.** The W7900 host has hard-reset during and between
  workloads; the reset reason is a data fabric sync flood. Cards 1 and 2 have
  also left the PCIe bus. A bug report is filed with AMD, and the host boots
  with `amdgpu.runpm=0`.
- **Ring failure.** When one shard of a ring fails, its peers stop at their
  next turn. A pass a peer had already submitted still runs on a poisoned step.
- **Interrupted generation.** Generation still running when the service stops
  is lost. Idle conversations are kept.
- **Speed target not reached.** The target is 80% of the measured bandwidth and
  compute ceiling, about 570 tok/s at 8 streams and 7,800 pps, both derived from
  that ceiling. See `docs/CEILING.md`.
