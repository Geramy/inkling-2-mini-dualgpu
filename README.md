# Inkling-2-Mini, tensor-parallel across two AMD GPUs

The Inkling-2-Mini Loom program split across two AMD GPUs and served by
`loom-serve` from hrx-system. The forward pass is Loom source shipped with the
model, so the split lives in its kernels and dispatch.

## Performance

Decode tok/s across all streams, and prefill.

| GPU | cards | 1 stream | 4 streams | 8 streams | prefill |
|---|---|---|---|---|---|
| Radeon Pro W7900 (gfx1100) | 1 | 101.1 | 209.9 | 286.7 | 3,252 pps |
| Radeon Pro W7900 (gfx1100) | 2 | 125.0 | 312.8 | 461.5 | 5,332 pps |
| Radeon AI PRO R9700 (gfx1201) | 2 | 113.7 | 300.5 | — | 6,733 pps |

The W7900 two-card row is the current program. The other rows were measured on
earlier programs and not repeated.

## How it works

Each card holds half the attention heads, half the expert channels and half the
output head. Twice per layer, the cards exchange bf16 partial sums: 96 exchanges
per forward pass.

loom-serve passes the ring to the program as `loom.shards`, `loom.shard` and
`loom.sampling_decomposable`.

Serving adds:

- **Router:** `loom-router` in front of several loom-serve replicas.
- **Separate pools:** a model pool and a separate fixed K/V pool per card.
- **K/V parking:** idle conversations are parked oldest-first to RAM and then
  disk, and restored when they return.
- **Restarts:** conversations survive a restart of the service.

`docs/SERVICE.md` has the configuration and commands.

## Getting loom-serve and loom-router

Both tools come from hrx-system. The features above are pull requests against
[ROCm/hrx-system](https://github.com/ROCm/hrx-system), and each PR's branch is
in the fork [Geramy/hrx-system](https://github.com/Geramy/hrx-system).

Build from `loom-serve-kv-pools-parking`, the top of the stack. It carries every
loom-serve change below. Then add the `loom-router` branch for the router.

| PR | branch on Geramy/hrx-system | adds |
|---|---|---|
| #3577, #3579, #3578, #3580 | `amd-peer-atomics` → `text-shard-ring` | the tensor-parallel ring |
| #3603 | `loom-serve-ring-packet-agreement` | cards seat the same rows each step |
| #3604 | `loom-serve-ring-uncached-pools` | uncached ring pools |
| #3605 | `loom-serve-kv-spill` | K/V spill to RAM and disk |
| #3606 | `loom-serve-nonspecial-tokens` | chat markers in decoded text |
| #3607 | `loom-serve-ring-checkpoints` | checkpoints across both cards |
| #3608, #3609 | `loom-serve-kv-eviction`, `loom-serve-spill-io-off-owner` | parking policy, spill I/O off the ring thread |
| #3613 | `loom-serve-kv-pools-parking` | separate pools, parking, restart restore |
| #3612 | `loom-router` | `loom-router` |

```bash
git clone -b loom-serve-kv-pools-parking https://github.com/Geramy/hrx-system
cd hrx-system
bazelisk build --linkopt=-fuse-ld=lld --host_linkopt=-fuse-ld=lld \
  //loom/src/loom/tools/loom-serve:loom-serve
git fetch origin loom-router && git checkout FETCH_HEAD
bazelisk build --linkopt=-fuse-ld=lld --host_linkopt=-fuse-ld=lld \
  //loom/src/loom/tools/loom-router:loom-router
```

Copy both binaries to `~/tp/`. Then install the deployment with
`bash deploy/gfx1100/install.sh` for W7900, or `deploy/gfx1201/install.sh` for
R9700.

## Layout

    program/   the tensor-parallel program (source of record)
    package/   weights.loom, model.json and the rest of the served package
    deploy/    per-GPU device, deployment, router and systemd files
    harness/   correctness and K/V tests, benchmarks, scope checker
    docs/      SERVICE.md, HANDOFF.md, measurements

`git diff upstream main -- program` shows the split against the single-card
program.

## Known limits

- **Speed target:** about 570 tok/s at 8 streams and 7,800 pps on two cards,
  which is 80% of the derived ceiling (`docs/CEILING.md`). Not yet reached.
- **Interrupted generation:** generation still running when the service stops
  is lost. Idle conversations are kept.
