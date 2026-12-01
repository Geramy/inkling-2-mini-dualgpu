# Inkling-2-Mini, tensor-parallel across two RDNA4 GPUs

A tensor-parallel split of the Inkling-2-Mini Loom program for two AMD Radeon
AI PRO R9700 cards (gfx1201), served by `loom-serve` from the hrx-system stack.

The model's forward pass is Loom source shipped with the model, not compiled
code, so the split is implemented by editing those kernels and the dispatch
that drives them.

## Layout

    program/           the tensor-parallel program. This is the source of record.
    program.upstream/  the single-card program it was derived from, unmodified.
    harness/           probes, the acceptance gate, and the static scope checker.
    deploy/            device and deployment descriptors for one and two cards.
    docs/              measurements and operating notes.

`program/` is what runs. To see the split, diff the two trees:

    diff -ru program.upstream program

23 files differ and two are new: `kernel/peer_sync.loom`, the cross-card
exchange, and `kernel/weight_slice.loom`, the per-card weight residency slice.

## What the split does

Each card owns half the attention heads, half the expert channels and half the
output head, and the two exchange partial sums twice per layer visit — 96
exchanges per forward pass over 48 visits. The exchange publishes a bf16 partial
into a double-buffered region, raises a counter with a release store, waits on
its peer's counter, then sums its own published value with the peer's so both
cards reduce bit-identical inputs.

## Measured, correctness-gated

| | now | ×cards |
|---|---|---|
| prefill | 6,733 pps | 1.37× |
| decode, 1 stream | 113.7 tps | 1.08× |
| decode, 2 streams | 185.3 tps | 1.16× |
| decode, 4 streams | 300.5 tps | 1.22× |

Resident weights 12.3 GiB per card against 18.1 GiB on one card.

Every figure is gated on a per-row oracle: four concurrent prompts of distinct
lengths with distinct unambiguous answers, checked on both shards before any
timing is allowed to count. `harness/gate185.sh` runs it.

## Known limits

- Six or more concurrent streams stall at two cards while one card scales to
  eight cleanly. Under investigation.
- The peer link reaches 22.8 GiB/s on this machine, about 45% of what PCIe 5.0
  x16 can carry after encoding, and the copy runs as a shader rather than on a
  DMA engine.
