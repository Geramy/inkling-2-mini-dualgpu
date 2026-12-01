# Inkling-2-Mini across two RDNA4 GPUs

Tensor-parallel split of Inkling-2-Mini (MoE, `inkling2_loop`) across two AMD
Radeon AI PRO R9700 cards — gfx1201, 32,624 MiB each — served through
`loom-serve` on the Loom / hrx-system stack.

Everything here is the split itself: a chain of patch scripts that rewrite the
model package's `.loom` program, the descriptors that deploy it, and the
harnesses used to measure and verify it. The model's own program and its weights
are not included — they belong to the distributed package, not to this repo.

## What works

Four concurrent agents on two cards, fired simultaneously with no admission
spacing, every response correct against a per-row oracle, three consecutive
runs. Both shards produce byte-identical prefill plans, which is the mechanism
rather than the outcome.

```
rows: 4   context_capacity: 262144   shards: 2
store.0 / store.1  29gib      ring.0 / ring.1  64mib
```

| | per card |
|---|---|
| fixed cost (weights + transient) | 12,133 MiB |
| KV per context position | 16 KiB |
| positions available | 1,311,424 |
| 4 agents x 262,144 tokens | fits, 4.0 GiB spare |

KV pages commit lazily, so over-subscribing context does not fail at
registration — it fails mid-conversation when the pages are touched.

## What it costs

Measured with every timed round gated on a correctness oracle first:

| | two cards | one card | ratio |
|---|---|---|---|
| prefill | 5,444 pp/s | 4,927 pp/s | 1.10x |
| single-stream decode | 89.9 tok/s | 105.0 tok/s | **0.86x** |
| 2 concurrent | 153.4 tok/s | 159.6 tok/s | 0.96x |
| 4 concurrent | 254.1 tok/s | 244.5 tok/s | 1.04x |
| resident | 13,479 MiB/card | 18,511 MiB | |

**This is a capacity win, not a speed win.** Single-stream decode is about 14%
*slower* on two cards. The reason is not the cross-card exchange — 96 reduces
per forward pass at ~8.83 us is ~0.85 ms of an 11.11 ms step — it is that the
split exists in the *indexing* but not in *residency*: `attn_q`, `attn_k`,
`attn_gate` and `attn_rel` are declared at full width on both cards, so each
card still streams the whole tensor every token even though it only computes its
own heads. Only `attn_output.weight` carries a per-card extent. Residency
confirms it independently: ~5 GB of a 17.6 GB model is actually split.

Decode is weight-bandwidth-bound, so halving the bytes read per token is the
only thing that can move it. That work is open.

## How the split is built

`patches/rebuild.sh` regenerates the package's program from a pristine copy plus
each patch in order. The chain splits, in sequence: expert blocks, attention
heads, KV heads, the fused QKV projection, the output projection, weight
residency, then inserts the two cross-card reduce points and the peer exchange.

Each script is a single exact-anchor rewrite that fails loudly if its anchor has
moved, so a package update surfaces as a failed patch rather than a silent
mis-edit.

Three defects found in that chain are worth reading as cautionary tales, since
all three were invisible to single-card testing:

- **`fix_downwmma_patch.py`** — a software-pipelined K loop was narrowed to each
  card's expert blocks while its preload still fetched block 0 and its prefetch
  clamp still named the model's 18. Card 0 was *accidentally* correct because its
  first block is zero.
- **`fix_peer_coherence_patch.py`** — the exchanged payload was written with
  ordinary stores while its announcing flag was a system-scope release, so the
  handshake sequenced correctly and still handed over stale bytes.
- **`gate_exit_patch.py`** — a bounded wait had been rewritten as a counted
  `scf.for`, which has no break, so the limit stopped being a deadline and became
  a fixed cost on all 192 gates per forward pass.

## Harnesses

`harness/` holds the probes. The ones worth keeping:

- `distinct_probe.sh` / `len_fanout.sh` — concurrent requests with **distinct**
  prompts and a per-row oracle. Identical prompts cannot detect a bug that
  permutes or mixes rows; they score it as a pass. Use distinct *lengths* too, so
  a permutation is visible in a plan trace.
- `perf_probe.sh` — throughput with every timed round gated on its oracle before
  the number counts.
- `pp_probe.sh` — prefill rate by subtracting two prompt lengths at
  `max_tokens=1`, so decode and fixed overhead cancel.
- `tp-up.sh` / `tp-down.sh` — bring the two-card server up and down.

`docs/HANDOFF.md` records every measurement and every refuted hypothesis,
including the ones that cost the most time.

## Open work

- Halve the per-token weight reads: slice `attn_q` / `attn_k` / `attn_v` /
  `attn_gate` / `attn_rel` residency per card. Target is >= 1.85x one card.
- Split the unfused QKV route above 8 tokens — every prefill takes it and it
  computes all 24 heads on **both** cards.
- `attn_prep.loom` has no split at all and recomputes all 8 KV heads per card.
- `sampling_decomposable` must stay off: it splits the 200,058-row vocabulary
  with no logits combine, and the sampler still scans the whole range.
- N=4: the ordering half of the exchange is N-general, the accumulation half is
  built for exactly one peer.

## Upstream

The serving and runtime layers this depends on are proposed to
[ROCm/hrx-system](https://github.com/ROCm/hrx-system) as a four-part series:
device-pinned atomics, a device-group cross-device exchange, deployment-level
device groups and ring pools, and the tensor-parallel text service.
