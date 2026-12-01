p = "/root/tp/HANDOFF.md"
s = open(p).read()

a = """### Ring pools span BOTH devices, so one full card blocks both shards"""
b = """### THE WEIGHT SET IS NOT SHARDED, AND THAT IS WHAT BLOCKS ARM C

This was discovered on the first arm C attempt against a primed ring on a clean
box, and it is the most consequential thing in this section.

**What is split in this project is COMPUTE and the KV CACHE, not the stored
parameters.** `@prepare_weight` in `pkg-tp/weights.loom` returns `0` for every
key except `.attn_output.weight`, which is the one tensor given a real per-card
slice through `declare_slice`. Every other weight tensor is still uploaded whole
to every card.

Measured on a two-shard registration with `context_capacity: 32768`:

    shard 1, placed on gpu1:  15,735 MiB committed on card2
    shard 0, placed on gpu0:     183 MiB committed on card0, then failed

15.7 GiB is essentially the whole 16.4 GiB parameter set. So **each shard needs
the full weight set on its own card**, and the per-card saving from tensor
parallelism so far is the KV cache plus one attention tensor - not the weights.

**Why that kills the run on this devices file.** Because each ring pool spans
both devices (next subsection), both shards' 15.7 GiB uploads can be placed on
the same card: 2 x 15.7 = 31.4 GiB against a 32.5 GiB card, and the fabric
allocator fails with

    iree/hal/driver/amd/fabric/memory.c:538: RESOURCE_EXHAUSTED;
      [memory_create] libamdf ERRNO status 0x0000000C

with no loom-level diagnostic and an EMPTY error string on the failed model's
retirement. The only signal is the driver event in the log.

**Why no one hit this earlier:** the service-side ring tests committed only
about 67 MiB, so the pool budget was never binding and the span never mattered.
A run with real weights is the first thing to exercise it.

**The shape of the fix** is to keep the bulk allocation on each shard's own card
and let only the ring regions span. Those regions are small - `prefill_capacity`
2048 gives `2048 * 9216` = 18.9 MB each - so peer visibility is needed for tens
of megabytes, not for 15.7 GiB. That is a decision about the ring's memory
topology and belongs with whoever owns the devices file, not in the package.

### Ring pools span BOTH devices, so one full card blocks both shards"""
assert s.count(a) == 1
s = s.replace(a, b, 1)
open(p, "w").write(s)
print("added weight-set finding")
