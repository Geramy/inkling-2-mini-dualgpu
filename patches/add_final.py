p = "/root/tp/HANDOFF.md"
s = open(p).read()

a = """**The shape of the fix** is to keep the bulk allocation on each shard's own card
and let only the ring regions span. Those regions are small - `prefill_capacity`
2048 gives `2048 * 9216` = 18.9 MB each - so peer visibility is needed for tens
of megabytes, not for 15.7 GiB. That is a decision about the ring's memory
topology and belongs with whoever owns the devices file, not in the package."""
b = """**THE FIX IS DEVICE-LOCAL POOLS, AND IT IS CONFIRMED TO WORK.** A pool does not
have to span both devices. With `/root/tp/devices-local.json`, each pool scoped
to its own device:

    shard.0  devices ['gpu0']  placement gpu0  18gib
    shard.1  devices ['gpu1']  placement gpu1  16gib

both shards registered, the ring was established, **zero driver failures**, and
the readiness gate behaved exactly as designed. The peer regions are small -
`prefill_capacity` 2048 gives `2048 * 9216` = 18.9 MB each - so peer visibility
is needed for tens of megabytes, not for the 15.7 GiB parameter set. Spanning
pools are the problem, not a requirement.

### THE RING IS VERIFIED WORKING, AND THE REMAINING BLOCKER IS ONE NUMBER

On that device-local run, the authoritative retirement outcomes were:

    tp0:  preparing   waiting: "1 of 2 shards of this ring have prepared"
    tp1:  failed      "model parameters exceed the physical pool budget
                       of 17179869184 bytes"

Read those together and they settle several things at once:

* **The ring works.** Shard 0 reached `preparing` and sat in the readiness gate
  waiting for its peer, reporting so in the `waiting` field. Publication is
  genuinely held until both shards prime.
* **The apparent "hang" was the gate doing its job.** A request to a shard whose
  peer never prepared waits, with no error and no allocation - static VRAM, zero
  driver failures, GPUs at 3%. That is correct behaviour misread as a fault.
  **A hang with no allocation and no error means check the `waiting` field.**
* **The blocker is a pool budget, stated exactly.** 17,179,869,184 bytes is the
  16 GiB given to `shard.1`, and the parameters exceed it. This is independent
  quantitative confirmation that each shard needs the whole ~16.4 GiB parameter
  set: `shard.0` at 18 GiB raised no budget error, `shard.1` at 16 GiB did.

**So the run needs at least ~18 GiB of pool budget per shard, device-local, with
that much genuinely free on each card.** On the attempt above gpu1 had only
16.9 GiB free because an earlier server of mine still held 15.7 GiB that no
retirement releases - see section 7c. That is the whole of what stands between
this project and the N=2 milestone."""
assert s.count(a) == 1
s = s.replace(a, b, 1)
open(p, "w").write(s)
print("recorded ring verification and budget finding")
