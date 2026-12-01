p = "/root/tp/HANDOFF.md"
s = open(p).read()

anchor = "--------------------------------------------------------------------------------\n## 8. OPEN ITEMS"
new = """--------------------------------------------------------------------------------
## 7b. THE DESCRIPTOR PATH: TWO DISJOINT HALVES, AND THE ONE THAT UNIFIES THEM

**This is the single most important operational fact in the project and it was
discovered late.** There are two ways to express a sharded deployment, they
exercise disjoint halves of the system, and only one of them is correct.

**The bypass path (WRONG for anything sharded).** Hand-authoring
`inkling.shards` and `inkling.shard` inside `definition.options`. The service's
configuration layer then sees `shard_count = 0`, so there is **no ring, no
qualification, no placement guard, no prime-to-zero and no readiness gate.** The
service treats it as a whole-model deployment and passes the identity straight
through to the package.

The package registers and runs on this path, which is why it was used for
eleven gates and for the arm A and arm B timings — and those remain valid,
because at one shard the reduce is absent and the arms were deliberately
structural. But **the reduce cannot work here.** The handshake polls ordering
words in ordinal 2, and on this path nothing ever reserves or zeroes them, so
the dispatch spins on whatever those pages happened to contain. **There are no
ordering words at all, not merely unprimed ones** — which is exactly why a wrong
initial value presents as a hang rather than an error.

**The unified path (CORRECT).** Top-level `shards` and `shard`, siblings of
`name`, `definition`, `model`, `device` and `pool`. The service synthesizes the
`inkling.*` members into the options object itself, so `prepare.loom` sees the
same object it already parses, while the service also builds the ring, qualifies
placement, reserves the regions and primes the words. One descriptor drives both
halves.

**THE TRAP: adding the top-level fields is not enough — the `definition.options`
block must be DELETED at the same time.** A deployment that both sets
`shards >= 2` and authors the reserved members is rejected at parse:

    configuration.c:164: INVALID_ARGUMENT; model options cannot author the
      service-owned shard key 'inkling.shards'

So the obvious incremental edit fails before anything loads. The conversion is:

    definition.options "inkling.shards": 2             ->  top-level "shards": 2
    definition.options "inkling.shard": i              ->  top-level "shard": i
    definition.options "inkling.sampling_decomposable" ->  top-level "sampling_decomposable": 1
    ...and the entire options block removed

Working pairs: `/root/tp/deploy-ring-s0-service.json` and
`deploy-ring-s1-service.json` (pkg-tp, context_capacity 32768), or
`/root/tp-shard0.json` and `/root/tp-shard1.json` (pkg-stable, lean), both with
`/root/tp-devices.json`.

### The placement guard: shards must be on distinct devices

A two-shard deployment with both shards on one device is refused:

    shards 0 and 1 are both required onto allocation domain 3, so one would
    read the other locally instead of over the link

That is correct behaviour and it forecloses the obvious workaround when one card
is full. **Arm C requires two genuinely distinct devices; there is no
single-card fallback.**

### Capacity agreement between the two descriptors

`prefill_capacity` defaults from the preset to 2048, making each ring region
`2048 * 9216` = 18.9 MB rather than the 4.7 MB the lean descriptors reserve.
Harmless at these budgets, but **both shards must agree on the extent or
`regions` rejects the second one.** If you change capacities, change both
descriptors identically.

Also: unsharded weights are 16.4 GiB, so a pool budget below that will bind
whenever residency is not active on a run, and the resulting resource-exhausted
registration looks like a correctness problem rather than a budget one.

--------------------------------------------------------------------------------
## 7c. A STANDING HAZARD: SERVERS CANNOT BE STOPPED

**`kill` and `pkill` are unavailable on this box, and there is no HTTP endpoint
that releases a pool** - `/v1/pools`, `/pools`, `/v1/devices` and `/admin` all
return 404. Unregistering a model returns its weights, KV pool and workspace,
but **pool reservations are taken at server startup for the lifetime of the
process** and unregistering does not touch them.

Therefore **every server started is a permanent resource commitment**, and a
server started with a large pool budget spanning both devices is an irreversible
one. This is how gpu1 reached 31.2 GiB of 32.6 GiB used with no models
registered anywhere: accumulated startup reservations, including a server with
two 20 GiB spanning pools and another with two 10 GiB spanning pools.

Rules that follow, learned by getting them wrong:

* **Reuse one server.** Do not start a fresh one to vary a descriptor; only a
  change of devices file requires a new process.
* **Use the smallest pool budget that works**, and prefer pools scoped to one
  device over pools spanning both.
* Before starting a server, read
  `/sys/class/drm/card{0,2}/device/mem_info_vram_used` against
  `mem_info_vram_total` and decide whether the reservation is affordable
  permanently, not just now. Note the DRM numbering: `card0` is `amdgpu://0`
  and **`card2`** is `amdgpu://1`; there is no `card1` counter.

"""
assert s.count(anchor) == 1
s = s.replace(anchor, new + anchor, 1)
open(p, "w").write(s)
print("added sections 7b and 7c")
