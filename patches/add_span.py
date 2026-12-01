p = "/root/tp/HANDOFF.md"
s = open(p).read()

a = """### Capacity agreement between the two descriptors"""
b = """### Ring pools span BOTH devices, so one full card blocks both shards

In `/root/tp-devices.json` each pool lists `devices: ["gpu0", "gpu1"]` and uses
`placement` only as a hint:

    shard.0  devices ['gpu0','gpu1']  placement gpu0  20gib
    shard.1  devices ['gpu0','gpu1']  placement gpu1  20gib

That span is what makes the peer regions mutually addressable, so it is not
incidental - but it means **a pool placed on an empty card still needs headroom
on the other one.** An arm C attempt with gpu0 completely free (32,204 MiB) and
gpu1 nearly full (908 MiB) failed anyway, with 80 events of

    iree/hal/driver/amd/fabric/memory.c:538: RESOURCE_EXHAUSTED;
      [memory_create] libamdf ERRNO status 0x0000000C

the first appearing at log line 3, i.e. at startup rather than at inference.

So freeing one card is not enough for a two-shard run. **Both cards need
headroom, and the budget that matters is the per-pool one on the scarcer card.**

### A status surface that misleads during exhaustion

In that same attempt both shards appeared in `/v1/models` as serving for over a
hundred seconds while those 80 allocation failures were accumulating, and a
later query showed one shard `ready` and the other vanished. **Presence in
`/v1/models` is not evidence that a shard is healthy.** Read the log, and read
the unregister outcome; see section 2.

### Capacity agreement between the two descriptors"""
assert s.count(a) == 1
s = s.replace(a, b, 1)
open(p, "w").write(s)
print("added pool-span and status-surface findings")
