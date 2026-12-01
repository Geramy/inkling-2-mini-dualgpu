p = "/root/tp/HANDOFF.md"
s = open(p).read()

a = """### Ring pools span BOTH devices, so one full card blocks both shards"""
b = """### ARM C's CURRENT BLOCKER: THE PEER REGIONS LACK STORAGE USAGE

On the first run with every precondition satisfied - clean cards at 32,566 MiB
free each, one server, device-local pools at 18 GiB, zero driver failures, both
shards registered - the shard that executed first failed with:

    requested usage was not specified when the buffer was allocated;
    buffer allows , operation requires one of STORAGE

Note that the allowed-usage list renders **empty**. A buffer with no usage mask
at all was handed to a dispatch that binds it as storage.

**This is not fixable from the package.** The model declares a storage root as
`@storage(%bytes: i64, %alignment: i64) -> (i32)` - size and alignment only,
with no usage parameter anywhere - and fetches it as
`@buffer(%ordinal: i32) -> (hal.buffer)`. The service's own
`loom_runtime_storage_adoption_t` carries only `.ordinal` and `.buffer`, with no
usage field. So usage is determined entirely where the three ring regions are
allocated, in `loom_serve_shard_ring_regions`
(`serve/server/model_registration.c:1014`).

**Where to look.** That function allocates three regions - published, consumed
and flags - through two `iree_hal_pool_allocate_buffer` calls. The STORAGE
validation just above it, at `model_registration.c:988-991`, covers only
`ring->flags`:

    iree_hal_pool_validate_family_usage(
        loom_runtime_pool_storage(ring->flags), ...,
        IREE_HAL_BUFFER_USAGE_STORAGE)

with a comment explaining that the ordering word is bound by the card's own
dispatches. **The published and consumed regions are bound by the model program
exactly the same way** - `dispatch/layer.loom` passes them to
`@inkling_peer_reduce`, which views and accumulates through them - so they need
the same usage and the same validation. The flags region was given both; the
other two appear not to have been.

**Why it looked shard-specific.** Across three attempts the failing shard varied
with whichever one got furthest: shard 1 reached `ready` without executing a
step, and the failure surfaced on the shard that ran first and bound the adopted
region. It is not a shard-0 bug.

### Ring pools span BOTH devices, so one full card blocks both shards"""
assert s.count(a) == 1
s = s.replace(a, b, 1)
open(p, "w").write(s)
print("recorded the STORAGE usage blocker")
