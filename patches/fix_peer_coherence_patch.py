"""Gives the exchanged payload the same coherence as the flag that announces it.

The handshake in peer_sync.loom is correct: a release store raises this card's
PUBLISHED word, and the peer's wait acquires it before reading. But the partial
itself was copied with an ORDINARY store and read back with an ORDINARY load,
so:

  - the producer's bytes may sit dirty in its own L2, which a peer reading
    through the aperture does not see, and a release on the FLAG writes back
    the flag, not the payload;
  - the consumer may hold a stale cached line for the payload range, and an
    acquire on the flag orders its read without invalidating that line.

The result is a protocol that sequences correctly and still delivers a previous
step's partial. It is invisible at one row (small payload), invisible whenever
every row carries identical bytes (stale equals fresh), and it does not respond
to the await bound, because the ordering was never what was wrong. With several
rows of differing content it mixes one request's hidden state into another's.

The same kernel pattern is already written correctly elsewhere in the tree -
runtime/src/iree/hal/driver/amd/cts/peer_read_i32.loom reads a peer's buffer
with view.load<volatile> {cache_scope = system, cache_temporal = bypass} - so
this restores the coherence the probe always had and the production exchange
never did.

Unsharded runs do not contain these launches at all (the dispatch guards both
reduce points on inkling.shards), so byte-identity at one shard is unaffected.
"""
import sys

path = sys.argv[1] + "/kernel/peer_sync.loom"
src = open(path).read()


def sub(old, new):
    global src
    if src.count(old) != 1:
        raise SystemExit("anchor %d/1:\n%s" % (src.count(old), old[:240]))
    src = src.replace(old, new, 1)


# --- producer: write the payload back to where the peer reads from ----------
sub(
"""    %value = view.load %from[0] : view<1xf32> -> f32
    view.store %value, %to[0] : f32, view<1xf32>""",
"""    %value = view.load %from[0] : view<1xf32> -> f32
    // Written back to the point the peer reads from, before the release store
    // that advertises it. A release on the flag publishes the flag; it does not
    // flush this payload out of this card's L2.
    view.store %value, %to[0] {cache_scope = system, cache_temporal = writeback} : f32, view<1xf32>""")

# --- consumer: read the peer's bytes, not a stale local line ----------------
sub(
"""    %a = view.load %mine[0] : view<1xf32> -> f32
    %b = view.load %theirs[0] : view<1xf32> -> f32""",
"""    %a = view.load %mine[0] : view<1xf32> -> f32
    // Bypasses this card's caches for the peer's region: the acquire on the
    // flag orders this read but cannot invalidate a line this card already
    // holds for the payload range.
    %b = view.load<volatile> %theirs[0] {cache_scope = system, cache_temporal = bypass} : view<1xf32> -> f32""")

open(path, "w").write(src)
print("patched kernel/peer_sync.loom (exchanged payload now system-coherent, like its flag)")
