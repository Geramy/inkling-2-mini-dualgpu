"""Temporary measurement hook: separates the reduce's launch cost from its wait cost.

inkling.peer_mode
  0  the reduce points are absent - the split compute alone
  1  the full six-launch structure runs but the two waits return immediately,
     so the copy, the accumulate and all six launches are paid and no
     cross-card waiting is. Runs on ONE card, because nothing waits for a peer.
  2  the real thing

  mode 1 minus mode 0  =  launch overhead plus copy plus accumulate
  mode 2 minus mode 1  =  what the waiting itself costs

Mode 1 is the arm that needs no peer, which is the point: the structure's
affordability and the link's speed are different questions and conflating them
would let a cheap link hide an expensive structure or the reverse.

Reverted after measuring. Default is 2, so a build that forgets to set it gets
the real protocol rather than a silently incomplete one.
"""
import sys

root = sys.argv[1]


def patch(rel, edits):
    path = root + "/" + rel
    src = open(path).read()
    for edit in edits:
        old, new = edit[0], edit[1]
        want = edit[2] if len(edit) > 2 else 1
        if src.count(old) != want:
            raise SystemExit("%s: anchor %d/%d:\n%s"
                             % (rel, src.count(old), want, old[:200]))
        src = src.replace(old, new, want)
    open(path, "w").write(src)
    print("patched %s" % rel)


DECL = ('config.decl @inkling.peer_mode : '
        '%value: index where [range(%value, 0, 2)]\n\n')

# --- the gate kernel skips its waits below mode 2 ---------------------------
patch("kernel/peer_sync.loom", [
    ("config.decl @inkling.shard : %value: index where [range(%value, 0, 7)]",
     DECL + "config.decl @inkling.shard : %value: index where [range(%value, 0, 7)]"),
    ('''  %is_wait_consumed = index.cmp eq, %mode_in, %c0 : index''',
     '''  // Below mode 2 the waits are skipped so the launches can be timed alone.
  %peer_mode = config.get @inkling.peer_mode : index
  %waits_live = index.cmp eq, %peer_mode, %c2 : index
  %wait_consumed_sel = index.cmp eq, %mode_in, %c0 : index
  %is_wait_consumed = scalar.andi %wait_consumed_sel, %waits_live : i1'''),
    ('''  %is_wait_published = index.cmp eq, %mode_in, %c2 : index''',
     '''  %wait_published_sel = index.cmp eq, %mode_in, %c2 : index
  %is_wait_published = scalar.andi %wait_published_sel, %waits_live : i1'''),
])

# --- the dispatch omits the reduce entirely at mode 0 -----------------------
patch("dispatch/layer.loom", [
    ("config.decl @inkling.shards : %value: index where [range(%value, 1, 8)]",
     DECL + "config.decl @inkling.shards : %value: index where [range(%value, 1, 8)]"),
    ('''  %shards = config.get @inkling.shards : index
  %sharded = index.cmp ugt, %shards, %k1 : index''',
     '''  %shards = config.get @inkling.shards : index
  %many = index.cmp ugt, %shards, %k1 : index
  %peer_mode = config.get @inkling.peer_mode : index
  %reduce_on = index.cmp ugt, %peer_mode, %k0 : index
  %sharded = scalar.andi %many, %reduce_on : i1'''),
])
print("done")
