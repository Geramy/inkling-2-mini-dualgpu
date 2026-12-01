"""Zeroes one per-card origin to find which consumer faults on shard 1.

Not a fix. Forcing an origin to zero gives wrong output on purpose; the test is
whether the GPU page fault disappears, which names the origin whose consumer
expects a global or zero base.
"""
import sys
which = sys.argv[1]
p = "/root/tp/pkg-tp/program/prepare.loom"
s = open(p).read()
subs = {
    "kv":    ("  %kv_first = scalar.muli %shard, %kv_count : i64",
              "  %kv_first = scalar.muli %no_block, %kv_count : i64"),
    "heads": ("  %query_first = scalar.muli %shard, %query_count : i64",
              "  %query_first = scalar.muli %no_block, %query_count : i64"),
}
if which not in subs:
    raise SystemExit("unknown origin %s; have %s" % (which, list(subs)))
old, new = subs[which]
if s.count(old) != 1:
    raise SystemExit("anchor for %s matched %d times" % (which, s.count(old)))
open(p, "w").write(s.replace(old, new, 1))
print("ZEROED %s origin (deliberately wrong output; testing for the fault only)" % which)
