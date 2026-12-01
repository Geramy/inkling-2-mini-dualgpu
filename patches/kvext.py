"""Force ONE of the three KV extents to its unsharded value, leaving the other
two sharded, to find which extent the kernels disagree with storage.loom about.

Not a fix. FULLKV forced all three at once and the faults stopped; this says
which one of the three was carrying it.
"""
import sys

which = sys.argv[1]
p = "/root/tp/pkg-tp/program/storage.loom"
s = open(p).read()

anchor = "  %single = scalar.cmpi eq, %shards, %one_shard : i64"
assert s.count(anchor) == 1, ("single anchor", s.count(anchor))
s = s.replace(anchor, anchor + "\n  // KVEXT PROBE: an always-true gate for exactly one extent below.\n"
              "  %always = scalar.cmpi eq, %shards, %shards : i64", 1)

sites = {
    "token": "  %kv_token_bytes = scf.select %single, %full_kv_token, %split_kv_token : i64",
    "page":  "  %page_bytes = scf.select %single, %full_page, %split_page : i64",
    "plane": "  %plane_token_bytes = scf.select %single, %full_plane, %split_plane : i64",
}
if which not in sites:
    raise SystemExit("unknown extent %r; have %s" % (which, sorted(sites)))
old = sites[which]
assert s.count(old) == 1, ("extent anchor %s" % which, s.count(old))
s = s.replace(old, old.replace("%single", "%always", 1), 1)
open(p, "w").write(s)
print("KVEXT: %s forced to its unsharded extent; the other two stay sharded" % which)
