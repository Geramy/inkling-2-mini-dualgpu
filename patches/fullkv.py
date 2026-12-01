"""Keep the KV page/plane/token at their UNSHARDED extents while every other
split stays in force.

Not a fix. If the page faults stop, the kernels are walking a page of
kv_heads_total heads while storage.loom had shrunk it to kv_heads_count -- i.e.
the two derive the same geometry from different gates. If they continue, the
page geometry is not the overrun.
"""
p = "/root/tp/pkg-tp/program/storage.loom"
s = open(p).read()
old = "  %single = scalar.cmpi eq, %shards, %one_shard : i64"
assert s.count(old) == 1, s.count(old)
new = ("  // FULLKV PROBE: force the unsharded KV extents regardless of shard count.\n"
       "  %single = scalar.cmpi eq, %shards, %shards : i64")
open(p, "w").write(s.replace(old, new, 1))
print("FULLKV: KV page/plane/token forced to unsharded extents")
