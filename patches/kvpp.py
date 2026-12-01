"""Force page AND plane to their unsharded extents while the per-token cost
stays sharded. A page must equal plane x 64 tokens, so these two can only be
tested together; the token extent was already cleared on its own.
"""
p = "/root/tp/pkg-tp/program/storage.loom"
s = open(p).read()
anchor = "  %single = scalar.cmpi eq, %shards, %one_shard : i64"
assert s.count(anchor) == 1, s.count(anchor)
s = s.replace(anchor, anchor + "\n  %always = scalar.cmpi eq, %shards, %shards : i64", 1)
for old in ("  %page_bytes = scf.select %single, %full_page, %split_page : i64",
            "  %plane_token_bytes = scf.select %single, %full_plane, %split_plane : i64"):
    assert s.count(old) == 1, old
    s = s.replace(old, old.replace("%single", "%always", 1), 1)
open(p, "w").write(s)
print("KVPP: page+plane unsharded, per-token cost still sharded")
