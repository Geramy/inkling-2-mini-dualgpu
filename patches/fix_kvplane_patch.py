"""Fixes the KV PLANE stride in the dispatch hooks: the last consumer of the
unsharded page geometry, and the one fix_kvpage_patch did not enumerate.

THE BUG. The global KV pool is eight per-visit planes laid end to end, and a
plane is `pool` positions of that visit's slice. storage.loom publishes the
plane's byte stride to the service in the cache region record:

    storage.loom   %plane_stride = scalar.muli %pool, %plane_token_bytes
    storage.loom   view.store %plane_stride, %regions[3]   (region word 3)

with %plane_token_bytes gated on the shard count - 4096 at one shard, 4096/N
above it. The native owner reads that record and addresses a physical page as
`origin + plane * stride + page_id * block_bytes`
(serve/service/text/storage.c:317-321), so the service's view of the layout
follows the shard count correctly.

The dispatch hooks compute the SAME plane origin a second time, from nothing:

    dispatch/hooks_attn.loom:61-64   (@inkling_hook_attn_prep)
    dispatch/hooks_attn.loom:94-97   (@inkling_hook_attn)
        %pool = config.get @inkling.pool
        %gvpool = index.mul %gv, %pool
        %o4096 = index.constant 4096 : offset
        %kvg = index.scale %gvpool, %o4096

4096 is hardcoded. That %kv_origin is the base every cache read and write in
@inkling_attn_tile and @inkling_attn_post is relative to, so at two shards the
kernels place global visit gv at gv * pool * 4096 while its plane actually
begins at gv * pool * 2048. Visit 0 is right, visit 1 reads visit 2's plane,
and visits 4 through 7 are past the end of the pool region entirely - the pool
is eight planes of pool * 2048, which the fourth visit's wrong origin already
reaches. The cache allocation is demand-backed, so a read there lands on
uncommitted backing and takes a vector read fault, four addresses one page
apart because the walk then adds this card's four head strides of 32768.

WHY THE EXTENT PROBES POINTED HERE. Forcing all three extents unsharded fixed
it because %plane_token_bytes went back to 4096 and matched the hardcode.
Forcing the token extent alone did not, because the token extent only sizes the
arena - it does not move a plane, and nothing is committed by making the
allocation longer. Forcing the page or the plane alone could not even register:
storage.c:211-215 requires `block_bytes <= stride / (pool_capacity / block_size)`,
which is an exact equality at every shard count, so a page and a plane that do
not agree are rejected as "cache region exceeds its allocation" before ready.

THE STRIDE IS DERIVABLE FROM CONFIG ALREADY DECLARED IN THIS FILE. A position
costs 512 bytes a KV head in one visit's plane - 128 dims x 2 for K and V x 2
bytes - so the plane stride is pool * 512 * kv_heads_count: 4096 a position at
eight heads, 2048 at four, 1024 at two. hooks_attn.loom:15 already declares
@inkling.kv_heads_count, so no new config key is needed, and 512 * 8 is exactly
4096, so one shard is unchanged by construction.

It is also the SAME input the kernels already derive the page from
(32768 * kv_heads_count, fix_kvpage_patch), which is 64 * 512 * kv_heads_count.
After this patch every KV extent on the dispatch and kernel side - plane, page,
head - comes from kv_heads_count alone, so they cannot drift apart from each
other. prepare.loom:153-158 rejects a shard count that does not divide the
eight KV heads, so 8 / N is exact and 512 * (8 / N) is identically 4096 / N:
this derivation and storage.loom's division agree for every admissible N.

SCOPE: THE GLOBAL ARM ONLY. The local arm's %o4194304 is correct and is left
alone. kv_patch deliberately did not shard the per-row recurrent slot, whose
local-attention ring is 1024 entries of the full 4096 bytes a visit, and
config.def @inkling.ring_bytes and @inkling.conv_origin are the unsharded
167772160 that follows from it. The kernels stride that ring by the sharded
page extent and so use only its leading part, which is wasteful but in bounds.
"""
import sys

root = sys.argv[1]

REL = "dispatch/hooks_attn.loom"

OLD = """  %o4096 = index.constant 4096 : offset
  %kvg = index.scale %gvpool, %o4096 : index, offset -> offset
"""

NEW = """  // The per-visit plane stride follows THIS CARD'S KV heads, not the model's.
  // A position costs 512 bytes a KV head in one global visit's plane - 128
  // dims x 2 for K and V x 2 bytes - so the plane is pool * 512 *
  // kv_heads_count: 4096 a position at eight heads, 2048 at four, 1024 at two.
  // 512 * 8 is exactly 4096, so one shard is unchanged.
  //
  // This is the same input the page extent is derived from in attn_tile and
  // attn_kv_append (32768 * kv_heads_count, which is 64 * 512 *
  // kv_heads_count), so plane, page and head stride cannot drift apart. It
  // agrees with the %plane_token_bytes storage.loom divides by the shard count
  // and publishes to the service, because prepare.loom rejects a shard count
  // that does not divide the eight KV heads.
  %kv_plane_heads = config.get @inkling.kv_heads_count : index
  %o512 = index.constant 512 : offset
  %plane_token = index.scale %kv_plane_heads, %o512 : index, offset -> offset
  %kvg = index.scale %gvpool, %plane_token : index, offset -> offset
"""

path = root + "/" + REL
src = open(path).read()

if "%kv_plane_heads" in src:
    print("already patched %s (plane stride follows kv_heads_count)" % REL)
    raise SystemExit(0)

# Both hook commands carry the identical four lines: attn_prep and attn.
want = 2
if src.count(OLD) != want:
    raise SystemExit("%s: anchor %d/%d:\n%s" % (REL, src.count(OLD), want, OLD))
if "config.decl @inkling.kv_heads_count" not in src:
    raise SystemExit("%s: @inkling.kv_heads_count is not declared here" % REL)

src = src.replace(OLD, NEW, want)
open(path, "w").write(src)
print("patched %s (%d plane strides now follow kv_heads_count)" % (REL, want))
