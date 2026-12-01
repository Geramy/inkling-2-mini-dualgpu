"""Fixes the KV page stride, the second consumer kv_patch shrank and missed.

THE BUG. kv_patch shrank the KV pool's page in storage.loom - page_bytes became
262144/N and plane_token_bytes 4096/N - but both cache kernels keep striding by
the hardcoded full 262144:

    attn_tile:242,446,451        %c262144, page_bytes, ring_bytes
    attn_kv_append:18,52,57      %c262144, page_bytes, ring_bytes

At two shards the pages are 131072 bytes and the kernels walk them in
262144-byte steps, off the end of the plane.

THE PAGE IS DERIVABLE FROM CONFIG ALREADY PRESENT. A page is 64 tokens of a
plane and a plane token is 512 bytes per KV head, so

    page = 64 * 512 * kv_heads_count = 32768 * kv_heads_count

which is exactly 262144 at one shard, so N=1 is unchanged by construction and
no new config key is needed - both kernels already read kv_heads_count.

THE DERIVATION IS HOISTED ABOVE THE BRANCH, and that detail is the whole reason
this patch exists in a second revision. The page offset is an
`scf.if %is_global` whose THEN arm strides by the page and whose ELSE arm
strides the local ring by the same extent. Defining the extent inside the THEN
arm and using it in the ELSE arm is a scope error - PARSE/001, undefined SSA
value - and it is the fourth time in this project I have placed a definition
where its use could not see it. Hoisting it above the `scf.if` serves both arms
from one definition.

WHAT I SHOULD HAVE DONE WHEN I WROTE kv_patch. My own handoff note for that
patch said four cache kernels "must agree on the layout", and I then localized
only the head index and left the page stride alone. Changing a layout means
enumerating every consumer of every constant in it, not just the one the change
is nominally about. 262144 appears in exactly these two kernels and nowhere else
in the program; every other 4096 is unrelated - LDS views in ctrl.loom, weight
views in attn_prep, the flag page in peer_sync, staging in gemv.
"""
import sys

root = sys.argv[1]


def patch(rel, edits):
    path = root + "/" + rel
    src = open(path).read()
    for old, new in edits:
        if src.count(old) != 1:
            raise SystemExit("%s: anchor %d times:\n%s" % (rel, src.count(old), old[:160]))
        src = src.replace(old, new, 1)
    open(path, "w").write(src)
    print("patched %s" % rel)


# --- attn_tile: hoist above the scf.if, then use in both arms -------------
patch("kernel/attn/attn_tile.loom", [
    ('''        %page_off = scf.if %is_global -> (offset) {''',
     '''        // This card's page, not the model's. kv_patch shrank the pool's page
        // to 262144/N and this stride has to follow it or the walk runs off the
        // plane. 32768 * kv_heads_count is exactly 262144 at one shard.
        //
        // Hoisted above the branch on purpose: the global arm strides by the
        // page and the local arm strides the ring by the same extent, so a
        // definition inside either arm is invisible to the other.
        %kv_heads_page = config.get @inkling.kv_heads_count : index
        %c32768_pg = index.constant 32768 : offset
        %page_extent = index.scale %kv_heads_page, %c32768_pg : index, offset -> offset
        %page_off = scf.if %is_global -> (offset) {'''),
    ('''          %page_bytes = index.scale %page_ok, %c262144 : index, offset -> offset''',
     '''          %page_bytes = index.scale %page_ok, %page_extent : index, offset -> offset'''),
    ('''          %ring_bytes = index.scale %ring, %c262144 : index, offset -> offset''',
     '''          %ring_bytes = index.scale %ring, %page_extent : index, offset -> offset'''),
])

# --- attn_kv_append: same shape, same hoist -------------------------------
patch("kernel/attn/attn_kv_append.loom", [
    ('''      %page_off = scf.if %is_global -> (offset) {''',
     '''      // See attn_tile: the page follows this card's head count, and
      // 32768 * kv_heads_count is 262144 at one shard. Hoisted above the
      // branch because both arms need it.
      %kv_heads_page = config.get @inkling.kv_heads_count : index
      %c32768_pg = index.constant 32768 : offset
      %page_extent = index.scale %kv_heads_page, %c32768_pg : index, offset -> offset
      %page_off = scf.if %is_global -> (offset) {'''),
    ('''        %page_bytes = index.scale %page_ok, %c262144 : index, offset -> offset''',
     '''        %page_bytes = index.scale %page_ok, %page_extent : index, offset -> offset'''),
    ('''        %ring_bytes = index.scale %ring, %c262144 : index, offset -> offset''',
     '''        %ring_bytes = index.scale %ring, %page_extent : index, offset -> offset'''),
])
print("done")
