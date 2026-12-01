"""Splits the attention operation across shards by whole query head.

The grouped-query structure makes this a grid extent plus an offset. In the
prefill mode the launch's y dimension indexes query heads; in the decode mode it
indexes KV heads and each workgroup covers that head's three query heads through
kvh * 3 + r. Because this card's query range is exactly its KV range times the
grouped-query ratio - heads_first is 24/N * shard and kv_heads_first is 8/N *
shard, and (8/N) * 3 = 24/N - the two offsets agree and the derived query head
stays globally numbered.

Head indices stay GLOBAL throughout, and every buffer the attention path touches
keeps its full width: q and rel hold 3072 and 384 lanes, the sink and gate hold
24, the merge partials are indexed as span * 24 + head, and a 64-token KV page
stays 262144 bytes with a 32768-byte stride a KV head. Each card writes and
reads only its own lanes of those. That is what decouples this change from the
KV cache's memory layout: nothing here depends on a page holding 8 heads rather
than 8/N, so shrinking the page is a separate, later change.

The KV append and conv commit paths deliberately still cover all eight KV
heads. A card's activation buffers hold only its own heads' lanes, so the slots
it writes for heads it does not own receive stale bytes - which is harmless
because it never reads them, and each card's own heads are written from its own
lanes. That wastes write bandwidth and is the first thing the KV layout change
will reclaim.
"""
import sys

root = sys.argv[1]


def patch(rel, edits):
    path = root + "/" + rel
    src = open(path).read()
    for old, new in edits:
        if src.count(old) != 1:
            raise SystemExit("%s: anchor %d/1:\n%s" % (rel, src.count(old), old[:220]))
        src = src.replace(old, new, 1)
    open(path, "w").write(src)
    print("patched %s" % rel)


HEAD_DECLS = '''config.decl @inkling.heads_first : %value: index where [range(%value, 0, 23)]

config.decl @inkling.heads_count : %value: index where [range(%value, 1, 24)]

config.decl @inkling.kv_heads_first : %value: index where [range(%value, 0, 7)]

config.decl @inkling.kv_heads_count : %value: index where [range(%value, 1, 8)]

'''

# --- attn_tile: offset the launch's head dimension into the global range -----
patch("kernel/attn/attn_tile.loom", [
    ('''func.def public inline @inkling_attn_row(''',
     HEAD_DECLS + '''func.def public inline @inkling_attn_row('''),
    ('''  %head_div = index.div %wg_y, %c3 : index
  %kvh0 = scf.select %dec, %wg_y, %head_div : index
  %c7 = index.constant 7 : index
  %c23 = index.constant 23 : index
  %kvh = index.min %kvh0, %c7 : index
  %head = index.min %wg_y, %c23 : index''',
     '''  // The launch covers only this card's heads, so shift into the global range
  // before any addressing. In the prefill mode y indexes query heads and the KV
  // head follows by the grouped-query ratio; in the decode mode y indexes KV
  // heads directly. Both offsets describe the same slice because the query
  // range is the KV range times that ratio.
  %heads_first = config.get @inkling.heads_first : index
  %kv_heads_first = config.get @inkling.kv_heads_first : index
  %head_global = index.add %wg_y, %heads_first : index
  %head_div = index.div %head_global, %c3 : index
  %kvh_dec = index.add %wg_y, %kv_heads_first : index
  %kvh0 = scf.select %dec, %kvh_dec, %head_div : index
  %c7 = index.constant 7 : index
  %c23 = index.constant 23 : index
  %kvh = index.min %kvh0, %c7 : index
  %head = index.min %head_global, %c23 : index'''),
])

# --- attn_merge: its own launch covers this card's heads ---------------------
patch("kernel/attn/attn_merge.loom", [
    ('''func.decl @inkling_attn_decode_split(%split_blocks: index, %blocks: index) -> (index)''',
     HEAD_DECLS + '''func.decl @inkling_attn_decode_split(%split_blocks: index, %blocks: index) -> (index)'''),
    ('''  %heads = index.constant 24 : index''',
     '''  %heads = config.get @inkling.heads_count : index'''),
    ('''  %span0 = kernel.workgroup.id<x> : index
  %head0 = kernel.workgroup.id<y> : index''',
     '''  %span0 = kernel.workgroup.id<x> : index
  %head_local = kernel.workgroup.id<y> : index
  %heads_first = config.get @inkling.heads_first : index
  %head0 = index.add %head_local, %heads_first : index'''),
])

# --- attn_post: the merge share of the grid is this card's heads -------------
patch("kernel/attn/attn_kv_append.loom", [
    ('''kernel.def export("inkling_attn_post") @inkling_attn_post(%total: index) {''',
     HEAD_DECLS + '''kernel.def export("inkling_attn_post") @inkling_attn_post(%total: index) {'''),
    ('''  %n_merge = index.mul %span_cap, %c24 : index
  %n_append = index.add %n_merge, %cap_in : index
  %is_merge = index.cmp ult, %id, %n_merge : index
  scf.if %is_merge {
    %span = index.div %id, %c24 : index
    %head = index.rem %id, %c24 : index''',
     '''  // Only this card's heads need merging, so the merge share of the grid shrinks
  // with the head count while the append and commit shares are unchanged.
  %heads_count = config.get @inkling.heads_count : index
  %heads_first = config.get @inkling.heads_first : index
  %n_merge = index.mul %span_cap, %heads_count : index
  %n_append = index.add %n_merge, %cap_in : index
  %is_merge = index.cmp ult, %id, %n_merge : index
  scf.if %is_merge {
    %span = index.div %id, %heads_count : index
    %head_local = index.rem %id, %heads_count : index
    %head = index.add %head_local, %heads_first : index'''),
])

# --- hooks_attn: launch extents follow this card's head counts ---------------
patch("dispatch/hooks_attn.loom", [
    ('''config.decl @inkling.spans : %value: index where [range(%value, 1, 2147483647)]''',
     HEAD_DECLS + '''config.decl @inkling.spans : %value: index where [range(%value, 1, 2147483647)]'''),
    ('''  %i24 = index.constant 24 : index
  %i8 = index.constant 8 : index
  %i40 = index.constant 40 : index
  %post_sc = index.mul %span_cap, %i40 : index
  %post_total = index.add %post_sc, %cap : index''',
     '''  // The tile launch's head dimension is this card's heads: query heads in the
  // prefill mode and KV heads in the decode mode. The post launch packs merge,
  // append and conv-commit work into one grid, and only the merge share scales.
  %i24 = config.get @inkling.heads_count : index
  %i8 = config.get @inkling.kv_heads_count : index
  %i16c = index.constant 16 : index
  %post_heads = index.add %i24, %i16c : index
  %post_sc = index.mul %span_cap, %post_heads : index
  %post_total = index.add %post_sc, %cap : index'''),
])
print("done")
