"""Splits the KV cache pool by attention head.

Each card stores only its own KV heads, so the pool's per-token extent goes from
32768 bytes to 32768/N. At 294912 positions that is 9.00 GiB becoming 4.50 at
two shards - the one place in this project where tensor parallelism buys memory
rather than speed.

THE SHARD COUNT REACHES THE GEOMETRY THROUGH THE CONTROL STATE'S RECIPE.
@inkling.storage is called from two places: @text_prepare_v1, which parsed the
shard count, and @text_resize_state_v1, which receives only a state buffer and a
row count because that signature is the service ABI. So resize could not learn
the count, and a shard-dependent geometry recomputed on row growth would be
wrong. @inkling.control_create already writes a view<8xi64> recipe into the
first 64 bytes of a 624-byte trailer it zero-fills, resize reads that recipe
back, and the remaining 560 bytes are allocated and never touched - so the
recipe extends to nine words and carries the shard count with it.

SCOPE: THE POOL ONLY. The per-row recurrent slot is left alone deliberately.
Its local-attention ring is 40 visits x 4096 bytes x 1024 entries, and that 4096
is the same 8 KV heads x 128 x 2 x 2, so it would divide cleanly - but the
convolution state sits immediately after the ring inside the slot, and the
dispatch finds it through a HARDCODED 167772160 literal that is the ring's
length. Shrinking the ring therefore moves the convolution state and drags that
literal, config.def @inkling.conv_origin and @inkling.ring_bytes along with it.
That is a separable follow-up worth 160 MiB a row, and it is not worth coupling
to the 4.50 GiB the pool gives on its own.

The convolution state is not split at all: conv_visit_bytes is 79,872, which is
4,992 f32 lanes a tap against K and V's 2,048 together, so its layout is not
transparently per-head and splitting it would be guesswork on the one structure
that persists across tokens - a wrong split there would drift slowly through a
long generation rather than fail, which no 128-token gate would catch.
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


# --- the recipe carries the shard count ------------------------------------
patch("lib/vendor/storage.loom", [
    ('''func.def public @inkling.control_create(%packet_capacity: i64, %context: i64, %pool: i64, %rows_arg: i64, %pins: i64, %packed: i1, %enabled: i1, %dflash: i1) -> (buffer) {''',
     '''func.def public @inkling.control_create(%packet_capacity: i64, %context: i64, %pool: i64, %rows_arg: i64, %pins: i64, %packed: i1, %enabled: i1, %dflash: i1, %shards: i64) -> (buffer) {'''),
    ('''  %recipe = buffer.view %state[%recipe_origin] : buffer -> view<8xi64>
  %packed_word = scalar.extui %packed : i1 to i64''',
     '''  // Nine words now. The trailer is 624 bytes and the recipe used 64 of them,
  // so the ninth lands in space already allocated and zero-filled. Resize reads
  // it back, which is the only way the KV geometry can survive row growth: the
  // resize entry point receives no shard count and its signature is the
  // service's.
  %recipe = buffer.view %state[%recipe_origin] : buffer -> view<9xi64>
  %packed_word = scalar.extui %packed : i1 to i64'''),
    ('''  view.store %dflash_word, %recipe[7] : i64, view<8xi64>
  func.return %state : buffer''',
     '''  view.store %dflash_word, %recipe[7] : i64, view<9xi64>
  view.store %shards, %recipe[8] : i64, view<9xi64>
  func.return %state : buffer'''),
    ('''  view.store %packet_capacity, %recipe[0] : i64, view<8xi64>
  view.store %context, %recipe[1] : i64, view<8xi64>
  view.store %pool, %recipe[2] : i64, view<8xi64>
  view.store %rows, %recipe[3] : i64, view<8xi64>
  view.store %pins, %recipe[4] : i64, view<8xi64>
  view.store %packed_word, %recipe[5] : i64, view<8xi64>
  view.store %enabled_word, %recipe[6] : i64, view<8xi64>''',
     '''  view.store %packet_capacity, %recipe[0] : i64, view<9xi64>
  view.store %context, %recipe[1] : i64, view<9xi64>
  view.store %pool, %recipe[2] : i64, view<9xi64>
  view.store %rows, %recipe[3] : i64, view<9xi64>
  view.store %pins, %recipe[4] : i64, view<9xi64>
  view.store %packed_word, %recipe[5] : i64, view<9xi64>
  view.store %enabled_word, %recipe[6] : i64, view<9xi64>'''),
    ('''func.def public @inkling.control_resize(%state: buffer, %rows: i64) -> (buffer, i64, i64, i64, i64, i1, i1, i1) {''',
     '''func.def public @inkling.control_resize(%state: buffer, %rows: i64) -> (buffer, i64, i64, i64, i64, i1, i1, i1, i64) {'''),
    ('''  %recipe = buffer.view %state[%recipe_origin] : buffer -> view<8xi64>
  %packet_capacity = view.load %recipe[0] : view<8xi64> -> i64
  %context = view.load %recipe[1] : view<8xi64> -> i64
  %pool = view.load %recipe[2] : view<8xi64> -> i64
  %pins = view.load %recipe[4] : view<8xi64> -> i64
  %packed_word = view.load %recipe[5] : view<8xi64> -> i64
  %enabled_word = view.load %recipe[6] : view<8xi64> -> i64
  %dflash_word = view.load %recipe[7] : view<8xi64> -> i64''',
     '''  %recipe = buffer.view %state[%recipe_origin] : buffer -> view<9xi64>
  %packet_capacity = view.load %recipe[0] : view<9xi64> -> i64
  %context = view.load %recipe[1] : view<9xi64> -> i64
  %pool = view.load %recipe[2] : view<9xi64> -> i64
  %pins = view.load %recipe[4] : view<9xi64> -> i64
  %packed_word = view.load %recipe[5] : view<9xi64> -> i64
  %enabled_word = view.load %recipe[6] : view<9xi64> -> i64
  %dflash_word = view.load %recipe[7] : view<9xi64> -> i64
  %shards = view.load %recipe[8] : view<9xi64> -> i64'''),
    ('''  %grown = func.call @inkling.control_create(%packet_capacity, %context, %pool, %rows, %pins, %packed, %enabled, %dflash) : (i64, i64, i64, i64, i64, i1, i1, i1) -> (buffer)''',
     '''  %grown = func.call @inkling.control_create(%packet_capacity, %context, %pool, %rows, %pins, %packed, %enabled, %dflash, %shards) : (i64, i64, i64, i64, i64, i1, i1, i1, i64) -> (buffer)'''),
    ('''  func.return %grown, %packet_capacity, %context, %pool, %pins, %packed, %enabled, %dflash : buffer, i64, i64, i64, i64, i1, i1, i1''',
     '''  func.return %grown, %packet_capacity, %context, %pool, %pins, %packed, %enabled, %dflash, %shards : buffer, i64, i64, i64, i64, i1, i1, i1, i64'''),
])

# --- the pool geometry, with one shard pinned to the original constants -----
patch("storage.loom", [
    ('''func.def public @inkling.storage(%packet_capacity_arg: i64, %context: i64, %pool: i64, %rows_arg: i64, %pins: i64) -> (buffer, buffer, buffer, buffer, buffer) {''',
     '''func.def public @inkling.storage(%packet_capacity_arg: i64, %context: i64, %pool: i64, %rows_arg: i64, %pins: i64, %shards: i64) -> (buffer, buffer, buffer, buffer, buffer) {'''),
    ('''  %kv_token_bytes = scalar.constant 32768 : i64
  %page_bytes = scalar.constant 262144 : i64
  %planes = scalar.constant 8 : i64
  %plane_token_bytes = scalar.constant 4096 : i64''',
     '''  // This card's share of the KV cache. A token costs 8 global visits x 8 KV
  // heads x 128 dims x 2 for K and V x 2 bytes = 32768, of which a card holding
  // 8/N heads needs 32768/N; a 64-token page and a per-visit plane follow.
  //
  // One shard takes the original constants VERBATIM rather than reaching them
  // through the division. The values coincide, but the service sizes automatic
  // cache endpoint counts from the pool budget, so a card with a smaller
  // per-position cost is provisioned MORE endpoints - correct behaviour, and
  // not something that should be able to perturb the single-card path if this
  // derivation is ever changed.
  %one_shard = scalar.constant 1 : i64
  %single = scalar.cmpi eq, %shards, %one_shard : i64
  %full_kv_token = scalar.constant 32768 : i64
  %full_page = scalar.constant 262144 : i64
  %full_plane = scalar.constant 4096 : i64
  %split_kv_token = scalar.divui %full_kv_token, %shards : i64
  %split_page = scalar.divui %full_page, %shards : i64
  %split_plane = scalar.divui %full_plane, %shards : i64
  %kv_token_bytes = scf.select %single, %full_kv_token, %split_kv_token : i64
  %page_bytes = scf.select %single, %full_page, %split_page : i64
  %planes = scalar.constant 8 : i64
  %plane_token_bytes = scf.select %single, %full_plane, %split_plane : i64'''),
])

# --- prepare.loom: declarations and both call sites -------------------------
patch("prepare.loom", [
    ('''func.decl @inkling.control_create(%packet_capacity: i64, %context: i64, %pool: i64, %rows: i64, %pins: i64, %packed: i1, %enabled: i1, %dflash: i1) -> (buffer)''',
     '''func.decl @inkling.control_create(%packet_capacity: i64, %context: i64, %pool: i64, %rows: i64, %pins: i64, %packed: i1, %enabled: i1, %dflash: i1, %shards: i64) -> (buffer)'''),
    ('''func.decl @inkling.control_resize(%state: buffer, %rows: i64) -> (buffer, i64, i64, i64, i64, i1, i1, i1)''',
     '''func.decl @inkling.control_resize(%state: buffer, %rows: i64) -> (buffer, i64, i64, i64, i64, i1, i1, i1, i64)'''),
    ('''func.decl @inkling.storage(%packet_capacity: i64, %context: i64, %pool: i64, %rows: i64, %pins: i64) -> (buffer, buffer, buffer, buffer, buffer)''',
     '''func.decl @inkling.storage(%packet_capacity: i64, %context: i64, %pool: i64, %rows: i64, %pins: i64, %shards: i64) -> (buffer, buffer, buffer, buffer, buffer)'''),
    ('''  %grown, %packet_capacity, %context, %pool, %pins, %packed, %enabled, %dflash = func.call @inkling.control_resize(%state, %rows) : (buffer, i64) -> (buffer, i64, i64, i64, i64, i1, i1, i1)
  %allocations, %views, %origins, %draft, %geometry = func.call @inkling.storage(%packet_capacity, %context, %pool, %rows, %pins) : (i64, i64, i64, i64, i64) -> (buffer, buffer, buffer, buffer, buffer)''',
     '''  // The shard count travels in the control state's recipe, which is the only
  // channel into this entry point: its signature is the service's and carries
  // no shard information.
  %grown, %packet_capacity, %context, %pool, %pins, %packed, %enabled, %dflash, %resize_shards = func.call @inkling.control_resize(%state, %rows) : (buffer, i64) -> (buffer, i64, i64, i64, i64, i1, i1, i1, i64)
  %allocations, %views, %origins, %draft, %geometry = func.call @inkling.storage(%packet_capacity, %context, %pool, %rows, %pins, %resize_shards) : (i64, i64, i64, i64, i64, i64) -> (buffer, buffer, buffer, buffer, buffer)'''),
    ('''  %state = func.call @inkling.control_create(%packet_capacity, %context, %pool, %rows, %pins, %packed, %enabled, %enabled) : (i64, i64, i64, i64, i64, i1, i1, i1) -> (buffer)''',
     '''  %state = func.call @inkling.control_create(%packet_capacity, %context, %pool, %rows, %pins, %packed, %enabled, %enabled, %shards) : (i64, i64, i64, i64, i64, i1, i1, i1, i64) -> (buffer)'''),
    ('''  %allocations, %views, %origins, %draft, %geometry = func.call @inkling.storage(%packet_capacity, %context, %pool, %rows, %pins) : (i64, i64, i64, i64, i64) -> (buffer, buffer, buffer, buffer, buffer)
  func.return %effective, %shared, %state, %terminal''',
     '''  %allocations, %views, %origins, %draft, %geometry = func.call @inkling.storage(%packet_capacity, %context, %pool, %rows, %pins, %shards) : (i64, i64, i64, i64, i64, i64) -> (buffer, buffer, buffer, buffer, buffer)
  func.return %effective, %shared, %state, %terminal'''),
])

# --- the two kernels that index the cache by head --------------------------
patch("kernel/attn/attn_tile.loom", [
    ('''      %head_off = index.mul %kvh, %c32768 : index''',
     '''      // A page now holds this card's KV heads only, so the head index is local
      // to the card while the 32768-byte per-head extent is unchanged.
      %kvh_local = index.sub %kvh, %kv_heads_first : index
      %head_off = index.mul %kvh_local, %c32768 : index'''),
])
patch("kernel/attn/attn_kv_append.loom", [
    ('''        %head_bytes = index.scale %head, %c32768 : index, offset -> offset''',
     '''        // Local to this card, matching the reader in attn_tile: a page holds
        // 8/N heads and this is which of them, not which of the model's eight.
        %kv_heads_first_append = config.get @inkling.kv_heads_first : index
        %head_local = index.sub %head, %kv_heads_first_append : index
        %head_bytes = index.scale %head_local, %c32768 : index, offset -> offset'''),
])
print("done")
