"""Splits the fused decode QKV projection across shards by whole attention head.

Every one of the fused kernel's eight output groups is per-head - q and gate are
24 heads of 128, k and v are 8 KV heads of 128, rel is 24 heads of 16, sink is
one lane a query head, and the two conv projections are 4 taps a KV head - so a
head split scales all eight. Because the split is of OUTPUT rows, the contracted
width stays 2304 and the weight row stride, which gemv.loom derives as
k_size / 256, is unchanged and still correct. That is what makes this
expressible through row counts and origins alone, unlike the output projection
whose split is of the contracted dimension itself.
"""
import sys

p = sys.argv[1] + "/kernel/dense/gemv.loom"
s = open(p).read()


def sub(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit("anchor %d/1:\n%s" % (s.count(old), old[:200]))
    s = s.replace(old, new, 1)


# --- the plan now takes this card's head counts -----------------------------
sub('''func.def public pure inline @inkling_dense_group_plan(%conv_on: index, %per_unit: index) -> (index, index, index, index, index, index, index, index, index) {
  %c1 = index.constant 1 : index
  %k = index.constant 2304 : index
  %total = index.constant 8576 : index
  %n_sb, %rows_par, %n_pass, %n_wg = func.call pure @inkling_dense_mv_xs_plan(%total, %k, %per_unit) : (index, index, index) -> (index, index, index, index)
  %seg = index.mul %n_pass, %rows_par : index
  %segm1 = index.sub %seg, %c1 : index
  %r3072 = index.constant 3072 : index
  %r384 = index.constant 384 : index
  %r1024 = index.constant 1024 : index
  %r24 = index.constant 24 : index
  %r32 = index.constant 32 : index
''',
    '''// Workgroup boundaries of the eight fused output groups, sized for the heads
// this card owns. The head counts are supplied rather than read here so the
// function stays pure for both its call sites.
func.def public pure inline @inkling_dense_group_plan(%conv_on: index, %per_unit: index, %q_heads: index, %kv_heads: index) -> (index, index, index, index, index, index, index, index, index) {
  %c1 = index.constant 1 : index
  %k = index.constant 2304 : index
  %total = index.constant 8576 : index
  %n_sb, %rows_par, %n_pass, %n_wg = func.call pure @inkling_dense_mv_xs_plan(%total, %k, %per_unit) : (index, index, index) -> (index, index, index, index)
  %seg = index.mul %n_pass, %rows_par : index
  %segm1 = index.sub %seg, %c1 : index
  %c4 = index.constant 4 : index
  %c16 = index.constant 16 : index
  %c128 = index.constant 128 : index
  %r3072 = index.mul %q_heads, %c128 : index
  %r384 = index.mul %q_heads, %c16 : index
  %r1024 = index.mul %kv_heads, %c128 : index
  %r24 = index.mul %q_heads, %c1 : index
  %r32 = index.mul %kv_heads, %c4 : index
''')

# --- config block: read the head counts and pass them -----------------------
sub('''kernel.def @inkling_gemv_attn_group(%conv_on: index, %per_unit: index) {
  %c1 = index.constant 1 : index
  %threads = index.constant 256 : index
  %n_pass, %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7 = func.call pure @inkling_dense_group_plan(%conv_on, %per_unit) : (index, index) -> (index, index, index, index, index, index, index, index, index)''',
    '''kernel.def @inkling_gemv_attn_group(%conv_on: index, %per_unit: index) {
  %c1 = index.constant 1 : index
  %threads = index.constant 256 : index
  %q_heads = config.get @inkling.heads_count : index
  %kv_heads = config.get @inkling.kv_heads_count : index
  %n_pass, %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7 = func.call pure @inkling_dense_group_plan(%conv_on, %per_unit, %q_heads, %kv_heads) : (index, index, index, index) -> (index, index, index, index, index, index, index, index, index)''')

# --- kernel body: per-card row counts, origins, and full-width destinations --
sub('''  %c0 = index.constant 0 : index
  %k = index.constant 2304 : index
  %r3072 = index.constant 3072 : index
  %r384 = index.constant 384 : index
  %r1024 = index.constant 1024 : index
  %r24 = index.constant 24 : index
  %r32 = index.constant 32 : index''',
    '''  %c0 = index.constant 0 : index
  %k = index.constant 2304 : index
  // This card's heads. At one shard the first index is zero and the counts are
  // whole, so every value below equals the unsharded constant and the
  // instruction stream is unchanged.
  %q_heads = config.get @inkling.heads_count : index
  %q_first = config.get @inkling.heads_first : index
  %kv_heads = config.get @inkling.kv_heads_count : index
  %kv_first = config.get @inkling.kv_heads_first : index
  %c1u = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c16 = index.constant 16 : index
  %c128 = index.constant 128 : index
  %r3072 = index.mul %q_heads, %c128 : index
  %r384 = index.mul %q_heads, %c16 : index
  %r1024 = index.mul %kv_heads, %c128 : index
  %r24 = index.mul %q_heads, %c1u : index
  %r32 = index.mul %kv_heads, %c4 : index
  // Destination strides stay the full group widths: the activation buffers are
  // shared full-width rows and this card writes only its own lanes of them.
  // Passing the row count here instead would be silent corruption rather than a
  // fault, because q, rel and gate are adjacent in the same buffers, so gate's
  // lanes would land on rel's. Note that a single-shard run cannot catch it:
  // the stride and the row count are equal at one shard, so the byte-identity
  // gate proves the plumbing while only a multi-shard run exercises the case
  // where the two differ.
  %d3072 = index.constant 3072 : index
  %d384 = index.constant 384 : index
  %d1024 = index.constant 1024 : index
  %d24 = index.constant 24 : index
  %d32 = index.constant 32 : index
  // First row of this card's slice within each group.
  %f3072 = index.mul %q_first, %c128 : index
  %f384 = index.mul %q_first, %c16 : index
  %f1024 = index.mul %kv_first, %c128 : index
  %f24 = index.mul %q_first, %c1u : index
  %f32 = index.mul %kv_first, %c4 : index
  // A weight row is the contracted width in superblocks times the encoding's
  // unit geometry: 2304/256 x 136 x 2 = 2448 bytes for Q8_0 and
  // 2304/256 x 256 x 2 = 4608 for BF16.
  %row_q8 = index.constant 2448 : offset
  %row_bf = index.constant 4608 : offset
  %lane_bytes = index.constant 4 : offset''')

sub('''  %n_pass, %n_q, %b1, %b2, %b3, %b4, %b5, %b6, %b7 = func.call pure @inkling_dense_group_plan(%conv_on, %per_unit) : (index, index) -> (index, index, index, index, index, index, index, index, index)''',
    '''  %n_pass, %n_q, %b1, %b2, %b3, %b4, %b5, %b6, %b7 = func.call pure @inkling_dense_group_plan(%conv_on, %per_unit, %q_heads, %kv_heads) : (index, index, index, index) -> (index, index, index, index, index, index, index, index, index)''')

# --- q8 branch: select origins and strides alongside the row count ----------
sub('''    %rt4 = scf.select %lt4, %r1024, %r1024 : index
    %rt3 = scf.select %lt3, %r3072, %rt4 : index
    %rt2 = scf.select %lt2, %r384, %rt3 : index
    %n_rows = scf.select %lt1, %r3072, %rt2 : index
    func.call @inkling_dense_gemv_xs_at(%q8, %n_rows, %k, %control, %count_origin, %w0, %xo, %x_stride, %w0, %n_rows, %act, %cap, %weight, %input, %dst, %wg_local, %n_pass) : (index, index, index, buffer, offset, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer, index, index)''',
    '''    %rt4 = scf.select %lt4, %r1024, %r1024 : index
    %rt3 = scf.select %lt3, %r3072, %rt4 : index
    %rt2 = scf.select %lt2, %r384, %rt3 : index
    %n_rows = scf.select %lt1, %r3072, %rt2 : index
    %st4 = scf.select %lt4, %d1024, %d1024 : index
    %st3 = scf.select %lt3, %d3072, %st4 : index
    %st2 = scf.select %lt2, %d384, %st3 : index
    %d_stride = scf.select %lt1, %d3072, %st2 : index
    %ft4 = scf.select %lt4, %f1024, %f1024 : index
    %ft3 = scf.select %lt3, %f3072, %ft4 : index
    %ft2 = scf.select %lt2, %f384, %ft3 : index
    %first = scf.select %lt1, %f3072, %ft2 : index
    %w_base = index.scale %first, %row_q8 : index, offset -> offset
    %d_base = index.scale %first, %lane_bytes : index, offset -> offset
    func.call @inkling_dense_gemv_xs_at(%q8, %n_rows, %k, %control, %count_origin, %w_base, %xo, %x_stride, %d_base, %d_stride, %act, %cap, %weight, %input, %dst, %wg_local, %n_pass) : (index, index, index, buffer, offset, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer, index, index)''')

# --- bf16 branch ------------------------------------------------------------
sub('''    %n_rows = scf.select %lt5, %r24, %r32 : index
    func.call @inkling_dense_gemv_xs_at(%bf, %n_rows, %k, %control, %count_origin, %w0, %xo, %x_stride, %w0, %n_rows, %act, %cap, %weight, %input, %dst, %wg_local, %n_pass) : (index, index, index, buffer, offset, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer, index, index)''',
    '''    %n_rows = scf.select %lt5, %r24, %r32 : index
    %d_stride = scf.select %lt5, %d24, %d32 : index
    %first = scf.select %lt5, %f24, %f32 : index
    %w_base = index.scale %first, %row_bf : index, offset -> offset
    %d_base = index.scale %first, %lane_bytes : index, offset -> offset
    func.call @inkling_dense_gemv_xs_at(%bf, %n_rows, %k, %control, %count_origin, %w_base, %xo, %x_stride, %d_base, %d_stride, %act, %cap, %weight, %input, %dst, %wg_local, %n_pass) : (index, index, index, buffer, offset, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer, index, index)''')

# --- the config declarations this kernel now reads --------------------------
sub('''template.decl @inkling.dense.weight.superblock(%wtype: index) -> (offset, offset, index)''',
    '''config.decl @inkling.heads_first : %value: index where [range(%value, 0, 23)]

config.decl @inkling.heads_count : %value: index where [range(%value, 1, 24)]

config.decl @inkling.kv_heads_first : %value: index where [range(%value, 0, 7)]

config.decl @inkling.kv_heads_count : %value: index where [range(%value, 1, 8)]

template.decl @inkling.dense.weight.superblock(%wtype: index) -> (offset, offset, index)''')

open(p, "w").write(s)
print("patched kernel/dense/gemv.loom (QKV head split)")
