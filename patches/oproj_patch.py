"""Row-splits the attention output projection to match the head split.

The 3072 columns oproj contracts are exactly the 3072 attention output lanes the
head split partitions, 24 heads of 128, so the column range follows from the
head range already in config and needs no new values. Each card multiplies its
own column slice by its own rows of the same 2304-row matrix and produces a FULL
2304-wide partial sum; the all-reduce adds those. The decomposition is correct;
it is not bit-preserving at more than one shard, because splitting a contraction
regroups its additions and floating-point addition is not associative.

The weight the card holds is the repacked slice, so its row stride genuinely is
the slice and `w_origin` stays at the origin - which is the whole reason the
repack is the enabling step here rather than an accompanying memory change.
"""
import sys

p = sys.argv[1] + "/dispatch/hooks_dense.loom"
s = open(p).read()


def sub(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit("anchor %d/1:\n%s" % (s.count(old), old[:240]))
    s = s.replace(old, new, 1)


sub('''config.decl @inkling.vocab_first : %value: index where [range(%value, 0, 200057)]''',
    '''config.decl @inkling.heads_first : %value: index where [range(%value, 0, 23)]

config.decl @inkling.heads_count : %value: index where [range(%value, 1, 24)]

config.decl @inkling.vocab_first : %value: index where [range(%value, 0, 200057)]''')

sub('''  %small1 = index.cmp ule, %cap, %i8 : index
  %isq82 = index.cmp eq, %dense, %i0 : index
  %pick3 = scf.if %isq82 -> (buffer) {
  %w4 = command.parameter %parameters, "blk.{}.attn_output.weight"[%layer] : view<2304x96x34xi8>
  %wb5 = command.parameter.base %w4 : view<2304x96x34xi8> -> buffer
    scf.yield %wb5 : buffer
  } else {
  %w6 = command.parameter %parameters, "blk.{}.attn_output.weight"[%layer] : view<2304x3072xbf16>
  %wb7 = command.parameter.base %w6 : view<2304x3072xbf16> -> buffer
    scf.yield %wb7 : buffer
  }''',
    '''  %small1 = index.cmp ule, %cap, %i8 : index
  %isq82 = index.cmp eq, %dense, %i0 : index
  // This card's columns of the attention output. They are the same lanes the
  // head split owns, 128 a query head, so the range comes straight from the
  // head range. The resident weight holds only these columns, so its reflected
  // extent shrinks with them and kernel/dense/gemv.loom's row stride, derived
  // as k_size / 256 superblocks, matches the bytes that are actually there.
  %oproj_heads = config.get @inkling.heads_count : index
  %oproj_first_head = config.get @inkling.heads_first : index
  %i128 = index.constant 128 : index
  %oproj_cols = index.mul %oproj_heads, %i128 : index
  %oproj_first_col = index.mul %oproj_first_head, %i128 : index
  %i32q = index.constant 32 : index
  %oproj_blocks = index.div %oproj_cols, %i32q : index
  %o4b = index.constant 4 : offset
  %oproj_input_origin = index.scale %oproj_first_col, %o4b : index, offset -> offset
  %pick3 = scf.if %isq82 -> (buffer) {
  %w4 = command.parameter %parameters, "blk.{}.attn_output.weight"[%layer] : view<2304x[%oproj_blocks]x34xi8>
  %wb5 = command.parameter.base %w4 : view<2304x[%oproj_blocks]x34xi8> -> buffer
    scf.yield %wb5 : buffer
  } else {
  %w6 = command.parameter %parameters, "blk.{}.attn_output.weight"[%layer] : view<2304x[%oproj_cols]xbf16>
  %wb7 = command.parameter.base %w6 : view<2304x[%oproj_cols]xbf16> -> buffer
    scf.yield %wb7 : buffer
  }''')

# The four launches: contract only this card's columns, reading its slice of the
# full-width activation. n_rows, d_origin and d_stride stay whole because the
# partial sum is full hidden width on every card.
sub('''  kernel.launch @inkling_gemv_q8_0[%i2304, %i3072, %per_unit](%metadata, %o0, %i3072, %i2304, %o0, %o0, %i3072, %o0, %i2304, %i0, %c30, %pick3, %ab, %ob) : [index, index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    } else {
  kernel.launch @inkling_gemv_bf16[%i2304, %i3072, %per_unit](%metadata, %o0, %i3072, %i2304, %o0, %o0, %i3072, %o0, %i2304, %i0, %c30, %pick3, %ab, %ob) : [index, index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  } else {
    scf.if %isq82 {
  kernel.launch @inkling_gemm_q8_0[%i2304, %cap](%metadata, %o0, %i3072, %i2304, %o0, %o0, %i3072, %o0, %i2304, %i0, %c30, %pick3, %ab, %ob) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    } else {
  kernel.launch @inkling_gemm_wmma_bf16[%i2304, %cap](%metadata, %o0, %i3072, %i2304, %o0, %o0, %i3072, %o0, %i2304, %i0, %c30, %pick3, %ab, %ob) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  }''',
    '''  kernel.launch @inkling_gemv_q8_0[%i2304, %oproj_cols, %per_unit](%metadata, %o0, %oproj_cols, %i2304, %o0, %oproj_input_origin, %i3072, %o0, %i2304, %i0, %c30, %pick3, %ab, %ob) : [index, index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    } else {
  kernel.launch @inkling_gemv_bf16[%i2304, %oproj_cols, %per_unit](%metadata, %o0, %oproj_cols, %i2304, %o0, %oproj_input_origin, %i3072, %o0, %i2304, %i0, %c30, %pick3, %ab, %ob) : [index, index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  } else {
    scf.if %isq82 {
  kernel.launch @inkling_gemm_q8_0[%i2304, %cap](%metadata, %o0, %oproj_cols, %i2304, %o0, %oproj_input_origin, %i3072, %o0, %i2304, %i0, %c30, %pick3, %ab, %ob) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    } else {
  kernel.launch @inkling_gemm_wmma_bf16[%i2304, %cap](%metadata, %o0, %oproj_cols, %i2304, %o0, %oproj_input_origin, %i3072, %o0, %i2304, %i0, %c30, %pick3, %ab, %ob) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  }''')

open(p, "w").write(s)
print("patched dispatch/hooks_dense.loom (oproj column slice)")
