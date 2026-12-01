"""Un-fuses the single-row expert combine, but only when sharded.

At one row - the decode case, and so the case that matters - the expert hook
fuses the combine, the short convolution and the residual add into
@inkling_conv_res_combine. That leaves no point at which the expert output
exists as a standalone partial, so a cross-card reduce has nothing to reduce.

The un-fusing is GATED on the shard count rather than unconditional, so a
single-card run keeps the fused kernel exactly as before. The fused pass and the
combine-then-conv_res pair compute the same arithmetic, but a fused pass may
accumulate in a different order than two passes communicating through memory,
and floating-point addition is not associative - so un-fusing unconditionally
could legitimately move the single-card digest. Guarding it keeps the
single-card path byte-identical to the original package, which is the property
the byte-identity gate exists to prove, and leaves the sharded path's
correctness to the instrument built for it: token equality at more than one
card.

The guard costs two conditions and no structural duplication: the expert hook
fuses only when it is both single-row AND unsharded, and post_ffn runs the
convolution whenever the expert hook did not fuse.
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
                             % (rel, src.count(old), want, old[:220]))
        src = src.replace(old, new, want)
    open(path, "w").write(src)
    print("patched %s" % rel)


# --- the expert hook fuses only when single-row AND unsharded ---------------
patch("dispatch/hooks_experts.loom", [
    # This file is generated, so a reader has to be told it no longer matches
    # its generator and why, or the next regeneration silently reverts the
    # un-fusing and the reduce loses its landing point again.
    ("""target.decl @inkling_execution""",
     """// DIVERGES FROM ITS GENERATOR. This file was produced by a generator that is
// not present in any repository on this machine, and it has been edited by hand
// since. Regenerating it will revert these edits.
//
// What changed, and why:
//
// 1. The single-row path used to fuse the expert combine with the short
//    convolution and the residual add into @inkling_conv_res_combine, leaving
//    no point at which the expert output existed as a standalone partial - so a
//    cross-card reduce had nothing to reduce. It now fuses only when it is both
//    single-row AND unsharded; otherwise the combine stands alone and writes
//    %y, with the convolution and residual following in @inkling_hook_post_ffn
//    as the multi-row path already did. The guard keeps a single-card run on
//    the original fused kernel, because the two routes need not agree bit for
//    bit and the single-card digest is load bearing.
//
// 2. The expert weight loops take inkling.expert_block_first and
//    inkling.expert_block_count, so a card contracts only its own NVFP4 blocks
//    of the 1152 expert channels.
//
// The ffn_post_conv.weight reference is retained even where the fused kernel
// that consumed it is not launched, because declaring a parameter for one shape
// and not another is what produces "stage parameter counts differ".
//
// If the generator is recovered, both changes belong in it rather than here.

config.decl @inkling.shards : %value: index where [range(%value, 1, 8)]

target.decl @inkling_execution"""),
    # The shard facts are defined where %down_w64 is, so they precede every use:
    # the two down selections come before the combine in this hook.
    ("""  %down_w64 = index.cmp eq, %down_wave, %i64 : index""",
     """  %down_w64 = index.cmp eq, %down_wave, %i64 : index
  %shards = config.get @inkling.shards : index
  // A local one, because %i1 is not defined until after this point.
  %one_shard = index.constant 1 : index
  %sharded = index.cmp ugt, %shards, %one_shard : index
  %true_i1 = scalar.constant true : i1
  %unsharded = scalar.xori %sharded, %true_i1 : i1
  // @inkling_experts_down_w64 does not honour the expert block range, so a
  // sharded run must never select it. It is dead on this hardware anyway - the
  // @inkling_rdna3 template that chooses a 64-wide wave does not apply to
  // gfx1201 - but a dead path that would be WRONG if revived is a landmine for
  // whoever first runs this on gfx11, so the selection is narrowed rather than
  // left to a comment. Split it if a gfx11 target ever matters.
  %w64_allowed = scalar.andi %down_w64, %unsharded : i1"""),
    ('''  scf.if %multi_rows {
  kernel.launch @inkling_experts_combine[%cap](%cap, %dout, %ob, %y) : [index](index, buffer, buffer, buffer)
  } else {
  %w23 = command.parameter %parameters, "blk.{}.ffn_post_conv.weight"[%layer] : view<9216xf32>
  %wb24 = command.parameter.base %w23 : view<9216xf32> -> buffer
  kernel.launch @inkling_conv_res_combine[%cap](%cap, %i4352, %convv, %bank_on, %bank_origin, %span_table, %arena, %y, %wb24, %cur, %bank, %dout, %ob) : [index](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  }''',
     '''  // Fuse only when there is nothing to reduce. A sharded run needs %y to exist
  // as a standalone partial, so it takes the combine even at one row.
  %single_row = scalar.xori %multi_rows, %true_i1 : i1
  %fuse = scalar.andi %single_row, %unsharded : i1
  // Referenced on both routes so every shape declares the same parameter set.
  %w23 = command.parameter %parameters, "blk.{}.ffn_post_conv.weight"[%layer] : view<9216xf32>
  %wb24 = command.parameter.base %w23 : view<9216xf32> -> buffer
  scf.if %fuse {
  kernel.launch @inkling_conv_res_combine[%cap](%cap, %i4352, %convv, %bank_on, %bank_origin, %span_table, %arena, %y, %wb24, %cur, %bank, %dout, %ob) : [index](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  } else {
  kernel.launch @inkling_experts_combine[%cap](%cap, %dout, %ob, %y) : [index](index, buffer, buffer, buffer)
  }'''),
    # Both down selections, the decode one and the mid-range one.
    ("""  scf.if %down_w64 {""", """  scf.if %w64_allowed {""", 2),
])

# --- post_ffn runs the convolution whenever the expert hook did not fuse ----
patch("dispatch/hooks_mix.loom", [
    ('''config.decl @inkling.spans : %value: index where [range(%value, 1, 2147483647)]''',
     '''config.decl @inkling.shards : %value: index where [range(%value, 1, 8)]

config.decl @inkling.spans : %value: index where [range(%value, 1, 2147483647)]'''),
    ('''  scf.if %multi_rows {
  %w1 = command.parameter %parameters, "blk.{}.ffn_post_conv.weight"[%layer] : view<9216xf32>
  %wb2 = command.parameter.base %w1 : view<9216xf32> -> buffer
  kernel.launch @inkling_conv_res[%cap](%cap, %i4352, %convv, %i0, %i0, %cE, %bank_on, %bank_origin, %span_table, %arena, %y, %wb2, %cur, %blocks, %bank) : [index](index, index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  }''',
     '''  // Runs whenever the expert hook did NOT fold this in, which is every case
  // except a single-row unsharded run. The two conditions have to stay each
  // other's complement; if one changes the other must.
  %conv_shards = config.get @inkling.shards : index
  %conv_sharded = index.cmp ugt, %conv_shards, %i1 : index
  %needs_conv = scalar.ori %multi_rows, %conv_sharded : i1
  %w1 = command.parameter %parameters, "blk.{}.ffn_post_conv.weight"[%layer] : view<9216xf32>
  %wb2 = command.parameter.base %w1 : view<9216xf32> -> buffer
  scf.if %needs_conv {
  kernel.launch @inkling_conv_res[%cap](%cap, %i4352, %convv, %i0, %i0, %cE, %bank_on, %bank_origin, %span_table, %arena, %y, %wb2, %cur, %blocks, %bank) : [index](index, index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  }'''),
])
print("done")
