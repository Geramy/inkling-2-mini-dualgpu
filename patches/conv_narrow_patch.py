"""Stops the attention conv commit writing lanes for heads this card does not own.

The QKV split narrows the K/V projection to this card's heads (gemv.loom
computes its K/V row count as kv_heads * 128), so above one shard the raw K/V
buffers hold valid lanes only for owned heads. This kernel covered all 2048
channels regardless, which meant each card wrote STALE bytes - not redundant
ones - into the conv lanes of heads it does not own.

Those lanes are harmless where they land: the 6656-lane conv tap row partitions
disjointly into attention's K and V at sites 0 and 1024, the post-attention
convolution at site 2048 and the post-FFN convolution at site 4352, since
2048 + 2304 + 2304 = 6656 and three tap rows give the 19968 lanes of
conv_visit_bytes. mix_states and conv_res are launched at sites 2048 and 4352
and conv_res bounds its site argument to [0, 6656], so nothing outside
attention reads lanes 0..2047 and no mixer state is corrupted.

The narrowing is done anyway because it is unconditionally safe while full
coverage is safe only so long as that partition holds. Writing stale state that
happens to be read by nobody is a hazard maintained by an invariant three
kernels away, and the guard costs one comparison per channel.
"""
import sys

path = sys.argv[1] + "/kernel/attn/attn_conv_commit.loom"
src = open(path).read()

decls = '''config.decl @inkling.kv_heads_first : %value: index where [range(%value, 0, 7)]

config.decl @inkling.kv_heads_count : %value: index where [range(%value, 1, 8)]

'''

anchor_local = '''    %local = index.rem %channel, %c1024 : index
'''
own = '''    %local = index.rem %channel, %c1024 : index
    // This card's heads only. The channel carries kv_head * 128 + dim within
    // each of the K and V banks, so the owning head is the channel's high part.
    // At one shard the first index is zero and the count is eight, so every
    // channel is owned and the guard is always taken.
    %c128 = index.constant 128 : index
    %kvh_first = config.get @inkling.kv_heads_first : index
    %kvh_count = config.get @inkling.kv_heads_count : index
    %kvh_end = index.add %kvh_first, %kvh_count : index
    %head = index.div %local, %c128 : index
    %at_or_after = index.cmp uge, %head, %kvh_first : index
    %before_end = index.cmp ult, %head, %kvh_end : index
    %owned = scalar.andi %at_or_after, %before_end : i1
'''

loop = '''    scf.for %j = [%c0 to %c3 step %c1] {'''
loop_guarded = '''    scf.if %owned {
    scf.for %j = [%c0 to %c3 step %c1] {'''

close = '''      view.store %x, %state_view[%dst] : f32, view<19968xf32>
    }
  }
  func.return
}'''
close_guarded = '''      view.store %x, %state_view[%dst] : f32, view<19968xf32>
    }
    }
  }
  func.return
}'''

for old, new in ((anchor_local, own), (loop, loop_guarded), (close, close_guarded)):
    if src.count(old) != 1:
        raise SystemExit("anchor %d times:\n%s" % (src.count(old), old[:160]))
    src = src.replace(old, new, 1)

if "config.decl @inkling.kv_heads_first" not in src:
    src = decls + src

open(path, "w").write(src)
print("patched kernel/attn/attn_conv_commit.loom (commit narrowed to owned heads)")
