"""Fixes an out-of-bounds KV cache WRITE that my own kv_patch introduced.

THE BUG. attn_kv_append derives its head index from the thread decomposition -
%rem = group % 128 then %head = rem / 16 - so %head covers all EIGHT model
heads unconditionally, with no notion of which this card owns. kv_patch then
wrote %head_local = index.sub %head, %kv_heads_first, which UNDERFLOWS for
every head below this card's first. On shard 1 the first index is 4, so heads
0..3 give -4..-1, scaled by 32768 into a wild offset, and the kernel writes
outside its own KV plane.

attn_tile is NOT affected, and the contrast is the whole lesson. At
attn_tile:285 the index is built as wg_y + kv_heads_first from a grid sized to
this card's heads, so it is genuinely global and subtracting the first recovers
a valid local index. I applied the same subtraction to a kernel whose index was
never built that way, on the assumption that two kernels indexing the same
cache must index it the same way.

THE EVIDENCE IT PRODUCED. Ten amdgpu gfxhub page faults on 07:00.0 and none on
08:00.0 - shard 1 only, because shard 0 has kv_heads_first = 0 and the
subtraction is a no-op there. RW:0x1 marks a write. MAPPING_ERROR:0x0 with
PERMISSION_FAULTS:0x5 is the signature of an unmapped address rather than a
read-only mapping, because amdgpu installs no-permission PTEs for unmapped VA.
Eight faulting pages in four pairs of adjacent 4 KiB pages at a 32,768-byte
stride: the head stride, with K and V 16,384 apart inside it.

NO SINGLE-SHARD GATE COULD HAVE CAUGHT THIS, the fourth instance in this
project. At one shard kv_heads_first is 0, so the broken and the correct forms
are arithmetically identical - gate 11 passed on both digests with this bug
present, and so did gates 12 and 13.

THE FIX. Write cache entries for this card's OWN heads only, reading them from
the full-width activation buffer at the global column, which the existing
%col0 = head * 128 already computes. Unowned heads are skipped rather than
remapped. A kernel cannot raise a diagnostic, so the guard prevents the write
instead of detecting it; the companion assertion that names the mistake goes in
prepare.loom, where @require exists.
"""
import sys

root = sys.argv[1]

path = root + "/kernel/attn/attn_kv_append.loom"
src = open(path).read()

old = '''        // Local to this card, matching the reader in attn_tile: a page holds
        // 8/N heads and this is which of them, not which of the model's eight.
        %kv_heads_first_append = config.get @inkling.kv_heads_first : index
        %head_local = index.sub %head, %kv_heads_first_append : index
        %head_bytes = index.scale %head_local, %c32768 : index, offset -> offset
        %kind = scf.select %is_v, %c1, %c0 : index
        %kind_bytes = index.scale %kind, %c16384 : index, offset -> offset
        %col_bytes = index.scale %c8x, %c16_o : index, offset -> offset
        %o1 = index.add %tok_off, %head_bytes : offset
        %o2 = index.add %o1, %kind_bytes : offset
        %dst_off = index.add %o2, %col_bytes : offset
        %dst = buffer.view %state[%dst_off] : buffer -> view<8xf16>
        vector.store %value, %dst[0] : vector<8xf16>, view<8xf16>'''

new = '''        // THIS CARD OWNS ONLY SOME OF THE EIGHT HEADS, and %head here spans
        // all of them because it comes from the thread decomposition rather
        // than from a per-card grid. That is unlike attn_tile:285, where the
        // index is built as wg_y + kv_heads_first and subtracting the first
        // legitimately recovers a local index. Subtracting it here underflowed
        // for every head below this card and wrote outside the KV plane.
        //
        // Unowned heads are skipped. The activation column stays global, which
        // %col0 = head * 128 above already computes, because the activation
        // buffer is shared full width.
        %kv_heads_first_append = config.get @inkling.kv_heads_first : index
        %kv_heads_count_append = config.get @inkling.kv_heads_count : index
        %kv_head_end = index.add %kv_heads_first_append, %kv_heads_count_append : index
        %head_at_or_after = index.cmp uge, %head, %kv_heads_first_append : index
        %head_before_end = index.cmp ult, %head, %kv_head_end : index
        %owns_head = scalar.andi %head_at_or_after, %head_before_end : i1
        scf.if %owns_head {
        // Inside the guard the subtraction cannot underflow and the result is
        // below kv_heads_count by construction, so the write lands in this
        // card's own plane. The guard is the protection rather than an
        // assertion: a kernel cannot emit a diagnostic, and preventing the
        // write beats detecting it afterwards.
        %head_local = index.sub %head, %kv_heads_first_append : index
        %head_bytes = index.scale %head_local, %c32768 : index, offset -> offset
        %kind = scf.select %is_v, %c1, %c0 : index
        %kind_bytes = index.scale %kind, %c16384 : index, offset -> offset
        %col_bytes = index.scale %c8x, %c16_o : index, offset -> offset
        %o1 = index.add %tok_off, %head_bytes : offset
        %o2 = index.add %o1, %kind_bytes : offset
        %dst_off = index.add %o2, %col_bytes : offset
        %dst = buffer.view %state[%dst_off] : buffer -> view<8xf16>
        vector.store %value, %dst[0] : vector<8xf16>, view<8xf16>
        }'''

assert src.count(old) == 1, "append anchor matched %d times" % src.count(old)
open(path, "w").write(src.replace(old, new, 1))
print("patched kernel/attn/attn_kv_append.loom (write guarded to owned heads)")

# --- the diagnostic companion, where @require is available -----------------
pp = root + "/prepare.loom"
ps = open(pp).read()
pa = "  %kv_first_key = buffer.constant utf8(\"inkling.kv_heads_first\") : buffer"
pb = "\n".join([
    "  // The KV head range must lie inside the eight heads the model has. A card",
    "  // that believed it owned heads past the eighth would write outside its own",
    "  // cache plane, which took a card down once already. No single-shard gate",
    "  // can see it: at one shard the first index is zero and every head is owned.",
    "  %kvh_total = scalar.constant 8 : i64",
    "  %kvh_end = scalar.addi %kv_first, %kv_count : i64",
    "  %kvh_fits = scalar.cmpi ule, %kvh_end, %kvh_total : i64",
    "  %kvh_fits32 = scalar.extui %kvh_fits : i1 to i32",
    "  %kvh_error = buffer.constant utf8(\"this card believes it owns attention KV heads past the eight the model has, so appending to the cache would write outside its own plane\") : buffer",
    "  func.call @require(%kvh_fits32, %kvh_error) : (i32, buffer)",
    pa,
])
assert ps.count(pa) == 1, "prepare anchor matched %d times" % ps.count(pa)
open(pp, "w").write(ps.replace(pa, pb, 1))
print("patched prepare.loom (KV head range assertion)")
