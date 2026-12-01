"""Temporary measurement hook: gates only the head vocab projection."""
import sys
p = sys.argv[1]
s = open(p).read()
old = """  scf.if %small5 {
    scf.if %isq86 {
  kernel.launch @inkling_gemv_q8_0["""
new = """  %skip_head = config.get @inkling.skip_head_gemv : index
  %run_head = index.cmp eq, %skip_head, %i0 : index
  scf.if %run_head {
  scf.if %small5 {
    scf.if %isq86 {
  kernel.launch @inkling_gemv_q8_0["""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
old2 = """  kernel.launch @inkling_gemm_wmma_bf16[%i200058, %sel_rows](%sel, %o0, %i2304, %i200058, %o0, %o0, %i2304, %o0, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  }
  scf.if %cap30 {"""
new2 = """  kernel.launch @inkling_gemm_wmma_bf16[%i200058, %sel_rows](%sel, %o0, %i2304, %i200058, %o0, %o0, %i2304, %o0, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  }
  }
  scf.if %cap30 {"""
assert s.count(old2) == 1, s.count(old2)
s = s.replace(old2, new2, 1)
decl = "config.decl @inkling.skip_head_gemv : %value: index where [range(%value, 0, 1)]\n\n"
s = decl + s
open(p, "w").write(s)
print("patched")
