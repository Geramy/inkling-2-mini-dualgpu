"""Temporary measurement hook: gates only the two heavy expert GEMM launches.

Every command.parameter reference is left in place, so each stage still declares
the same parameter set and the service's stage comparison stays happy. Output is
meaningless with the GEMMs skipped; the point is the decode rate difference,
which bounds the share of a decode step the expert FFN math can contribute to a
tensor-parallel split.
"""
import sys

path = sys.argv[1]
src = open(path).read()


def sub(old, new, count=1):
    global src
    if src.count(old) != count:
        raise SystemExit("anchor %d/%d:\n%s" % (src.count(old), count, old[:160]))
    src = src.replace(old, new, count)


sub('config.decl @inkling.tokens : %value: index where [range(%value, 1, 2147483647)]\n',
    'config.decl @inkling.tokens : %value: index where [range(%value, 1, 2147483647)]\n'
    '\n'
    'config.decl @inkling.skip_expert_gemm : %value: index where [range(%value, 0, 1)]\n')

# The wide (prefill) path.
sub('''  scf.if %wide {
  kernel.launch @inkling_experts_routes(%cap, %i64, %ab, %tasks) : (index, index, buffer, buffer)
  kernel.launch @inkling_experts_gate_up_wmma[%cap](%cap, %wtype, %gate, %tasks, %gu3, %gus5, %act) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @inkling_experts_down_wmma[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  } else {''',
    '''  %skip_gemm = config.get @inkling.skip_expert_gemm : index
  %run_gemm = index.cmp eq, %skip_gemm, %i0 : index
  scf.if %wide {
  kernel.launch @inkling_experts_routes(%cap, %i64, %ab, %tasks) : (index, index, buffer, buffer)
  scf.if %run_gemm {
  kernel.launch @inkling_experts_gate_up_wmma[%cap](%cap, %wtype, %gate, %tasks, %gu3, %gus5, %act) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @inkling_experts_down_wmma[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  }
  } else {''')

# The decode path.
sub('''  scf.if %decode_rows {
  kernel.launch @inkling_experts_gate_up[%cap](%cap, %wtype, %gate, %tasks, %gu3, %gus5, %act) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  scf.if %down_w64 {
  kernel.launch @inkling_experts_down_w64[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  } else {
  kernel.launch @inkling_experts_down[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  }
  } else {
  kernel.launch @inkling_experts_routes(%cap, %i8, %ab, %tasks) : (index, index, buffer, buffer)
  kernel.launch @inkling_experts_gate_up[%cap](%cap, %wtype, %gate, %tasks, %gu3, %gus5, %act) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  scf.if %down_w64 {
  kernel.launch @inkling_experts_down_w64[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  } else {
  kernel.launch @inkling_experts_down[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  }
  }''',
    '''  scf.if %decode_rows {
  scf.if %run_gemm {
  kernel.launch @inkling_experts_gate_up[%cap](%cap, %wtype, %gate, %tasks, %gu3, %gus5, %act) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  scf.if %down_w64 {
  kernel.launch @inkling_experts_down_w64[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  } else {
  kernel.launch @inkling_experts_down[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  }
  }
  } else {
  kernel.launch @inkling_experts_routes(%cap, %i8, %ab, %tasks) : (index, index, buffer, buffer)
  scf.if %run_gemm {
  kernel.launch @inkling_experts_gate_up[%cap](%cap, %wtype, %gate, %tasks, %gu3, %gus5, %act) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  scf.if %down_w64 {
  kernel.launch @inkling_experts_down_w64[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  } else {
  kernel.launch @inkling_experts_down[%cap](%cap, %wtype, %act, %tasks, %dn4, %dns6, %dout) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  }
  }
  }''')

open(path, "w").write(src)
print("patched %s" % path)
