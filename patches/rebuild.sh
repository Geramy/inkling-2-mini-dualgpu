#!/bin/bash
# Rebuilds pkg-tp/program from the pristine copy plus each patch, in order.
set -e
cd /root/tp
rm -rf pkg-tp/program
cp -a program.orig pkg-tp/program
python3 -I prepare_patch.py  pkg-tp/program/prepare.loom
python3 -I - <<PY
p="/root/tp/pkg-tp/program/prepare.loom"
s=open(p).read()
old="""  %c0_i64 = scalar.constant 0 : i64
  %c64 = scalar.constant 64 : i64"""
new="""  %c0_i64 = scalar.constant 0 : i64
  %c1_i64 = scalar.constant 1 : i64
  %c64 = scalar.constant 64 : i64"""
assert s.count(old)==1
open(p,"w").write(s.replace(old,new,1))
PY
python3 -I chat_patch.py     pkg-tp/program/control/chat.loom
python3 -I split_patch.py    pkg-tp/program
python3 -I head_split_patch.py pkg-tp/program
python3 -I ordinal2_patch.py   pkg-tp/program
python3 -I heads_patch.py      pkg-tp/program
python3 -I qkv_patch.py        pkg-tp/program
python3 -I wmma_patch.py       pkg-tp/program
python3 -I attn_patch.py       pkg-tp/program
python3 -I oproj_patch.py      pkg-tp/program
cp /root/tp/weights.tp.loom pkg-tp/weights.loom
python3 -I install_slice.py
python3 -I wire_patch.py       pkg-tp/program
python3 -I unfuse_patch.py     pkg-tp/program
if [ -z "$SKIP_REDUCE" ]; then python3 -I reduce_patch.py pkg-tp/program; else echo "SKIPPED reduce_patch (no peer exchange)"; fi
echo REBUILT
python3 -I kv_patch.py        pkg-tp/program
echo REBUILT-KV
python3 -I conv_narrow_patch.py pkg-tp/program
python3 -I resident_head_patch.py pkg-tp/program
echo REBUILT-HEAD
python3 -I resident_gateup_patch.py pkg-tp/program
echo REBUILT-GU
python3 -I bound_await_patch.py pkg-tp/program
python3 -I gate_exit_patch.py pkg-tp/program
python3 -I gate_bound_patch.py pkg-tp/program
echo REBUILT-AWAIT
python3 -I fix_kvappend_patch.py pkg-tp/program
echo REBUILT-KVFIX
python3 -I fix_kvpage_patch.py pkg-tp/program
echo REBUILT-KVPAGE
python3 -I fix_kvplane_patch.py pkg-tp/program
echo REBUILT-KVPLANE
python3 -I fix_downwmma_patch.py pkg-tp/program
echo REBUILT-DOWNWMMA
# Both of these edit kernel/peer_sync.loom, which reduce_patch.py CREATES. With
# SKIP_REDUCE=1 that file does not exist, so they must be guarded the same way
# the reduce itself is or the no-exchange arm fails on a missing file.
if [ -z "$SKIP_REDUCE" ]; then
python3 -I fix_peer_coherence_patch.py pkg-tp/program
echo REBUILT-PEERCOHERENCE
python3 -I fix_peer_fingerprint_patch.py pkg-tp/program
echo REBUILT-PEERFINGERPRINT
fi
