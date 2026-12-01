#!/bin/bash
BAZEL=$(ls /root/.cache/bazelisk/downloads/sha256/*/bin/bazel 2>/dev/null | head -1)
[ -z "$BAZEL" ] && { echo "NO BAZEL FOUND"; exit 1; }
echo "bazel: $BAZEL"
cd /root/src/hrx-system
echo "################ BUILD ################"
$BAZEL build //loom/src/loom/tools/loom-serve:loom-serve 2>&1 | tail -25
BS=${PIPESTATUS[0]}
echo "build exit=$BS"
[ "$BS" = "0" ] || { echo "BUILD FAILED - not testing"; exit 1; }
ls -l --time-style=+%H:%M /root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
echo "################ BURST: 4 agents fired simultaneously ################"
cd /root/tp
ps -eo pid,args | grep -q "[l]oom-serve" && { echo "ABORT: server already running"; exit 1; }
SHARDS=2 ROWS=4 NREQ=4 STAGGER=0 PORT=9981 bash batch_probe.sh FIX_BURST
