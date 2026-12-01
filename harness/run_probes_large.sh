#!/bin/bash
# The large cases, run only after the safe sections above. An 18 GiB spanning
# commit was observed to wedge its process in the kernel for the whole timeout,
# so these go last and each gets its own bounded timeout.
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tooling/target/amdgpu/serve/device_group_test
vram() { for c in 0 2; do d=/sys/class/drm/card$c/device; printf "card%s[vram=%sMiB gtt=%sMiB] " $c $(($(cat $d/mem_info_vram_used)/1048576)) $(($(cat $d/mem_info_gtt_used)/1048576)); done; echo; }
run() { local label=$1 tmo=$2; shift 2
  echo "---- $label"; echo "host before: $(vram)"
  ( cd /root/src/hrx-system && env "$@" timeout "$tmo" $BIN 2>&1 ) \
    | grep -v "^  0x" | grep -e "^\[probe\]" -e "^\[sweep\]" -e "^\[pair\]" -e "OK\]" -e "FAILED\]" -e SKIP
  echo "host after:  $(vram)"
}
DM0=$(dmesg | wc -l)
echo "### baseline: $(vram)"
echo "########## F. spanning budgeted, large, placement 0 then 1 ##########"
for SZ in 15099494400 16501342208 16642998272 17179869184; do
  run "SPAN placement=device0 $((SZ/1048576)) MiB" 420 \
    LOOM_PROBE_BYTES=$SZ LOOM_PROBE_PLACEMENT=0 LOOM_PROBE_MASK=span \
    --gtest_filter=DeviceGroupTest.BudgetedSpanningPoolPeerAccessAtRequestedSize
done
echo "########## G. BOTH pools at once, large (the span18 shape) ##########"
for SZ in 15099494400 16501342208 16642998272 19327352832; do
  run "PAIR $((SZ/1048576)) MiB each" 600 \
    LOOM_PROBE_PAIR_BYTES=$SZ \
    --gtest_filter=DeviceGroupTest.TwoSpanningBudgetedPoolsOnePerCard
done
echo "########## kernel log ##########"
dmesg | tail -n +$((DM0+1)) | grep -e "validate_and_fence" -e "WARNING" -e "amdgpu .*: pid" | head -40
echo "### final: $(vram)"
echo "DONE_LARGE"
