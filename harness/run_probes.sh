#!/bin/bash
# Each probe runs in its own process so no earlier size's backing is still
# accounted when the next is asked for. Both cards' VRAM and GTT are read
# before and after each, because peer-imported storage lands in the peer's GTT
# and never appears in its VRAM.
#
# Ordering is deliberate: the decisive small and medium cases run first,
# because an 18 GiB spanning commit was observed to wedge its process in
# drm_exec_lock_obj for the whole timeout, and a wedge must not block the
# measurements that settle the mechanism.
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tooling/target/amdgpu/serve/device_group_test
vram() { for c in 0 2; do d=/sys/class/drm/card$c/device; printf "card%s[vram=%sMiB gtt=%sMiB] " $c $(($(cat $d/mem_info_vram_used)/1048576)) $(($(cat $d/mem_info_gtt_used)/1048576)); done; echo; }
KEEP='-e ^\[probe\] -e ^\[sweep\] -e ^\[pair\] -e OK\] -e FAILED\] -e SKIP'
run() { # run <label> <timeout> <env...> -- <gtest filter>
  local label=$1 tmo=$2; shift 2
  echo "---- $label"
  echo "host before: $(vram)"
  ( cd /root/src/hrx-system && env "$@" timeout "$tmo" $BIN 2>&1 ) \
    | grep -v "^  0x" | grep -e "^\[probe\]" -e "^\[sweep\]" -e "^\[pair\]" -e "OK\]" -e "FAILED\]" -e SKIP
  echo "host after:  $(vram)"
}
DM0=$(dmesg | wc -l)
echo "### per-card totals: vram_total=$(($(cat /sys/class/drm/card0/device/mem_info_vram_total)/1048576))MiB gtt_total=$(($(cat /sys/class/drm/card0/device/mem_info_gtt_total)/1048576))MiB"
echo "### baseline: $(vram)"

echo
echo "########## A. declared placement -> which card (device-local, 2 GiB) ##########"
run "placement attribution" 600 \
  --gtest_filter=DeviceGroupTest.DeclaredPlacementLandsBackingOnTheNamedCard

echo
echo "########## B. membership x backing x budget at 4 MiB ##########"
run "declaration matrix" 600 \
  --gtest_filter=DeviceGroupTest.BudgetedSpanningPoolPeerAccessByDeclaration

echo
echo "########## C. spanning budgeted, medium sizes, both placements ##########"
for PL in 0 1; do
  for SZ in 4194304 2147483648 8589934592; do
    run "SPAN placement=device$PL $((SZ/1048576)) MiB" 600 \
      LOOM_PROBE_BYTES=$SZ LOOM_PROBE_PLACEMENT=$PL LOOM_PROBE_MASK=span \
      --gtest_filter=DeviceGroupTest.BudgetedSpanningPoolPeerAccessAtRequestedSize
  done
done

echo
echo "########## D. device-local control at the same and larger sizes ##########"
for PL in 0 1; do
  for SZ in 8589934592 16501342208 19327352832; do
    run "LOCAL placement=device$PL $((SZ/1048576)) MiB" 600 \
      LOOM_PROBE_BYTES=$SZ LOOM_PROBE_PLACEMENT=$PL LOOM_PROBE_MASK=local \
      --gtest_filter=DeviceGroupTest.BudgetedSpanningPoolPeerAccessAtRequestedSize
  done
done

echo
echo "########## E. BOTH spanning budgeted pools at once, medium (span18 shape) ##########"
for SZ in 2147483648 8589934592; do
  run "PAIR $((SZ/1048576)) MiB each" 600 \
    LOOM_PROBE_PAIR_BYTES=$SZ \
    --gtest_filter=DeviceGroupTest.TwoSpanningBudgetedPoolsOnePerCard
done

echo
echo "########## new kernel log lines so far ##########"
dmesg | tail -n +$((DM0+1)) | grep -e "validate_and_fence" -e "WARNING" -e "amdgpu .*: pid" -e "non-zero when fini" | head -40
echo "### after A-E: $(vram)"
echo "DONE_SAFE_SECTIONS"
