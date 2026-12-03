#!/bin/bash
set -u

ordinal=${1:?usage: run_gpu.sh ORDINAL OUT_DIR MODULE [REPETITIONS]}
out=${2:?usage: run_gpu.sh ORDINAL OUT_DIR MODULE [REPETITIONS]}
module=${3:?usage: run_gpu.sh ORDINAL OUT_DIR MODULE [REPETITIONS]}
repetitions=${4:-5}
bench=$(cd "$(dirname "$0")" && pwd)
config=${CONFIG:-$bench/config/tp2_decode.json}
batch=${BATCH:-64}
ring_bytes=${RING_BYTES:-402653184}
min_time_ms=${MIN_TIME_MS:-500}
kernel_log=${KERNEL_LOG:-sudo -n journalctl -k --no-pager}
allowed=${ALLOWED_ORDINALS:-"0 3"}
linked=$out/$module.loombc

case " $allowed " in
  *" $ordinal "*) ;;
  *) echo "loom ordinal $ordinal is not allowed; set ALLOWED_ORDINALS (now: $allowed)" >&2; exit 2 ;;
esac

[ -f "$linked" ] || { echo "missing $linked, run compile_all.sh first" >&2; exit 2; }

fault_count() {
  local count
  count=$($kernel_log 2> /dev/null | grep -ciE 'page fault|CmpltTO|device lost')
  [ -n "$count" ] || return 1
  echo "$count"
}

start_uptime=$(uptime -s)
start_faults=$(fault_count) || { echo "kernel log is not readable; set KERNEL_LOG to a command that prints it" >&2; exit 2; }
guard=$out/gpu/guard.log
mkdir -p "$out/gpu"
echo "$(date -u +%FT%TZ) start module=$module ordinal=$ordinal uptime_since=$start_uptime faults=$start_faults" >> "$guard"

names=$(loom-benchmark "$linked" --dry-run | jq -r '.benchmarks[].benchmark')

for repetition in $(seq 1 "$repetitions"); do
  directory=$out/gpu/$module/card$ordinal/rep$repetition
  mkdir -p "$directory"
  for name in $names; do
    if [ -n "${PREPASS:-}" ]; then
      loom-benchmark "$linked" --benchmark="@$name" --config-file="$config" --device="amdgpu://$ordinal" --measure=case_end_to_end --sanitizer=access --iterations=1 --warmup-iterations=0 --output="$directory/$name.prepass.json" > /dev/null 2>&1
    else
      loom-benchmark "$linked" --benchmark="@$name" --config-file="$config" --device="amdgpu://$ordinal" --measure=dispatch_complete --batch-size="$batch" --input-ring-min-bytes="$ring_bytes" --min-time-ms="$min_time_ms" --profile-final-batch="${PROFILE:-false}" --output="$directory/$name.json" > /dev/null 2>&1
    fi
    status=$?
    now_uptime=$(uptime -s)
    now_faults=$(fault_count) || now_faults=unreadable
    echo "$(date -u +%FT%TZ) rep=$repetition $name exit=$status uptime_since=$now_uptime faults=$now_faults" >> "$guard"
    if [ "$now_uptime" != "$start_uptime" ] || [ "$now_faults" != "$start_faults" ]; then
      echo "uptime or kernel fault count changed after $name; stopping" >&2
      exit 3
    fi
  done
done

echo "$(date -u +%FT%TZ) end module=$module ordinal=$ordinal uptime_since=$(uptime -s) faults=$(fault_count)" >> "$guard"
