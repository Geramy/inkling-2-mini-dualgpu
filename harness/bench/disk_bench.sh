#!/bin/bash
set -u

dir=${1:?usage: disk_bench.sh DIRECTORY [SIZES_MIB] [STREAMS]}
sizes=${2:-"64 256 1024"}
streams_list=${3:-"1 4"}
block=4M

mkdir -p "$dir"
trap 'rm -f "$dir"/bench.*' EXIT

wall() {
  local begin end
  begin=$(date +%s.%N)
  "$@"
  end=$(date +%s.%N)
  echo "$end - $begin" | bc -l
}

each() {
  local streams=$1 action=$2 size=$3 s
  for s in $(seq 1 "$streams"); do
    $action "$dir/bench.$s" "$size" &
  done
  wait
}

write_direct() { dd if=/dev/zero of="$1" bs=$block count=$(($2 / 4)) oflag=direct status=none; }
write_buffered() { dd if=/dev/zero of="$1" bs=$block count=$(($2 / 4)) conv=fdatasync status=none; }
read_direct() { dd if="$1" of=/dev/null bs=$block iflag=direct status=none; }
read_cold() { dd if="$1" iflag=nocache count=0 status=none; dd if="$1" of=/dev/null bs=$block status=none; }
read_warm() { dd if="$1" of=/dev/null bs=$block status=none; }

report() {
  local label=$1 size=$2 streams=$3 seconds=$4
  echo "$label size_mib=$size streams=$streams seconds=$seconds mb_per_s=$(echo "$size * $streams * 1.048576 / $seconds" | bc -l | xargs printf '%.0f')"
}

echo "start $(date -u +%FT%TZ) uptime_since=$(uptime -s) fs=$(findmnt -T "$dir" -no SOURCE,FSTYPE | tr ' ' :)"
for size in $sizes; do
  for streams in $streams_list; do
    report write_direct "$size" "$streams" "$(wall each "$streams" write_direct "$size")"
    report read_direct "$size" "$streams" "$(wall each "$streams" read_direct "$size")"
    rm -f "$dir"/bench.*
    report write_buffered "$size" "$streams" "$(wall each "$streams" write_buffered "$size")"
    report read_warm "$size" "$streams" "$(wall each "$streams" read_warm "$size")"
    report read_cold "$size" "$streams" "$(wall each "$streams" read_cold "$size")"
    rm -f "$dir"/bench.*
  done
done
echo "end $(date -u +%FT%TZ) uptime_since=$(uptime -s)"
