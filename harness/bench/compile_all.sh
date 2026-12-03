#!/bin/bash
set -u

program=${1:?usage: compile_all.sh PROGRAM_DIR OUT_DIR [MODULE...]}
out=${2:?usage: compile_all.sh PROGRAM_DIR OUT_DIR [MODULE...]}
shift 2
bench=$(cd "$(dirname "$0")" && pwd)
target=${TARGET:-amdgpu:gfx11-generic}
config=${CONFIG:-$bench/config/tp2_decode.json}
modules=${*:-ceiling_memory ceiling_wmma kernels_dense kernels_experts kernels_mix}

mkdir -p "$out"

if [ -n "${UNIT_COUNT:-}" ]; then
  scratch=$out/program_scratch
  rm -rf "$scratch"
  cp -r "$program" "$scratch"
  sed -i "s/%units = target.execution.unit.count : index/%units = index.constant $UNIT_COUNT : index/" "$scratch/lib/inkling/dense_vec.loom"
  program=$scratch
fi

common="config.loom card_defaults.loom dispatch/targets.loom lib/inkling/*.loom lib/vendor/q8_0.loom"

program_files() {
  case $1 in
    ceiling_memory) ;;
    ceiling_wmma) echo "$common kernel/dense/gemm_bf16_wmma.loom" ;;
    kernels_dense) echo "$common kernel/dense/*.loom" ;;
    kernels_experts) echo "$common kernel/experts/*.loom" ;;
    kernels_mix) echo "$common kernel/mix/*.loom" ;;
    kexp_multi|kexp_bits|router_nan|router_wide|combine_push) echo "$common kernel/experts/*.loom" ;;
    attn_gqa) echo "$common kernel/attn/attn_tile.loom" ;;
  esac
}

facts='[.target_resources.vector.final.register_count, .target_resources.scalar.final.register_count, .memory.local_bytes, .memory.private_bytes, .allocation.materialized_spill_storage_bytes, .target_resources.occupancy_percent, .workload.workgroup_size.flat, .emission.code_byte_count, .static_instruction_mix.wmma_count] | map(. // "-") | @tsv'

printf 'module\tbenchmark\tkernel\tvgpr\tsgpr\tlds_bytes\tprivate_bytes\tspill_bytes\toccupancy_pct\tworkgroup\tcode_bytes\twmma\n' > "$out/facts.tsv"

for module in $modules; do
  source=$bench/$module.loom
  [ -f "$source" ] || continue
  files=()
  for pattern in $(program_files "$module"); do
    for file in $program/$pattern; do files+=("$file"); done
  done
  linked=$out/$module.loombc
  if ! loom-link "$source" "${files[@]}" --mode=merge --to=bc --output="$linked" 2> "$out/$module.link.log"; then
    echo "$module link FAILED: $(head -c 300 "$out/$module.link.log")"
    continue
  fi
  names=$(loom-benchmark "$linked" --dry-run | jq -r '.benchmarks[].benchmark')
  for name in $names; do
    dry=$(loom-benchmark "$linked" --benchmark="@$name" --dry-run | jq -r '"work_items=\(.summary.planned.work_item_count) failures=\(.failures // [] | length)"')
    dir=$out/$module/$name
    rm -rf "$dir"
    loom-benchmark "$linked" --benchmark="@$name" --config-file="$config" --compile-only --target="$target" --artifact-bundle-dir="$dir" > /dev/null 2>&1
    failed=$(jq -r '(.failures // []) | length' "$dir/results.json" 2> /dev/null || echo '?')
    echo "$module $name dry_run: $dry compile_only_failures=$failed"
    if [ "$failed" != 0 ]; then
      jq -r '.failures[0] | "  " + (.message // "") + " " + ((.diagnostics // [])[0].message // "")' "$dir/results.json" 2> /dev/null | head -c 400
      echo
      continue
    fi
    manifest=$dir/compile_requests/manifest.json
    count=$(jq '.captures[0].requests | length' "$manifest")
    for index in $(seq 0 $((count - 1))); do
      file=$(jq -r ".captures[0].requests[$index].file" "$manifest")
      root=$(jq -r ".captures[0].requests[$index].roots[0].symbol" "$manifest")
      report=$dir/compile_requests/${file%.loombc}.report.json
      if loom-compile "$dir/compile_requests/$file" --root="@$root" --target="$target" --format=amdgpu-hsaco --output="$dir/compile_requests/${file%.loombc}.hsaco" --compile-report=summary --compile-report-output="$report" > /dev/null 2>&1; then
        printf '%s\t%s\t%s\t%s\n' "$module" "$name" "$root" "$(jq -r "$facts" "$report")" >> "$out/facts.tsv"
      else
        printf '%s\t%s\t%s\tCOMPILE_FAILED\n' "$module" "$name" "$root" >> "$out/facts.tsv"
      fi
    done
  done
done
