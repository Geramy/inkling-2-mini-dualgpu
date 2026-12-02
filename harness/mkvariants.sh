#!/bin/bash
# usage: mkvariants.sh SRC_PROGRAM_DIR OUT_DIR
set -eu
SRC=$1
OUT=$2
rm -rf "$OUT"; mkdir -p "$OUT"

setv() {
  local dir=$1 file=$2 sym=$3 new=$4
  awk -v S="@$sym(" -v N="$new" '
    index($0, S) { hit = 1 }
    hit && /%value = index\.constant [0-9]+ : index/ {
      sub(/index\.constant [0-9]+/, "index.constant " N); hit = 0; done = 1
    }
    { print }
    END { if (!done) exit 3 }
  ' "$dir/$file" > "$dir/$file.tmp" && mv "$dir/$file.tmp" "$dir/$file"
}

mk() { local n=$1; cp -a "$SRC" "$OUT/$n"; }

mk down_w32;  setv $OUT/down_w32  dispatch/hooks_experts.loom inkling_experts_down_wave_gfx1151 32
mk split4;    setv $OUT/split4    dispatch/hooks_attn.loom inkling_attn_split_blocks_gfx1151 4
mk xs2;       setv $OUT/xs2       lib/inkling/dense_vec.loom inkling_dense_xs_wg_per_unit_gfx11 2
mk xs8;       setv $OUT/xs8       lib/inkling/dense_vec.loom inkling_dense_xs_wg_per_unit_gfx11 8
mk grp2;      setv $OUT/grp2      lib/inkling/dense_vec.loom inkling_dense_group_wg_per_unit_gfx11 2
mk grp7;      setv $OUT/grp7      lib/inkling/dense_vec.loom inkling_dense_group_wg_per_unit_gfx11 7

for d in "$OUT"/*; do
  echo "$(basename "$d"): $(diff -rq "$SRC" "$d" | wc -l) file(s) differ; $(diff -r "$SRC" "$d" | grep -c '^[<>]') changed line(s)"
done
