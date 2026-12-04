#!/bin/bash
# usage: [TEST=kvtest.py|swaptest.py] [ROWS=8 PENDING=128 CTX=32768 DEFEXTRA='{...}' SERVE_FLAGS='...'
#         BIN=path SPILL_DIR=dir] run_kv.sh LABEL PORT GPUS [PROGRAM_DIR]
set -u
H=$(cd "$(dirname "$0")" && pwd)
LABEL=$1; PORT=$2; GPUS=$3; PROG=${4:-}
BIN=${BIN:-$HOME/tp/loom-serve}
TEST=${TEST:-kvtest.py}
D=$HOME/tp/bench/$LABEL; mkdir -p "$D" "$HOME/analysis"
SRC=${PKG_SRC:-$HOME/tp/pkg-tp}; PKG=$SRC
if [ -n "$PROG" ]; then
  PKG=$D/pkg; rm -rf "$PKG"; mkdir -p "$PKG"
  cp -a "$SRC/." "$PKG/"; rm -rf "$PKG/program"; cp -a "$PROG" "$PKG/program"
fi
[ -n "${SPILL_DIR:-}" ] && { rm -rf "$SPILL_DIR"; mkdir -p "$SPILL_DIR"; }
python3 -I "$H/mkcfg.py" "$D" "$PKG" "$GPUS"
IFS=, read -r _ G1 <<< "$GPUS"
ARGS="--devices=$D/devices.json --model=$D/deploy-s0.json ${SERVE_FLAGS:-}"
[ -n "${G1:-}" ] && ARGS="$ARGS --model=$D/deploy-s1.json"
nohup setsid "$BIN" $ARGS --listen=127.0.0.1:$PORT > "$D/server.log" 2>&1 < /dev/null &
SP=$!
for i in $(seq 1 120); do
  grep -q '"event":"ready"' "$D/server.log" 2>/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "server died: $(grep -vE '^\s+0x' "$D/server.log" | tail -3)"; exit 1; }
  sleep 1
done
PORT=$PORT MODEL=bench0 OUT="$HOME/analysis/kv_$LABEL.json" python3 "$H/$TEST"
STATUS=$?
wget -qO- "http://127.0.0.1:$PORT/logz" 2>/dev/null | tail -3 > "$HOME/analysis/kv_$LABEL.logz"
kill $SP; sleep 3
exit $STATUS
