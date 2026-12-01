#!/bin/bash
# Throughput + resident VRAM for N=2 tensor parallelism. Foreground, teed,
# server killed by the PID this script started, wait naming only request PIDs.
PORT=${1:-9991}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_SPEED2.txt) 2>&1
LOG=/root/tp/t_SPEED2.log
PROMPT="Count from 1 to 400, one number per line, nothing else."

vram () { for c in card0 card2; do u=$(cat /sys/class/drm/$c/device/mem_info_vram_used); echo -n "$c=$((u/1048576))MiB "; done; echo "[$1]"; }

vram before
setsid nohup $BIN --devices=/root/tp/devices-twopool.json --workers=8 \
  --listen=127.0.0.1:$PORT > $LOG 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
echo "[SPEED2] server pid $SPID readyz after ${i}x2s"
OK=1
T0=$(date +%s)
for i in 0 1; do
  R=$(timeout 400 curl -s --max-time 390 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-ring2-s$i.json)
  S=$(printf '%s' "$R" | python3 -I -c 'import json,sys
t=sys.stdin.read()
try: print(json.loads(t).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')
  echo "[SPEED2] reg s$i: $S"
  [ "$S" = "registered" ] || { OK=0; echo "[SPEED2] body: $R"; }
done
sleep 20
echo "[SPEED2] register+prepare wall: $(( $(date +%s) - T0 ))s"
for m in tp0 tp1; do
  P=$(timeout 15 curl -s --max-time 12 http://127.0.0.1:$PORT/v1/models/$m | python3 -I -c 'import json,sys
t=sys.stdin.read()
try:
  o=json.loads(t); print("GONE" if "error" in o else (o.get("loom",{}).get("registration") or "?"))
except Exception: print("EMPTY")')
  echo "[SPEED2] $m phase: $P"; [ "$P" = "ready" ] || OK=0
done
[ "$OK" = "1" ] || { echo "[SPEED2] INVALID - never ready"; kill -9 $SPID; sleep 6; vram afterfail; exit 1; }
vram loaded_ctx32768

run_pair () {  # $1=label $2=max_tokens
  local L=$1 MT=$2 CPIDS="" S E
  S=$(date +%s%N)
  for m in tp0 tp1; do ( timeout 900 curl -s --max-time 890 -X POST \
      http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
      -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":$MT,\"temperature\":0}" \
      > /tmp/s_${L}_$m 2>&1 ) & CPIDS="$CPIDS $!"; done
  wait $CPIDS
  E=$(date +%s%N)
  echo "[SPEED2] $L elapsed_ms $(( (E-S)/1000000 ))"
  for m in tp0 tp1; do
    python3 -I -c 'import json,sys
o=json.load(open(sys.argv[1]))
u=o.get("usage",{}); c=o["choices"][0]
print("[SPEED2] '"$L"' %s prompt=%s completion=%s finish=%s" % (sys.argv[2],u.get("prompt_tokens"),u.get("completion_tokens"),c.get("finish_reason")))' /tmp/s_${L}_$m $m 2>/dev/null \
      || echo "[SPEED2] $L $m UNPARSEABLE: $(head -c 200 /tmp/s_${L}_$m)"
  done
}

run_pair warm 8
run_pair A 32
run_pair B 232
vram after_requests
kill -9 $SPID 2>/dev/null; sleep 8
vram cleaned
ps -eo pid,args | grep -q "[l]oom-serve" && echo "[SPEED2] WARNING server still alive" || echo "[SPEED2] cards clean"
