#!/bin/bash
# One bisection trial, end to end, leaving the cards clean.
#   trial.sh <port> <label> [origin-to-zero]
# A trial validates itself: if both shards do not reach ready, the fault count
# means nothing and it says so instead of reporting a number.
PORT=$1; LABEL=$2; ORIGIN=$3
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp

bash rebuild.sh >/dev/null 2>&1 || { echo "[$LABEL] REBUILD FAILED"; exit 1; }
if [ -n "$ORIGIN" ]; then
  case "$ORIGIN" in
    kv|heads|vocab|expert) python3 -I zero_origin.py "$ORIGIN" || exit 1 ;;
    kvext:*) python3 -I kvext.py "${ORIGIN#kvext:}" || exit 1 ;;
    *) python3 -I "$ORIGIN.py" || exit 1 ;;
  esac
else echo "[$LABEL] no origin forced (control)"; fi

exec > >(tee /root/tp/out_$LABEL.txt) 2>&1
LOG=/root/tp/t_$LABEL.log
setsid nohup $BIN --devices=/root/tp/devices-twopool.json --workers=8 \
  --listen=127.0.0.1:$PORT > $LOG 2>&1 &
SPID=$!
for i in $(seq 1 40); do
  sleep 2
  timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break
done
echo "[$LABEL] server pid $SPID readyz after ${i}x2s"

D=$(dmesg 2>/dev/null | wc -l)          # baseline reset per trial
OK=1
for i in 0 1; do
  R=$(timeout 400 curl -s --max-time 390 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-ring2-s$i.json)
  S=$(printf '%s' "$R" | python3 -I -c 'import json,sys
t=sys.stdin.read()
try: print(json.loads(t).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')
  echo "[$LABEL] reg s$i: $S"
  [ "$S" = "registered" ] || OK=0
done
sleep 20
for m in tp0 tp1; do
  P=$(timeout 15 curl -s --max-time 12 http://127.0.0.1:$PORT/v1/models/$m | python3 -I -c 'import json,sys
t=sys.stdin.read()
try:
  o=json.loads(t)
  print("GONE" if "error" in o else (o.get("loom",{}).get("registration") or "?"))
except Exception: print("EMPTY")')
  echo "[$LABEL] $m phase: $P"
  [ "$P" = "ready" ] || OK=0
done

if [ "$OK" = "1" ]; then
  for m in tp0 tp1; do ( timeout 300 curl -s --max-time 290 -X POST \
      http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
      -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 23?\"}],\"max_tokens\":8,\"temperature\":0}" \
      > /tmp/t_${LABEL}_$m 2>&1 ) & CPIDS="$CPIDS $!"; done
  wait $CPIDS
  for m in tp0 tp1; do printf "[%s] %s -> " "$LABEL" "$m"; head -c 200 /tmp/t_${LABEL}_$m; echo; done
  N=$(dmesg 2>/dev/null | tail -n +$((D+1)) | grep -c "page fault")
  echo "[$LABEL] VALID TRIAL. new page faults: $N"
  dmesg 2>/dev/null | tail -n +$((D+1)) | grep -E "page fault \(|FAULT_STATUS|RW:" | sed "s/^/[$LABEL] /" | head -6
else
  N=$(dmesg 2>/dev/null | tail -n +$((D+1)) | grep -c "page fault")
  echo "[$LABEL] INVALID TRIAL - shards never reached ready; fault count ($N) means nothing"
fi

kill -9 $SPID 2>/dev/null; sleep 5
for c in card0 card2; do
  u=$(cat /sys/class/drm/$c/device/mem_info_vram_used)
  g=$(cat /sys/class/drm/$c/device/mem_info_gtt_used)
  echo "[$LABEL] $c vram $((u/1048576)) MiB gtt $((g/1048576)) MiB"
done
ps -eo pid,args | grep -q "[l]oom-serve" && echo "[$LABEL] WARNING server still alive" || echo "[$LABEL] cards clean"
