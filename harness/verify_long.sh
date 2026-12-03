#!/bin/bash
# Longer completion from both shards so the reduce can be judged on the ANSWER
# rather than on coherence. Same lifecycle as trial.sh: foreground, teed, the
# server killed by the PID this script started, and the wait naming only the
# request PIDs.
PORT=$1; LABEL=$2; MAXTOK=${3:-200}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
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
D=$(dmesg 2>/dev/null | wc -l)
OK=1
for i in 0 1; do
  R=$(timeout 400 curl -s --max-time 390 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-ring2-s$i.json)
  S=$(printf '%s' "$R" | python3 -I -c 'import json,sys
t=sys.stdin.read()
try: print(json.loads(t).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')
  echo "[$LABEL] reg s$i: $S"
  [ "$S" = "registered" ] || { OK=0; echo "[$LABEL] body: $R"; }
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
  CPIDS=""
  for m in tp0 tp1; do ( timeout 900 curl -s --max-time 890 -X POST \
      http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
      -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 23?\"}],\"max_tokens\":$MAXTOK,\"temperature\":0}" \
      > /tmp/v_${LABEL}_$m 2>&1 ) & CPIDS="$CPIDS $!"; done
  wait $CPIDS
  for m in tp0 tp1; do echo "[$LABEL] ===== $m ====="; cat /tmp/v_${LABEL}_$m; echo; done
  if cmp -s /tmp/v_${LABEL}_tp0 /tmp/v_${LABEL}_tp1; then
    echo "[$LABEL] SHARDS BYTE-IDENTICAL except model name: $(diff <(sed 's/tp[01]//' /tmp/v_${LABEL}_tp0) <(sed 's/tp[01]//' /tmp/v_${LABEL}_tp1) >/dev/null && echo yes || echo no)"
  else
    diff <(sed 's/"model":"tp[01]"/"model":"X"/' /tmp/v_${LABEL}_tp0) \
         <(sed 's/"model":"tp[01]"/"model":"X"/' /tmp/v_${LABEL}_tp1) >/dev/null \
      && echo "[$LABEL] SHARDS IDENTICAL apart from the model name" \
      || echo "[$LABEL] SHARDS DIFFER"
  fi
  N=$(dmesg 2>/dev/null | tail -n +$((D+1)) | grep -c "page fault")
  echo "[$LABEL] VALID. new page faults: $N"
else
  echo "[$LABEL] INVALID - shards never reached ready"
fi
kill -9 $SPID 2>/dev/null; sleep 6
for c in card0 card2; do
  u=$(cat /sys/class/drm/$c/device/mem_info_vram_used)
  echo "[$LABEL] $c vram $((u/1048576)) MiB"
done
ps -eo pid,args | grep -q "[l]oom-serve" && echo "[$LABEL] WARNING server still alive" || echo "[$LABEL] cards clean"
