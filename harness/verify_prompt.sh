#!/bin/bash
# Same lifecycle as verify_long.sh but the prompt is an argument, so the result
# is not bounded by the one prompt the fix was developed against.
PORT=$1; LABEL=$2; MAXTOK=${3:-200}; PROMPT=$4
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_$LABEL.txt) 2>&1
setsid nohup $BIN --devices=/root/tp/devices-twopool.json --workers=8 \
  --listen=127.0.0.1:$PORT > /root/tp/t_$LABEL.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
echo "[$LABEL] prompt: $PROMPT"
D=$(dmesg 2>/dev/null | wc -l)
OK=1
for i in 0 1; do
  R=$(timeout 400 curl -s --max-time 390 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-ring2-s$i.json)
  S=$(printf '%s' "$R" | python3 -I -c 'import json,sys
t=sys.stdin.read()
try: print(json.loads(t).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')
  echo "[$LABEL] reg s$i: $S"; [ "$S" = "registered" ] || OK=0
done
sleep 20
for m in tp0 tp1; do
  P=$(timeout 15 curl -s --max-time 12 http://127.0.0.1:$PORT/v1/models/$m | python3 -I -c 'import json,sys
t=sys.stdin.read()
try:
  o=json.loads(t)
  print("GONE" if "error" in o else (o.get("loom",{}).get("registration") or "?"))
except Exception: print("EMPTY")')
  echo "[$LABEL] $m phase: $P"; [ "$P" = "ready" ] || OK=0
done
if [ "$OK" = "1" ]; then
  CPIDS=""
  for m in tp0 tp1; do ( timeout 900 curl -s --max-time 890 -X POST \
      http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
      -d "$(python3 -I -c 'import json,sys
print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]}],"max_tokens":int(sys.argv[3]),"temperature":0}))' "$m" "$PROMPT" "$MAXTOK")" \
      > /tmp/p_${LABEL}_$m 2>&1 ) & CPIDS="$CPIDS $!"; done
  wait $CPIDS
  for m in tp0 tp1; do
    echo "[$LABEL] --- $m content ---"
    python3 -I -c 'import json,sys
t=open(sys.argv[1]).read()
try:
  o=json.loads(t); c=o["choices"][0]["message"]
  print("content:", repr(c.get("content")))
  print("finish_reason:", o["choices"][0].get("finish_reason"))
except Exception as e: print("UNPARSEABLE", e, t[:200])' /tmp/p_${LABEL}_$m
  done
  diff <(sed 's/"model":"tp[01]"/"model":"X"/' /tmp/p_${LABEL}_tp0) \
       <(sed 's/"model":"tp[01]"/"model":"X"/' /tmp/p_${LABEL}_tp1) >/dev/null \
    && echo "[$LABEL] SHARDS IDENTICAL apart from the model name" \
    || echo "[$LABEL] SHARDS DIFFER"
  echo "[$LABEL] new page faults: $(dmesg 2>/dev/null | tail -n +$((D+1)) | grep -c 'page fault')"
else
  echo "[$LABEL] INVALID - shards never reached ready"
fi
kill -9 $SPID 2>/dev/null; sleep 6
for c in card0 card2; do u=$(cat /sys/class/drm/$c/device/mem_info_vram_used); echo "[$LABEL] $c vram $((u/1048576)) MiB"; done
