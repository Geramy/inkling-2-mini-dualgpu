#!/bin/bash
# Reduce enabled, KV geometry unsharded (so no fault). Fire both requests, then
# look at where the time is going while they are in flight.
exec > >(tee /root/tp/out_HANGPROBE.txt) 2>&1
PORT=9991
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
bash rebuild.sh >/dev/null 2>&1 && python3 -I fullkv.py
setsid nohup $BIN --devices=/root/tp/devices-twopool.json --workers=8 \
  --listen=127.0.0.1:$PORT > /root/tp/t_HANGPROBE.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
for i in 0 1; do
  R=$(timeout 400 curl -s --max-time 390 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-ring2-s$i.json)
  echo "reg s$i: $(printf '%s' "$R" | python3 -I -c 'import json,sys
t=sys.stdin.read()
try: print(json.loads(t).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')"
done
sleep 20
for m in tp0 tp1; do ( timeout 120 curl -s --max-time 110 -X POST \
    http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 23?\"}],\"max_tokens\":8,\"temperature\":0}" \
    > /tmp/h_$m 2>&1 ) & CP="$CP $!"; done
sleep 25
echo "=== gpu_busy_percent while requests are in flight ==="
for c in card0 card2; do echo "$c $(cat /sys/class/drm/$c/device/gpu_busy_percent 2>/dev/null)"; done
echo "=== loom-serve threads not in plain sleep ==="
ps -L -o tid,stat,wchan:28,comm -p $SPID --no-headers | awk '$2 !~ /^S/ || $3 !~ /futex|do_poll|do_epoll|do_sys_poll/' | head -20
echo "=== thread count by wchan ==="
ps -L -o wchan:28 -p $SPID --no-headers | sort | uniq -c | sort -rn | head -10
echo "=== dmesg new ==="
dmesg 2>/dev/null | tail -3
wait $CP
echo "=== bodies ==="
for m in tp0 tp1; do printf "%s -> " "$m"; head -c 160 /tmp/h_$m; echo; done
kill -9 $SPID 2>/dev/null
