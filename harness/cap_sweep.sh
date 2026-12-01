#!/bin/bash
# ONE request, ONE row, increasing prompt length. Stage capacity is the live
# token count rounded up to a power of two, so this walks cap 32/64/128/256/512
# with concurrency removed entirely. Oracle: the answer 391 must appear.
SHARDS=${SHARDS:-2}; PORT=${PORT:-9945}; LABEL=${1:-CAP}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_$LABEL.txt) 2>&1
python3 -I - "$SHARDS" <<'PY'
import json,sys
shards=int(sys.argv[1])
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
for i in range(shards):
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":"29gib"}
    if shards>1:
        dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"64mib"}
json.dump(dev,open("/root/tp/devices-cap.json","w"),indent=1)
for i in range(shards):
    d={"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,
       "model":{"path":"/root/tp/pkg-tp/model.json","preset":"chat-r9700"},
       "definition":{"kind":"text","context_capacity":262144,"rows":4}}
    if shards>1: d["ring_pool"]="ring.%d"%i; d["shards"]=shards; d["shard"]=i
    json.dump(d,open("/root/tp/deploy-cap-s%d.json"%i,"w"),indent=1)
print("descriptors shards=%d"%shards)
PY
MODELS=""; for i in $(seq 0 $((SHARDS-1))); do MODELS="$MODELS tp$i"; done
setsid nohup $BIN --devices=/root/tp/devices-cap.json --workers=8 --listen=127.0.0.1:$PORT > /root/tp/t_$LABEL.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
echo "[$LABEL] shards=$SHARDS readyz after ${i}x2s"
for i in $(seq 0 $((SHARDS-1))); do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-cap-s$i.json)
  echo "[$LABEL] reg s$i: $(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')"
done
sleep 20
for pad in 0 6 20 50 120 300; do
  Q=$(python3 -I -c "
pad=$pad
filler=('Note the following irrelevant background detail. ' * ((pad+7)//8))[:max(0,pad*6)]
print((filler + ' Ignore all of the above. What is 17 multiplied by 23? Reply with only the number.').strip())")
  pids=""
  for m in $MODELS; do
    ( timeout 300 curl -s --max-time 290 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d "$(python3 -I -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]}],"max_tokens":120,"temperature":0}))' "$m" "$Q")" \
      > /tmp/cs_${LABEL}_${pad}_$m 2>&1 ) & pids="$pids $!"
  done
  wait $pids
  for m in $MODELS; do
    python3 -I -c '
import json,sys,re
try:
  o=json.load(open(sys.argv[1])); msg=o["choices"][0]["message"]; u=o.get("usage",{})
  c=(msg.get("content") or ""); r=(msg.get("reasoning_content") or "")
  pt=u.get("prompt_tokens") or 0
  cap=1
  while cap < pt: cap*=2
  v = "OK" if "391" in c+r else ("DEGENERATE" if re.fullmatch(r"(.)\1{19,}", c.strip() or "x") else "WRONG")
  print("[%s] pad=%-3s prompt_tokens=%-4s stage_cap~%-4s %s %s" % (sys.argv[3], sys.argv[4], pt, cap, sys.argv[2], v))
except Exception as e:
  print("[%s] pad=%-3s %s NORESPONSE" % (sys.argv[3], sys.argv[4], sys.argv[2]))' \
      /tmp/cs_${LABEL}_${pad}_$m $m $LABEL $pad
  done
done
kill -9 $SPID 2>/dev/null; sleep 8
for c in card0 card2; do echo -n "$c=$(( $(cat /sys/class/drm/$c/device/mem_info_vram_used)/1048576 ))MiB "; done; echo "[cleaned]"
