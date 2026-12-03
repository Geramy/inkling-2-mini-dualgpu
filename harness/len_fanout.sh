#!/bin/bash
# Four prompts of four DISTINCT token lengths, fired with no gap. If the two
# shards assign requests to rows independently, their serial=1 plans will show
# DIFFERENT length sequences. Equal-length prompts hid this before.
SHARDS=2; ROWS=${ROWS:-4}; PORT=${PORT:-9871}; LABEL=${1:-LEN}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_$LABEL.txt) 2>&1
python3 -I - "$ROWS" <<'PY'
import json,sys
rows=int(sys.argv[1])
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
for i in (0,1):
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":"29gib"}
    dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"64mib"}
json.dump(dev,open("/root/tp/devices-len.json","w"),indent=1)
for i in (0,1):
    json.dump({"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,"ring_pool":"ring.%d"%i,
      "model":{"path":"/root/tp/pkg-tp/model.json","preset":"chat-r9700"},
      "definition":{"kind":"text","context_capacity":262144,"rows":rows},
      "shards":2,"shard":i}, open("/root/tp/deploy-len-s%d.json"%i,"w"), indent=1)
print("descriptors rows=%d"%rows)
PY
# Four DISTINCT answers at four DISTINCT lengths (padding grows per row).
P0="What is 17 multiplied by 23? Reply with only the number."
P1="Here is one sentence of padding you must ignore completely. What is the capital city of France? Reply with only the city name."
P2="Here is one sentence of padding you must ignore completely. Here is a second sentence of padding to ignore as well. What color is a ripe banana? Reply with only the color."
P3="Here is one sentence of padding you must ignore completely. Here is a second sentence of padding to ignore as well. Here is a third sentence of padding that is also irrelevant. What is 100 divided by 4? Reply with only the number."
E0=391; E1=Paris; E2=ellow; E3=25
MODELS=${MODELS:-tp0}
setsid nohup $BIN --devices=/root/tp/devices-len.json --workers=8 --listen=127.0.0.1:$PORT > /root/tp/t_$LABEL.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
for i in 0 1; do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-len-s$i.json)
  echo "[$LABEL] reg s$i: $(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')"
done
sleep 20
pids=""
for r in 0 1 2 3; do
  eval "Q=\$P$r"
  for m in $MODELS; do
    ( timeout 300 curl -s --max-time 290 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d "$(python3 -I -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]}],"max_tokens":160,"temperature":0}))' "$m" "$Q")" \
      > /tmp/lp_${LABEL}_r${r}_$m 2>&1 ) & pids="$pids $!"
  done
done
wait $pids
OK=0
for r in 0 1 2 3; do
  eval "EX=\$E$r"
  for m in $MODELS; do
    V=$(python3 -I -c '
import json,sys
try:
  o=json.load(open(sys.argv[1])); m=o["choices"][0]["message"]; u=o.get("usage",{})
  t=(m.get("content") or "")+" "+(m.get("reasoning_content") or "")
  print(("OK " if sys.argv[2] in t else "WRONG ")+"pt="+str(u.get("prompt_tokens")))
except Exception: print("NORESPONSE pt=?")' /tmp/lp_${LABEL}_r${r}_$m "$EX")
    case "$V" in OK*) OK=$((OK+1));; esac
    echo "[$LABEL] row$r($EX) $m $V"
  done
done
echo "[$LABEL] CORRECT $OK/$((4 * $(echo $MODELS | wc -w)))"
kill -9 $SPID 2>/dev/null; sleep 8
echo "[$LABEL] ===== per-shard plan at the prefill step ====="
grep "PLANTRACE" /root/tp/t_$LABEL.log | grep "serial=1" | sed 's/^/   /'
for c in card0 card2; do echo -n "$c=$(( $(cat /sys/class/drm/$c/device/mem_info_vram_used)/1048576 ))MiB "; done; echo "[cleaned]"
