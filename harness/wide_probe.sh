#!/bin/bash
# ONE request, ONE span. Short prompt lands on a stage with cap<48 (scalar
# expert arm); long prompt lands on cap>=48 (the WMMA arm). If only the long
# one degenerates, the axis is token capacity and the %wide arm, not spans.
SHARDS=${SHARDS:-2}; PORT=${PORT:-9971}; LABEL=${1:-WIDE}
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
json.dump(dev,open("/root/tp/devices-wide.json","w"),indent=1)
for i in range(shards):
    d={"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,
       "model":{"path":"/root/tp/pkg-tp/model.json","preset":"chat-r9700"},
       "definition":{"kind":"text","context_capacity":262144,"rows":4}}
    if shards>1: d["ring_pool"]="ring.%d"%i; d["shards"]=shards; d["shard"]=i
    json.dump(d,open("/root/tp/deploy-wide-s%d.json"%i,"w"),indent=1)
print("descriptors written shards=%d"%shards)
PY
MODELS=""; for i in $(seq 0 $((SHARDS-1))); do MODELS="$MODELS tp$i"; done
setsid nohup $BIN --devices=/root/tp/devices-wide.json --workers=8 --listen=127.0.0.1:$PORT > /root/tp/t_$LABEL.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
echo "[$LABEL] shards=$SHARDS readyz after ${i}x2s"
for i in $(seq 0 $((SHARDS-1))); do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-wide-s$i.json)
  echo "[$LABEL] reg s$i: $(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')"
done
sleep 20
SHORT="What is 17 * 23?"
LONG="Consider the following arithmetic question with care and answer it precisely, giving no working whatsoever in your reply, because all that is needed here is the single final numeric result and absolutely nothing else besides it: what is 17 * 23?"
probe () { # $1=tag $2=prompt
  local tag=$1 p=$2 pids=""
  for m in $MODELS; do
    ( timeout 300 curl -s --max-time 290 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d "$(python3 -I -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]}],"max_tokens":200,"temperature":0}))' "$m" "$p")" \
      > /tmp/wp_${LABEL}_${tag}_$m 2>&1 ) & pids="$pids $!"
  done
  wait $pids
  for m in $MODELS; do
    python3 -I -c '
import json,sys,re
try:
  o=json.load(open(sys.argv[1])); msg=o["choices"][0]["message"]; u=o.get("usage",{})
  c=(msg.get("content") or ""); r=(msg.get("reasoning_content") or "")
  deg=bool(re.fullmatch(r"(.)\1{19,}", c.strip() or "x"))
  v="DEGENERATE" if deg else ("OK" if "391" in c+r else "NOCONTENT" if not c.strip() else "WRONG")
  print("[%s] %s %s prompt_tokens=%s completion=%s verdict=%s"%(sys.argv[3],sys.argv[2],sys.argv[4],u.get("prompt_tokens"),u.get("completion_tokens"),v))
  print("      %r"%((c or r)[:90],))
except Exception as e: print("[%s] %s %s BROKEN %s"%(sys.argv[3],sys.argv[2],sys.argv[4],open(sys.argv[1]).read()[:120]))' \
      /tmp/wp_${LABEL}_${tag}_$m $tag $LABEL $m
  done
}
echo "[$LABEL] --- SHORT prompt, one span, expect stage cap<48 (scalar expert arm) ---"
probe short "$SHORT"
echo "[$LABEL] --- LONG prompt, ONE span, expect stage cap>=48 (WMMA expert arm) ---"
probe long "$LONG"
kill -9 $SPID 2>/dev/null; sleep 8
for c in card0 card2; do echo -n "$c=$(( $(cat /sys/class/drm/$c/device/mem_info_vram_used)/1048576 ))MiB "; done; echo "[cleaned]"
