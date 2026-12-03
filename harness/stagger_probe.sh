#!/bin/bash
# Does a long-running correct stream DEGRADE when a second row joins mid-decode?
# A starts alone and decodes for STAGGER seconds, then B is admitted. If the
# fault is in-packet multi-row, A's output turns to garbage partway through and
# the transition point is visible.
CTX=${CTX:-262144}; ROWS=${ROWS:-4}; POOL=${POOL:-29gib}; LABEL=${1:-STAG}
MAXTOK=${MAXTOK:-1200}; STAGGER=${STAGGER:-5}; PORT=${PORT:-9998}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_$LABEL.txt) 2>&1
LOG=/root/tp/t_$LABEL.log
Q="Count from 1 to 400, one number per line, nothing else."
echo "[$LABEL] shards=2 rows=$ROWS ctx=$CTX maxtok=$MAXTOK stagger=${STAGGER}s"
python3 -I - "$CTX" "$ROWS" "$POOL" <<'PY'
import json,sys
ctx,rows,pool=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
for i in (0,1):
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":pool}
    dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"64mib"}
json.dump(dev,open("/root/tp/devices-st.json","w"),indent=1)
for i in (0,1):
    json.dump({"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,"ring_pool":"ring.%d"%i,
      "model":{"path":"/root/tp/pkg-tp/model.json","preset":"chat-r9700"},
      "definition":{"kind":"text","context_capacity":ctx,"rows":rows},
      "shards":2,"shard":i}, open("/root/tp/deploy-st-s%d.json"%i,"w"), indent=1)
print("descriptors written")
PY
vram () { for c in card0 card2; do u=$(cat /sys/class/drm/$c/device/mem_info_vram_used); echo -n "$c=$((u/1048576))MiB "; done; echo "[$1]"; }
setsid nohup $BIN --devices=/root/tp/devices-st.json --workers=8 --listen=127.0.0.1:$PORT > $LOG 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
echo "[$LABEL] server pid $SPID readyz after ${i}x2s"
OK=1
for i in 0 1; do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-st-s$i.json)
  S=$(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')
  echo "[$LABEL] reg s$i: $S"; [ "$S" = "registered" ] || OK=0
done
[ "$OK" = "1" ] || { kill -9 $SPID; sleep 8; vram cleaned; echo "[$LABEL] INVALID"; exit 1; }
sleep 20
fire () { # $1=tag $2=maxtok
  for m in tp0 tp1; do
    ( timeout 1200 curl -s --max-time 1190 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"$Q\"}],\"max_tokens\":$2,\"temperature\":0}" \
      > /tmp/st_${LABEL}_$1_$m 2>&1 ) &
    echo $! >> /tmp/st_${LABEL}_pids
  done
}
rm -f /tmp/st_${LABEL}_pids
echo "[$LABEL] --- warm (single row, must be correct) ---"
fire warm 60; wait $(cat /tmp/st_${LABEL}_pids); rm -f /tmp/st_${LABEL}_pids
echo "[$LABEL] --- A alone, then B joins after ${STAGGER}s ---"
fire A $MAXTOK
sleep $STAGGER
fire B $MAXTOK
wait $(cat /tmp/st_${LABEL}_pids)
vram after
python3 -I - "$LABEL" <<'PY'
import json,re,sys
L=sys.argv[1]
def look(tag,m):
    p="/tmp/st_%s_%s_%s"%(L,tag,m)
    try: o=json.load(open(p))
    except Exception as e: print("  %s %s UNREADABLE %s"%(tag,m,str(e)[:60])); return
    try: msg=o["choices"][0]["message"]
    except Exception: print("  %s %s ERROR BODY %s"%(tag,m,json.dumps(o)[:140])); return
    c=msg.get("content") or ""; r=msg.get("reasoning_content") or ""
    u=o.get("usage",{})
    text=c if c.strip() else r
    which="content" if c.strip() else "reasoning"
    run=re.search(r"(.)\1{9,}",text)
    pos=run.start() if run else -1
    print("  %s %s completion=%s finish=%s src=%s len=%d"%(tag,m,u.get("completion_tokens"),o["choices"][0].get("finish_reason"),which,len(text)))
    if pos<0:
        print("     no degenerate run; head: %r"%text[:90])
        print("     tail: %r"%text[-90:])
    else:
        print("     DEGENERATES at char %d of %d (%.0f%% in)"%(pos,len(text),100.0*pos/max(len(text),1)))
        print("     just before: %r"%text[max(0,pos-80):pos])
print("[%s] ===== verdicts ====="%L)
for tag in ("warm","A","B"):
    for m in ("tp0","tp1"): look(tag,m)
PY
kill -9 $SPID 2>/dev/null; sleep 8
vram cleaned
ps -eo pid,args | grep -q "[l]oom-serve" && echo "[$LABEL] WARNING still alive" || echo "[$LABEL] cards clean"
