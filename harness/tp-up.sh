#!/bin/bash
# Brings up one text model sharded across both R9700s and leaves it serving.
#
#   ./tp-up.sh [PORT] [CONTEXT] [ROWS]
#
# Defaults: port 8080, context 262144 positions per row, 4 rows.
#
# Facts worth knowing before you use it:
#  - Weights load on the FIRST REQUEST, not at registration. A model reporting
#    phase "ready" holds only 247 MiB; the first request pays about 2 seconds
#    and then both cards sit at ~12.1 GiB.
#  - KV pages commit lazily, so over-subscribing CONTEXT does not fail here -
#    it fails mid-conversation when the pages are actually touched. 16 KiB per
#    position per card: 4 rows x 262144 needs 16 GiB per card of the 29 GiB pool.
#  - BOTH shards must be driven. Send each request to tp0 AND tp1; they are two
#    halves of one model, and each returns the same completion.
#  - One server at a time. Two concurrent servers destroy each other, and
#    rebuilding the model package while a server has it mapped causes
#    DEVICE_LOST. ./tp-down.sh first.
set -u
PORT=${1:-8080}; CONTEXT=${2:-262144}; ROWS=${3:-4}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
PKG=/root/tp/pkg-tp/model.json
cd /root/tp

if pgrep -x loom-serve >/dev/null; then
  echo "a loom-serve is already running (pid $(pgrep -x loom-serve | tr '\n' ' ')); ./tp-down.sh first" >&2
  exit 1
fi
[ -x "$BIN" ] || { echo "no binary at $BIN - build //loom/src/loom/tools/loom-serve:loom-serve" >&2; exit 1; }
[ -f "$PKG" ] || { echo "no model package at $PKG" >&2; exit 1; }

python3 -I - "$CONTEXT" "$ROWS" <<'PY'
import json, sys
context, rows = int(sys.argv[1]), int(sys.argv[2])
dev = {"devices": {"gpu0": {"uri": "amdgpu://0"}, "gpu1": {"uri": "amdgpu://1"}}, "pools": {}}
for i in (0, 1):
    dev["pools"]["store.%d" % i] = {"devices": ["gpu%d" % i],
                                    "placement": {"device": "gpu%d" % i},
                                    "memory_bytes": "29gib"}
    # Only the exchange region has to span both cards. Binding the whole weight
    # set through one spanning pool charges peer GART in proportion to the
    # weights, against an aperture that is half of system memory.
    dev["pools"]["ring.%d" % i] = {"devices": ["gpu0", "gpu1"],
                                   "placement": {"device": "gpu%d" % i},
                                   "memory_bytes": "64mib"}
json.dump(dev, open("/root/tp/devices-serve.json", "w"), indent=1)
for i in (0, 1):
    json.dump({"name": "tp%d" % i, "device": "gpu%d" % i,
               "pool": "store.%d" % i, "ring_pool": "ring.%d" % i,
               "model": {"path": "/root/tp/pkg-tp/model.json", "preset": "chat-r9700"},
               "definition": {"kind": "text", "context_capacity": context, "rows": rows},
               "shards": 2, "shard": i},
              open("/root/tp/deploy-serve-s%d.json" % i, "w"), indent=1)
print("descriptors: context=%d rows=%d, 29gib store per card, 64mib ring" % (context, rows))
PY

LOG=/root/tp/serve-$PORT.log
setsid nohup "$BIN" --devices=/root/tp/devices-serve.json --workers=8 \
  --listen=127.0.0.1:$PORT > "$LOG" 2>&1 &
SPID=$!
echo "$SPID" > /root/tp/serve-$PORT.pid
for i in $(seq 1 40); do
  sleep 2
  timeout 5 curl -s --max-time 4 "http://127.0.0.1:$PORT/readyz" >/dev/null 2>&1 && break
done
timeout 5 curl -s --max-time 4 "http://127.0.0.1:$PORT/readyz" >/dev/null 2>&1 || {
  echo "server never became ready; see $LOG" >&2; tail -5 "$LOG" >&2; exit 1; }
echo "server pid $SPID on 127.0.0.1:$PORT (log $LOG)"

for i in 0 1; do
  R=$(timeout 600 curl -s --max-time 590 -X POST "http://127.0.0.1:$PORT/v1/models/register" \
      -H "Content-Type: application/json" --data-binary @/root/tp/deploy-serve-s$i.json)
  S=$(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')
  echo "  shard $i: $S"
  [ "$S" = "registered" ] || { echo "  body: $(printf '%s' "$R" | head -c 400)" >&2; exit 1; }
done

for i in $(seq 1 30); do
  sleep 2
  A=$(timeout 10 curl -s --max-time 8 "http://127.0.0.1:$PORT/v1/models/tp0" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "?")
except Exception: print("?")')
  B=$(timeout 10 curl -s --max-time 8 "http://127.0.0.1:$PORT/v1/models/tp1" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "?")
except Exception: print("?")')
  [ "$A" = "ready" ] && [ "$B" = "ready" ] && break
done
echo "  tp0=$A tp1=$B"
[ "$A" = "ready" ] && [ "$B" = "ready" ] || { echo "shards did not reach ready" >&2; exit 1; }

cat <<TXT

ready on http://127.0.0.1:$PORT   (model names: tp0, tp1 - send to BOTH)

  curl -s http://127.0.0.1:$PORT/v1/chat/completions \\
    -H 'Content-Type: application/json' \\
    -d '{"model":"tp0","messages":[{"role":"user","content":"What is 17 * 23?"}],"max_tokens":200,"temperature":0}'

  /metrics, /v1/status and /v1/observe are live for phase timings.
  stop with:  ./tp-down.sh $PORT
TXT
