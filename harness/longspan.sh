#!/bin/bash
# Is the broken axis the NUMBER OF SPANS or the number of prefill tokens?
# One request with a long prompt is one span with many tokens. If that is
# correct, the axis is span count alone.
PORT=${PORT:-9977}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_LONGSPAN.txt) 2>&1
setsid nohup $BIN --devices=/root/tp/devices-bp.json --workers=8 --listen=127.0.0.1:$PORT > /root/tp/t_LONGSPAN.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
echo "[LONGSPAN] readyz after ${i}x2s"
for i in 0 1; do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-bp-s$i.json)
  echo "[LONGSPAN] reg s$i: $(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')"
done
sleep 20
# one span, ~700 prompt tokens
python3 -I - <<'PY' > /tmp/longbody.json
import json
filler=("The quick brown fox jumps over the lazy dog near the riverbank at dawn. "*60)
json.dump({"model":"MODEL","messages":[{"role":"user","content":
  filler+" Ignoring all of the above text, what is 17 * 23?"}],
  "max_tokens":200,"temperature":0}, open("/dev/stdout","w"))
PY
for m in tp0 tp1; do
  sed "s/\"MODEL\"/\"$m\"/" /tmp/longbody.json > /tmp/longbody_$m.json
  timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" --data-binary @/tmp/longbody_$m.json > /tmp/ls_$m 2>&1 &
done
wait
for m in tp0 tp1; do
  python3 -I -c '
import json,sys,re
try:
  o=json.load(open(sys.argv[1])); msg=o["choices"][0]["message"]; u=o.get("usage",{})
  c=msg.get("content") or ""; r=msg.get("reasoning_content") or ""
  deg = bool(re.fullmatch(r"(.)\1{19,}", (c.strip() or "x")))
  print("[LONGSPAN] %s prompt_tokens=%s completion=%s verdict=%s" % (
    sys.argv[2], u.get("prompt_tokens"), u.get("completion_tokens"),
    "DEGENERATE" if deg else ("OK" if "391" in c+r else "WRONG")))
  print("   content: %r" % (c[:120],))
except Exception as e: print("[LONGSPAN] %s BROKEN %s" % (sys.argv[2], open(sys.argv[1]).read()[:160]))' /tmp/ls_$m $m
done
kill -9 $SPID 2>/dev/null; sleep 8
for c in card0 card2; do echo -n "$c=$(( $(cat /sys/class/drm/$c/device/mem_info_vram_used)/1048576 ))MiB "; done; echo "[cleaned]"
