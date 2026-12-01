#!/bin/bash
# One bisection run that validates itself before its fault count means anything.
# $1 = port, $2 = label
PORT=$1; LABEL=$2
cd /root/tp
D=$(dmesg 2>/dev/null | wc -l)
echo "[$LABEL] dmesg baseline $D"
for m in tp0 tp1; do timeout 120 curl -s --max-time 110 -X POST http://127.0.0.1:$PORT/v1/models/unregister -H "Content-Type: application/json" -d "{\"model\":\"$m\",\"mode\":\"abort\"}" -o /dev/null 2>/dev/null; done
sleep 6
OK=1
for i in 0 1; do
  R=$(timeout 500 curl -s --max-time 490 -X POST http://127.0.0.1:$PORT/v1/models/register -H "Content-Type: application/json" --data-binary @deploy-ring2-s$i.json)
  S=$(echo "$R" | python3 -I -c "import json,sys;
t=sys.stdin.read()
try: print(json.loads(t).get(\"loom\",{}).get(\"registration\") or \"ERR\")
except Exception: print(\"EMPTY\")")
  echo "[$LABEL] reg s$i: $S"
  [ "$S" = "registered" ] || OK=0
done
sleep 30
for m in tp0 tp1; do
  P=$(timeout 15 curl -s --max-time 12 http://127.0.0.1:$PORT/v1/models/$m | python3 -I -c "import json,sys;
t=sys.stdin.read()
try:
  o=json.loads(t)
  print(\"GONE\" if \"error\" in o else (o.get(\"loom\",{}).get(\"registration\") or \"?\"))
except Exception: print(\"EMPTY\")")
  echo "[$LABEL] $m phase: $P"
  [ "$P" = "ready" ] || OK=0
done
if [ "$OK" != "1" ]; then echo "[$LABEL] INVALID RUN - shards never reached ready, fault count means nothing"; exit 0; fi
for m in tp0 tp1; do ( timeout 500 curl -s --max-time 490 -X POST http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 23?\"}],\"max_tokens\":8,\"temperature\":0}" > /tmp/bs_$m 2>&1 ) & done
wait
for m in tp0 tp1; do printf "[%s] %s -> " "$LABEL" "$m"; head -c 130 /tmp/bs_$m; echo; done
N=$(dmesg 2>/dev/null | tail -n +$((D+1)) | grep -c "page fault")
echo "[$LABEL] VALID RUN. new page faults: $N"
dmesg 2>/dev/null | tail -n +$((D+1)) | grep -E "RW:|address 0x" | head -4
