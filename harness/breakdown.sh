#!/bin/bash
# Cumulative decode-stage profile via the package own inkling.stop_after gate.
# Hook k runs iff stop_after >= k+1. N=1 (no options), sliced kernels (proven neutral).
set -u
for v in 0 4 5 6 7 8 9 12 13 15; do
  sed -i "s/^config.def @inkling.stop_after = .* : index/config.def @inkling.stop_after = $v : index/" /root/tp/pkg-tp/program/card_defaults.loom
  curl -s --max-time 60 -X POST http://127.0.0.1:8081/v1/models/unregister -H "Content-Type: application/json" -d "{\"model\":\"tp\",\"mode\":\"abort\"}" -o /dev/null
  sleep 12
  curl -s --max-time 60 -X POST http://127.0.0.1:8081/v1/models/register -H "Content-Type: application/json" --data-binary @/root/tp/deploy-tp.json -o /dev/null
  ok=no
  for i in $(seq 1 48); do
    s=$(curl -s --max-time 5 http://127.0.0.1:8081/v1/status)
    r=$(echo "$s" | python3 -I -c "import sys,json;d=json.load(sys.stdin);print(*[(m.get(\"loom\") or {}).get(\"registration\",\"?\") for m in d.get(\"data\",[])] or [\"none\"])" 2>/dev/null)
    [ "$r" = "ready" ] && { ok=yes; break; }
    if [ "$r" = "failed" ]; then
      echo "stop_after=$v REGISTRATION FAILED: $(echo "$s" | python3 -I -c "import sys,json;d=json.load(sys.stdin);print([(m.get(\"loom\") or {}).get(\"error\",{}).get(\"message\") for m in d.get(\"data\",[])][0])" 2>/dev/null)"
      break
    fi
    sleep 5
  done
  if [ "$ok" = "yes" ]; then
    echo "### stop_after=$v"
    timeout 600 python3 rate.py 2>&1 || echo "  rate.py failed"
  fi
done
sed -i "s/^config.def @inkling.stop_after = .* : index/config.def @inkling.stop_after = 99 : index/" /root/tp/pkg-tp/program/card_defaults.loom
echo DONE-restored-99
