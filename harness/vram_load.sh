#!/bin/bash
# Registers a deployment, drives a long generation, and samples card 1 VRAM
# while that generation is in flight rather than right after ready.
set -u
TAG=$1; DEPLOY=$2
curl -s --max-time 60 -X POST http://127.0.0.1:8081/v1/models/unregister -H "Content-Type: application/json" -d "{\"model\":\"tp\",\"mode\":\"abort\"}" -o /dev/null
sleep 12
echo "[$TAG] vram idle (no model):      $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used)"
curl -s --max-time 60 -X POST http://127.0.0.1:8081/v1/models/register -H "Content-Type: application/json" --data-binary @"$DEPLOY" -o /dev/null
for i in $(seq 1 60); do
  s=$(curl -s --max-time 5 http://127.0.0.1:8081/v1/status)
  r=$(echo "$s" | python3 -I -c "import sys,json;d=json.load(sys.stdin);print(*[(m.get(\"loom\") or {}).get(\"registration\",\"?\") for m in d.get(\"data\",[])] or [\"none\"])" 2>/dev/null)
  [ "$r" = "ready" ] && break
  if [ "$r" = "failed" ]; then
    echo "[$TAG] REGISTRATION FAILED: $(echo "$s" | python3 -I -c "import sys,json;d=json.load(sys.stdin);print([(m.get(\"loom\") or {}).get(\"error\",{}).get(\"message\") for m in d.get(\"data\",[])][0])" 2>/dev/null)"
    exit 1
  fi
  sleep 5
done
echo "[$TAG] vram post-ready:           $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used)"
curl -s --max-time 300 http://127.0.0.1:8081/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"tp\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a 1500 word essay about the history of cartography.\"}],\"max_tokens\":1200,\"temperature\":0}" -o /dev/null &
GEN=$!
sleep 8
echo "[$TAG] VRAM UNDER LOAD:           $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used)"
sleep 4
echo "[$TAG] VRAM UNDER LOAD (again):   $(cat /sys/bus/pci/devices/0000:07:00.0/mem_info_vram_used)"
wait $GEN 2>/dev/null || true
