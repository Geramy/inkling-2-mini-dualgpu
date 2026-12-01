#!/bin/bash
# Deterministic single-prompt probe. $1 = model id, $2 = output file
set -u
M="$1"; OUT="$2"
read -r -d "" BODY <<JSON
{"model":"$M","messages":[{"role":"user","content":"List the first 10 prime numbers, separated by commas."}],"temperature":0,"top_p":1,"seed":12345,"max_tokens":128,"reasoning_effort":"none","stream":false}
JSON
curl -s --max-time 600 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "$BODY" > "$OUT"
