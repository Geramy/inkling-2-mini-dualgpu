#!/usr/bin/env python3
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PORT = os.environ.get("PORT", "8000")
MODEL = os.environ.get("MODEL", "tp0")
USERS = int(os.environ.get("USERS", "64"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "200"))
TIMEOUT = int(os.environ.get("TIMEOUT", "1800"))
OUT = os.environ.get("OUT", "")


def question(i):
    a, b = 101 + i * 7, 13 + i * 3
    return a, b, f"What is {a} times {b}? Reply with only the number."


def ask(i):
    a, b, text = question(i)
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "reasoning_effort": "none",
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
        {"Content-Type": "application/json"})
    start = time.time()
    try:
        raw = urllib.request.urlopen(req, timeout=TIMEOUT).read()
        content = json.loads(raw)["choices"][0]["message"].get("content") or ""
        numbers = re.findall(r"\d+", content)
        correct = bool(numbers) and int(numbers[-1]) == a * b
        return {"user": i, "status": 200, "correct": correct,
                "seconds": time.time() - start}
    except urllib.error.HTTPError as error:
        return {"user": i, "status": error.code, "correct": False,
                "seconds": time.time() - start,
                "error": error.read()[:200].decode(errors="replace")}
    except Exception as error:
        return {"user": i, "status": 0, "correct": False,
                "seconds": time.time() - start, "error": repr(error)[:200]}


started = time.time()
with ThreadPoolExecutor(USERS) as pool:
    results = list(pool.map(ask, range(USERS)))
wall = time.time() - started

ok = [r for r in results if r["status"] == 200]
wrong = [r for r in ok if not r["correct"]]
failed = [r for r in results if r["status"] != 200]
seconds = sorted(r["seconds"] for r in ok)
summary = {
    "users": USERS,
    "completed": len(ok),
    "correct": len(ok) - len(wrong),
    "wrong_answer": len(wrong),
    "failed": len(failed),
    "failure_codes": sorted({r["status"] for r in failed}),
    "wall_seconds": round(wall, 2),
    "latency_p50": round(statistics.median(seconds), 2) if seconds else None,
    "latency_p95": round(seconds[int(len(seconds) * 0.95) - 1], 2) if seconds else None,
    "latency_max": round(seconds[-1], 2) if seconds else None,
}
print(json.dumps(summary))
for r in failed[:5]:
    print("failed:", r)
if OUT:
    with open(OUT, "w") as handle:
        json.dump({"summary": summary, "results": results}, handle, indent=1)
sys.exit(0 if not failed and not wrong else 1)
