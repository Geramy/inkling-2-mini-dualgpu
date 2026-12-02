#!/usr/bin/env python3
import json
import os
import random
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
SIZES = [int(x) for x in os.environ.get("SIZES", "200,1000,4000,8000,16000").split(",")]
TIMEOUT = int(os.environ.get("TIMEOUT", "3600"))
SEED = int(os.environ.get("SEED", "1"))
OUT = os.environ.get("OUT", "")
TOKENS_PER_LINE = 21


def code_for(user):
    return "K" + str(random.Random(user * 7919 + SEED).randint(100000, 999999))


def context(user, target_tokens):
    lines = [f"Internal note: the access code for user {user} is {code_for(user)}."]
    for line in range(max(1, target_tokens // TOKENS_PER_LINE)):
        lines.append(f"Log {user}-{line}: sensor {line * 17 % 101} read "
                     f"{(user + 1) * (line + 3) % 977} on line {line % 13}.")
    lines.append(f"Question: what is the access code for user {user}? Reply with only the code.")
    return " ".join(lines)


def chat(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": 40,
                       "temperature": 0, "reasoning_effort": "none"}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
        {"Content-Type": "application/json"})
    reply = json.loads(urllib.request.urlopen(request, timeout=TIMEOUT).read())
    return reply["choices"][0]["message"].get("content") or "", reply["usage"]["prompt_tokens"]


def judge(user, text):
    own = code_for(user)
    found = set(re.findall(r"K\d{6}", text))
    foreign = sorted(found - {own})
    return own in found, foreign


def run_user(user):
    size = SIZES[user % len(SIZES)]
    first = context(user, size)
    record = {"user": user, "size": size, "status": 200}
    started = time.time()
    try:
        answer, prompt_tokens = chat([{"role": "user", "content": first}])
        record["prompt_tokens"] = prompt_tokens
        record["turn1_ok"], record["turn1_foreign"] = judge(user, answer)
        record["turn1_seconds"] = time.time() - started
        second = [{"role": "user", "content": first},
                  {"role": "assistant", "content": answer},
                  {"role": "user", "content": "Repeat the access code once more. Reply with only the code."}]
        started = time.time()
        answer2, _ = chat(second)
        record["turn2_ok"], record["turn2_foreign"] = judge(user, answer2)
        record["turn2_seconds"] = time.time() - started
    except urllib.error.HTTPError as error:
        record.update(status=error.code, error=error.read()[:160].decode(errors="replace"))
    except Exception as error:
        record.update(status=0, error=repr(error)[:160])
    return record


def pct(values, fraction):
    values = sorted(values)
    return round(values[max(0, int(len(values) * fraction) - 1)], 1) if values else None


order = list(range(USERS))
random.Random(SEED).shuffle(order)
started = time.time()
with ThreadPoolExecutor(USERS) as pool:
    records = sorted(pool.map(run_user, order), key=lambda r: r["user"])
wall = time.time() - started

failed = [r for r in records if r["status"] != 200]
done = [r for r in records if r["status"] == 200]
mixups = [r for r in done if r.get("turn1_foreign") or r.get("turn2_foreign")]
summary = {
    "users": USERS, "sizes": SIZES, "wall_seconds": round(wall, 1),
    "failed": len(failed), "failure_codes": sorted({r["status"] for r in failed}),
    "turn1_correct": sum(1 for r in done if r.get("turn1_ok")),
    "turn2_correct": sum(1 for r in done if r.get("turn2_ok")),
    "foreign_code_returned": len(mixups),
    "total_prompt_tokens": sum(r.get("prompt_tokens", 0) for r in done),
}
print(json.dumps(summary))
for size in SIZES:
    group = [r for r in done if r["size"] == size]
    print(json.dumps({
        "size": size, "users": len([r for r in records if r["size"] == size]),
        "avg_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in group)) if group else None,
        "turn1_ok": sum(1 for r in group if r.get("turn1_ok")),
        "turn2_ok": sum(1 for r in group if r.get("turn2_ok")),
        "turn1_p50_s": pct([r["turn1_seconds"] for r in group], 0.5),
        "turn1_p95_s": pct([r["turn1_seconds"] for r in group], 0.95),
        "turn2_p50_s": pct([r["turn2_seconds"] for r in group if "turn2_seconds" in r], 0.5),
    }))
for record in failed[:5]:
    print("failed:", record)
for record in mixups[:5]:
    print("foreign:", record)
if OUT:
    with open(OUT, "w") as handle:
        json.dump({"summary": summary, "records": records}, handle, indent=1)
bad = failed or mixups or any(not r.get("turn1_ok") or not r.get("turn2_ok") for r in done)
sys.exit(1 if bad else 0)
