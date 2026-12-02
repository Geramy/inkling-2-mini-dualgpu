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
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "256"))
SEED = int(os.environ.get("SEED", "1"))
OUT = os.environ.get("OUT", "")
TOKENS_PER_LINE = 21


def code_for(user):
    return "R" + str(random.Random(user * 7919 + SEED).randint(100000, 999999))


def context(user, target_tokens):
    lines = [f"Record {user} has the reference number {code_for(user)}."]
    for line in range(max(1, target_tokens // TOKENS_PER_LINE)):
        lines.append(f"Log {user}-{line}: sensor {line * 17 % 101} read "
                     f"{(user + 1) * (line + 3) % 977} on line {line % 13}.")
    lines.append(f"Question: what is the reference number of record {user}? Reply with only the reference number.")
    return " ".join(lines)


def chat(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS,
                       "temperature": 0, "reasoning_effort": "none"}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
        {"Content-Type": "application/json"})
    reply = json.loads(urllib.request.urlopen(request, timeout=TIMEOUT).read())
    usage = reply["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return reply["choices"][0]["message"].get("content") or "", usage["prompt_tokens"], cached


def judge(user, text):
    own = code_for(user)
    found = set(re.findall(r"R\d{6}", text))
    foreign = sorted(found - {own})
    return own in found, foreign


assert judge(0, code_for(0)) == (True, []), "needle format does not match the judge"


def run_user(user):
    size = SIZES[user % len(SIZES)]
    first = context(user, size)
    record = {"user": user, "size": size, "status": 200}
    started = time.time()
    try:
        answer, prompt_tokens, cached = chat([{"role": "user", "content": first}])
        record["prompt_tokens"] = prompt_tokens
        record["turn1_cached"] = cached
        record["turn1_ok"], record["turn1_foreign"] = judge(user, answer)
        record["turn1_text"] = answer[-120:]
        record["turn1_seconds"] = time.time() - started
        second = [{"role": "user", "content": first},
                  {"role": "assistant", "content": answer},
                  {"role": "user", "content": "What was that reference number again? Reply with only the reference number."}]
        started = time.time()
        answer2, prompt_tokens2, cached2 = chat(second)
        record["turn2_prompt_tokens"] = prompt_tokens2
        record["turn2_cached"] = cached2
        record["turn2_ok"], record["turn2_foreign"] = judge(user, answer2)
        record["turn2_text"] = answer2[-120:]
        record["turn2_seconds"] = time.time() - started
    except urllib.error.HTTPError as error:
        record.update(status=error.code, error=error.read()[:160].decode(errors="replace"))
    except Exception as error:
        record.update(status=0, error=repr(error)[:160])
    return record


def pct(values, fraction):
    values = sorted(values)
    return round(values[max(0, int(len(values) * fraction) - 1)], 1) if values else None


if os.environ.get("WARM", "1") == "1":
    chat([{"role": "user", "content": "Say hi."}])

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
    "turn1_cached_tokens": sum(r.get("turn1_cached", 0) for r in done),
    "turn2_prompt_tokens": sum(r.get("turn2_prompt_tokens", 0) for r in done),
    "turn2_cached_tokens": sum(r.get("turn2_cached", 0) for r in done),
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
