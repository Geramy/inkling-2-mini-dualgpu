#!/usr/bin/env python3
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from kvneedle import FOLLOW_UP, chat, code_for, context, failure, judge

USERS = int(os.environ.get("USERS", "64"))
SIZES = [int(x) for x in os.environ.get("SIZES", "200,1000,4000,8000,16000").split(",")]
SEED = int(os.environ.get("SEED", "1"))
OUT = os.environ.get("OUT", "")


def run_user(user):
    size = SIZES[user % len(SIZES)]
    first = context(user, size)
    record = {"user": user, "size": size, "status": 200}
    started = time.time()
    try:
        answer, prompt_tokens, cached = chat([{"role": "user", "content": first}])
        record.update(prompt_tokens=prompt_tokens, turn1_cached=cached, turn1_text=answer[-120:],
                      turn1_seconds=time.time() - started)
        record["turn1_ok"], record["turn1_foreign"] = judge(user, answer)
        history = [{"role": "user", "content": first},
                   {"role": "assistant", "content": answer},
                   {"role": "user", "content": FOLLOW_UP}]
        started = time.time()
        answer2, prompt_tokens2, cached2 = chat(history)
        record.update(turn2_prompt_tokens=prompt_tokens2, turn2_cached=cached2,
                      turn2_text=answer2[-120:], turn2_seconds=time.time() - started)
        record["turn2_ok"], record["turn2_foreign"] = judge(user, answer2)
    except Exception as error:
        record.update(failure(error))
    return record


def percentile(values, fraction):
    values = sorted(values)
    return round(values[max(0, int(len(values) * fraction) - 1)], 1) if values else None


def size_row(size, records, done):
    group = [r for r in done if r["size"] == size]
    return {
        "size": size, "users": sum(1 for r in records if r["size"] == size),
        "avg_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in group)) if group else None,
        "turn1_ok": sum(1 for r in group if r.get("turn1_ok")),
        "turn2_ok": sum(1 for r in group if r.get("turn2_ok")),
        "turn1_p50_s": percentile([r["turn1_seconds"] for r in group], 0.5),
        "turn1_p95_s": percentile([r["turn1_seconds"] for r in group], 0.95),
        "turn2_p50_s": percentile([r["turn2_seconds"] for r in group if "turn2_seconds" in r], 0.5),
    }


def main():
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
        print(json.dumps(size_row(size, records, done)))
    for record in failed[:5]:
        print("failed:", record)
    for record in mixups[:5]:
        print("foreign:", record)
    if OUT:
        with open(OUT, "w") as handle:
            json.dump({"summary": summary, "records": records}, handle, indent=1)
    wrong = any(not r.get("turn1_ok") or not r.get("turn2_ok") for r in done)
    sys.exit(1 if failed or mixups or wrong else 0)


if __name__ == "__main__":
    main()
