#!/usr/bin/env python3
import json
import os
import random
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor

from kvneedle import (FOLLOW_UP, SEED, chat, chat_message, context, failure,
                      history_message, judge, request)

USERS = int(os.environ.get("USERS", "16"))
SIZES = [int(x) for x in os.environ.get("SIZES", "1000,4000,8000,12000").split(",")]
SPILL_DIR = os.environ.get("SPILL_DIR", "")
CORRUPT = os.environ.get("CORRUPT", "0") == "1"
WORKERS = int(os.environ.get("WORKERS", "8"))
OUT = os.environ.get("OUT", "")


def spill_files():
    if not SPILL_DIR or not os.path.isdir(SPILL_DIR):
        return []
    return sorted((name, os.path.getsize(os.path.join(SPILL_DIR, name)))
                  for name in os.listdir(SPILL_DIR))


def plant(user):
    first = context(user, SIZES[user % len(SIZES)])
    record = {"user": user, "first": first}
    try:
        message, prompt_tokens, _ = chat_message([{"role": "user", "content": first}],
                                                 {"X-Loom-Session": f"s{user}"})
        record.update(prompt_tokens=prompt_tokens, assistant=history_message(message))
        record["planted_ok"] = judge(user, message.get("content") or "")[0]
    except Exception as error:
        record.update(failure(error))
    return record


def control(path, headers=None, attempts=40, method="POST"):
    for attempt in range(attempts):
        try:
            return request(method, path, None, headers).read()
        except urllib.error.HTTPError as error:
            if error.code != 503 or attempt == attempts - 1:
                raise
            time.sleep(0.5)


def park(user):
    try:
        control(f"/v1/checkpoints/c{user}", {"X-Loom-Session": f"s{user}"})
        control(f"/v1/checkpoints/c{user}/suspend")
        return {"user": user, "parked": True}
    except Exception as error:
        return {"user": user, "parked": False, **failure(error)}


def prepare(user):
    record = plant(user)
    record["parked"] = False
    if record.get("planted_ok"):
        result = park(user)
        record["parked"] = result["parked"]
        if not result["parked"]:
            record["park_error"] = result
    return record


def resume(record):
    user = record["user"]
    history = [{"role": "user", "content": record["first"]},
               record["assistant"],
               {"role": "user", "content": FOLLOW_UP}]
    try:
        answer, prompt_tokens, cached = chat(history, {"X-Loom-Checkpoint": f"c{user}"})
        ok, foreign = judge(user, answer)
        return {"user": user, "status": 200, "ok": ok, "foreign": foreign,
                "prompt_tokens": prompt_tokens, "cached": cached, "text": answer[-100:]}
    except Exception as error:
        return {"user": user, "ok": False, "foreign": [], **failure(error)}


def release(user):
    try:
        control(f"/v1/checkpoints/c{user}", method="DELETE")
        return {"user": user, "released": True}
    except Exception as error:
        return {"user": user, "released": False, **failure(error)}


def main():
    chat([{"role": "user", "content": "Say hi."}])
    summary = {"users": USERS, "sizes": SIZES}
    with ThreadPoolExecutor(WORKERS) as pool:
        prepared = list(pool.map(prepare, range(USERS)))
        good = [r for r in prepared if r.get("planted_ok")]
        summary["planted_ok"] = len(good)
        summary["parked"] = sum(1 for r in prepared if r["parked"])
        summary["park_errors"] = [r["park_error"] for r in prepared if r.get("park_error")][:3]

        files = spill_files()
        summary["spill_files_after_suspend"] = len(files)
        summary["spill_bytes_after_suspend"] = sum(size for _, size in files)

        corrupted = None
        if CORRUPT and files:
            name, size = max(files, key=lambda item: item[1])
            with open(os.path.join(SPILL_DIR, name), "r+b") as handle:
                handle.truncate(size // 2)
            corrupted = name
        summary["corrupted_file"] = corrupted

        order = [r for r in good if r["parked"]]
        random.Random(SEED).shuffle(order)
        resumed = list(pool.map(resume, order))
        released = list(pool.map(release, [r["user"] for r in good]))

    ok = [r for r in resumed if r.get("ok")]
    failed = [r for r in resumed if r.get("status") != 200]
    wrong = [r for r in resumed if r.get("status") == 200 and not r["ok"]]
    foreign = [r for r in resumed if r.get("foreign")]
    summary.update(
        resumed_ok=len(ok), resume_failed=len(failed), resumed_wrong=len(wrong),
        foreign_code_returned=len(foreign),
        resume_prompt_tokens=sum(r.get("prompt_tokens", 0) for r in ok),
        resume_cached_tokens=sum(r.get("cached", 0) for r in ok),
        released=sum(1 for r in released if r["released"]),
        release_errors=[{k: r[k] for k in ("user", "status", "error") if k in r}
                        for r in released if not r["released"]][:3],
        spill_files_after_release=len(spill_files()),
        failure_samples=[{"user": r["user"], "status": r["status"], "error": r.get("error", "")[:160]}
                         for r in failed[:3]])
    print(json.dumps(summary))
    for r in wrong[:3]:
        print("wrong:", r)
    if OUT:
        with open(OUT, "w") as handle:
            json.dump({"summary": summary, "resumed": resumed}, handle, indent=1)
    expected_failures = 1 if corrupted else 0
    clean = (len(failed) <= expected_failures and not wrong and not foreign
             and summary["planted_ok"] == USERS and summary["parked"] == USERS)
    sys.exit(0 if clean else 1)


if __name__ == "__main__":
    main()
