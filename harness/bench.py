#!/usr/bin/env python3
import json, os, statistics, sys, time, urllib.request, concurrent.futures as cf

PORT = os.environ.get("PORT", "8000")
MODEL = os.environ.get("MODEL", "bench")
LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
LEVELS = [int(x) for x in os.environ.get("LEVELS", "1,2,4,8").split(",")]
GEN = int(os.environ.get("GEN", "256"))
OUT = os.path.expanduser(os.environ.get("OUT", "~/analysis"))


def chat(content, max_tokens, model=MODEL):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "none",
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
        {"Content-Type": "application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    return time.time() - t, r["usage"], r["choices"][0]["message"].get("content", "")


def long_prompt(n_sentences, salt):
    s = [f"Record {salt}-{i}: the quick brown fox number {i * 7 % 97} jumps over "
         f"lazy dog {i * 13 % 89} near river {i % 31}." for i in range(n_sentences)]
    return " ".join(s) + " Summarize the above in one word."


res = {"label": LABEL, "port": PORT, "gen": GEN}
chat("Say hi.", 8)

CHECKS = [
    "What is 17 times 23? Reply with only the number.",
    "Name the capital of France. Reply with one word.",
    "Write the word banana backwards. Reply with only the result.",
    "A train leaves at 3pm travelling 60 miles per hour for 2.5 hours, then 40 miles per hour for 1 hour. How many miles total? Reply with only the number.",
    "Write a haiku about GPUs, then explain its structure in two sentences.",
    "Summarize in one sentence why the sky is blue.",
]
res["answers"] = [chat(q, 160)[2] for q in CHECKS]

pp = []
for rep in range(3):
    dt, u, _ = chat(long_prompt(60, rep), 1)
    pp.append(u["prompt_tokens"] / dt)
res["prefill_tokens"] = u["prompt_tokens"]
res["prefill_pps"] = [round(x, 1) for x in pp]
res["prefill_pps_median"] = round(statistics.median(pp), 1)

PROMPTS = [
    "Count upward from 1, writing every number separated by a space, and never stop.",
    "List the English words for numbers one, two, three and so on, separated by commas, without ever stopping.",
    "Write the letters of the alphabet repeatedly separated by dashes, continuing indefinitely.",
    "Write the days of the week over and over separated by semicolons, forever.",
    "Repeat the phrase red green blue yellow with single spaces between, as long as possible.",
    "Write odd numbers starting at 1 separated by pipes, never ending.",
    "Write even numbers starting at 2 separated by slashes, never ending.",
    "Write the months of the year repeatedly separated by bullets, endlessly.",
]
dec = {}
for c in LEVELS:
    runs = []
    for rep in range(2):
        t0 = time.time()
        with cf.ThreadPoolExecutor(c) as ex:
            outs = list(ex.map(lambda i: chat(PROMPTS[i % len(PROMPTS)], GEN), range(c)))
        wall = time.time() - t0
        toks = sum(o[1]["completion_tokens"] for o in outs)
        runs.append({"wall_s": round(wall, 3), "tokens": toks,
                     "agg_tps": round(toks / wall, 1),
                     "per_stream_tps": round(toks / wall / c, 1)})
    best = max(runs, key=lambda r: r["agg_tps"])
    dec[str(c)] = {"runs": runs, "agg_tps": best["agg_tps"], "per_stream_tps": best["per_stream_tps"]}
res["decode"] = dec
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/bench_{LABEL}.json", "w"), indent=1)
print(json.dumps({"label": LABEL, "prefill_pps": res["prefill_pps_median"],
                  "decode_agg_tps": {k: v["agg_tps"] for k, v in dec.items()}}))
