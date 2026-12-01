"""Token-exact oracle for the tensor-parallel work.

Records the output token sequence of a fixed greedy prompt set plus decode
tok/s, and compares a later recording against it.

usage: python3 oracle.py record OUT.json [--model ID] [--n 12] [--max-tokens 128]
       python3 oracle.py compare REF.json NEW.json

loom-serve emits one streaming chunk per generated token, so the ordered list of
delta pieces is the generated token sequence. Each case records that list, which
compares token-by-token without a local tokenizer (the box has no `tokenizers`
module, so bench_common.Package is unavailable). The prompt set and the decode
tok/s methodology (untimed warm-up, then timed 300-token essays) are reused from
the loom-benchmark kit: bench_common.PROMPTS, bench_common.doc and
bench_common.stream.

TWO PROMPT SETS, AND TWO DIGESTS, DELIBERATELY.

The CORE set is bench_common.PROMPTS[:n], 23 to 29 prompt tokens each, and the
`digest` field covers exactly those. That definition has not changed since the
first recording, so every gate taken against it remains comparable - extending
the oracle must not retroactively weaken the gates behind it.

The LONG set is new and exists because the expert path is selected by row count:
program/dispatch/hooks_experts.loom takes the wmma pair at 48 rows or more, and
the core set never reaches it. A gate over short prompts alone therefore said
nothing about a path that only a long prompt can reach - the third defect in
this project invisible to its own gates. The long prompts straddle that boundary
on purpose, one below it and two above, and they carry their own `long_digest`.
"""
import argparse
import hashlib
import json
import sys

sys.path.insert(0, "/root/loom-skills/skills/loom-benchmark/scripts")
import requests
from bench_common import PROMPTS, doc, stream

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["record", "compare"])
ap.add_argument("files", nargs="+")
ap.add_argument("--url", default="http://127.0.0.1:8082")
ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--max-tokens", type=int, default=128)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--no-perf", action="store_true")
ap.add_argument("--no-long", action="store_true")
a = ap.parse_args()


def show(label, ref, new):
    bad = 0
    for r, n in zip(ref, new):
        same = r["pieces"] == n["pieces"]
        bad += (not same)
        print("%s %s ref=%3d new=%3d tokens  prompt_tokens=%s  %r"
              % (label, "OK  " if same else "DIFF", len(r["pieces"]),
                 len(n["pieces"]), r.get("prompt_tokens"), r["prompt"][:40]))
        if not same:
            k = next((i for i, (x, y) in enumerate(zip(r["pieces"], n["pieces"]))
                      if x != y), min(len(r["pieces"]), len(n["pieces"])))
            print("        first divergence at token %d: ref=%r new=%r"
                  % (k, r["pieces"][k:k + 4], n["pieces"][k:k + 4]))
    return bad


def compare(ref_path, new_path):
    ref = json.load(open(ref_path))
    new = json.load(open(new_path))
    bad = show("core", ref["cases"], new["cases"])
    core_ok = (not bad) and ref["digest"] == new["digest"]
    print("core digest ref=%s" % ref["digest"])
    print("core digest new=%s" % new["digest"])
    print("CORE TOKEN-IDENTICAL" if core_ok else
          "CORE NOT IDENTICAL (%d of %d differ)" % (bad, len(ref["cases"])))

    long_ok = True
    if ref.get("long_cases") and new.get("long_cases"):
        lbad = show("long", ref["long_cases"], new["long_cases"])
        long_ok = (not lbad) and ref.get("long_digest") == new.get("long_digest")
        print("long digest ref=%s" % ref.get("long_digest"))
        print("long digest new=%s" % new.get("long_digest"))
        print("LONG TOKEN-IDENTICAL" if long_ok else
              "LONG NOT IDENTICAL (%d of %d differ)"
              % (lbad, len(ref["long_cases"])))
    elif ref.get("long_cases") or new.get("long_cases"):
        print("long set present on only one side; not compared")

    if ref.get("decode_tps_median") and new.get("decode_tps_median"):
        print("decode tok/s: ref=%.2f new=%.2f (%.3fx)"
              % (ref["decode_tps_median"], new["decode_tps_median"],
                 new["decode_tps_median"] / ref["decode_tps_median"]))
    return 0 if (core_ok and long_ok) else 1


if a.mode == "compare":
    sys.exit(compare(a.files[0], a.files[1]))


def generate(prompt, max_tokens):
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    pieces, finish, usage = [], None, {}
    with requests.post(a.url + "/v1/chat/completions", json=body, stream=True,
                       timeout=600,
                       headers={"Content-Type": "application/json"}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                dl = ch.get("delta", {})
                piece = (dl.get("reasoning_content") or "") + (dl.get("content") or "")
                if piece:
                    pieces.append(piece)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    return pieces, finish, usage


def record(prompts, label):
    out = []
    for p in prompts:
        pieces, finish, usage = generate(p, a.max_tokens)
        out.append({"prompt": p, "pieces": pieces, "finish": finish,
                    "completion_tokens": usage.get("completion_tokens"),
                    "prompt_tokens": usage.get("prompt_tokens")})
        print("%s %4d tokens  prompt_tokens=%s  %r"
              % (label, len(pieces), usage.get("prompt_tokens"), p[:40]),
              flush=True)
    return out


cases = record(PROMPTS[:a.n], "core")
digest = hashlib.sha256(
    json.dumps([c["pieces"] for c in cases]).encode()).hexdigest()
print("core digest=%s" % digest, flush=True)

out = {"model": a.model, "digest": digest, "cases": cases}

if not a.no_long:
    # Character slices chosen so the resulting prompt token counts straddle the
    # 48-row boundary that selects the wmma expert path: one below it, one just
    # above, one well above. The recorded prompt_tokens are what prove it, so
    # they are printed and stored rather than assumed.
    # doc() takes an approximate token count from {1000, 2000, 8000, 16000,
    # 32000} and reads a checked-in document; only doc_2000 and doc_32000 are
    # present on this box, so 2000 it is, sliced by character as
    # determinism.py does.
    body = doc(2000)
    ask = "Summarize this documentation in one sentence.\n\n"
    # Measured prompt token counts for these slices, with the instruction
    # prefix included: 40, 51 and 329. The 48-row boundary that selects the
    # wmma expert path therefore falls between the first and the second, which
    # is the point - a set entirely on one side of it proves nothing about the
    # other.
    long_prompts = [ask + body[:60], ask + body[:120], ask + body[:1400]]
    long_cases = record(long_prompts, "long")
    out["long_cases"] = long_cases
    out["long_digest"] = hashlib.sha256(
        json.dumps([c["pieces"] for c in long_cases]).encode()).hexdigest()
    print("long digest=%s" % out["long_digest"], flush=True)
    print("long prompt_tokens=%s"
          % [c["prompt_tokens"] for c in long_cases], flush=True)

if not a.no_perf:
    ESSAY = "Write a 400-word essay about the history of the printing press."
    stream(a.url, a.model, [{"role": "user", "content": "[warm-up] " + ESSAY}], 300)
    rates = []
    for i in range(a.reps):
        s = stream(a.url, a.model,
                   [{"role": "user", "content": "[run %d] " % i + ESSAY}], 300)
        rates.append(s["decode_tps"])
        print("decode run %d: %s tokens, %.2f tok/s, ttft %.3fs"
              % (i, s["tokens"], s["decode_tps"], s["ttft"]), flush=True)
    out["decode_tps"] = rates
    out["decode_tps_median"] = sorted(rates)[len(rates) // 2]
    print("decode_tps median=%.2f tok/s" % out["decode_tps_median"])

json.dump(out, open(a.files[0], "w"), indent=1)
