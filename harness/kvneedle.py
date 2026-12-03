import json
import os
import random
import re
import urllib.error
import urllib.request

PORT = os.environ.get("PORT", "8000")
MODEL = os.environ.get("MODEL", "tp0")
TIMEOUT = int(os.environ.get("TIMEOUT", "3600"))
SEED = int(os.environ.get("SEED", "1"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "256"))
REASONING = os.environ.get("REASONING", "none")
TOKENS_PER_LINE = 21
FOLLOW_UP = "What was that reference number again? Reply with only the reference number."


def code_for(user):
    return "R" + str(random.Random(user * 7919 + SEED).randint(100000, 999999))


def context(user, target_tokens):
    lines = [f"Record {user} has the reference number {code_for(user)}."]
    for line in range(max(1, target_tokens // TOKENS_PER_LINE)):
        lines.append(f"Log {user}-{line}: sensor {line * 17 % 101} read "
                     f"{(user + 1) * (line + 3) % 977} on line {line % 13}.")
    lines.append(f"Question: what is the reference number of record {user}? "
                 "Reply with only the reference number.")
    return " ".join(lines)


def judge(user, text):
    own = code_for(user)
    found = set(re.findall(r"R\d{6}", text))
    return own in found, sorted(found - {own})


assert judge(0, code_for(0)) == (True, []), "needle format does not match the judge"


def request(method, path, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    merged = {"Content-Type": "application/json", "X-Loom-Model": MODEL, **(headers or {})}
    return urllib.request.urlopen(
        urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data, merged, method=method),
        timeout=TIMEOUT)


def chat_message(messages, headers=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS,
            "temperature": 0, "reasoning_effort": REASONING}
    reply = json.loads(request("POST", "/v1/chat/completions", body, headers).read())
    usage = reply["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return reply["choices"][0]["message"], usage["prompt_tokens"], cached


def chat(messages, headers=None):
    message, prompt_tokens, cached = chat_message(messages, headers)
    return message.get("content") or "", prompt_tokens, cached


def history_message(message):
    entry = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("reasoning_content"):
        entry["reasoning_content"] = message["reasoning_content"]
    return entry


def failure(error):
    if isinstance(error, urllib.error.HTTPError):
        return {"status": error.code, "error": error.read()[:200].decode(errors="replace")}
    return {"status": 0, "error": repr(error)[:200]}
