"""Reads a completion body and prints "tokens ok" for the timing harness.

Lives in its own file because inlining it inside a heredoc inside an ssh
command mangles backslash escapes - a '\n' in the oracle became a literal
newline and every run reported "unusable" rather than a number.
"""
import json
import sys

try:
    o = json.load(open(sys.argv[1]))
    text = o["choices"][0]["message"]["content"]
    nl = chr(10)
    want = [nl + str(n) + nl for n in (7, 50)]
    ok = 1 if ("ALPHA" in text and all(w in text for w in want)) else 0
    print(o["usage"]["completion_tokens"], ok)
except Exception as exc:
    print(0, 0, str(exc)[:60])
