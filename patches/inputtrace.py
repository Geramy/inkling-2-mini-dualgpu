"""TEMPORARY instrumentation: per-span packet input window and staged tokens.

Prints, for every span the host stages into a packet, the window it records
(TEXT_PLAN_FIELD_INPUT_BEGIN / INPUT_COUNT) and the first and last token ids it
copies there. This is the field the device uses to find a row's tokens, and it
is the one thing not yet compared between a working single-card run and a
failing sharded one. Inert unless LOOM_INPUT_TRACE is set. Remove before commit.
"""
import sys

p = sys.argv[1] + "/loom/src/loom/serve/service/text/epoch_plan.c"
s = open(p).read()

old = """    if (input_count) {
      memcpy(input.data + input_begin * 4, span->token_ids,
             input_count * sizeof(int32_t));
    }
    input_begin += input_count;"""

new = """    if (input_count) {
      memcpy(input.data + input_begin * 4, span->token_ids,
             input_count * sizeof(int32_t));
    }
    // TEMPORARY INSTRUMENTATION - remove before commit. The packet-relative
    // window each span is staged at, with the tokens actually copied there.
    if (getenv("LOOM_INPUT_TRACE")) {
      fprintf(stderr,
              "INPUTTRACE span=%u row=%u len=%u begin=%u count=%u first=%d,%d,%d last=%d\\n",
              (unsigned)i, (unsigned)span->row_index,
              (unsigned)span->token_count, (unsigned)input_begin,
              (unsigned)input_count,
              input_count > 0 ? span->token_ids[0] : -1,
              input_count > 1 ? span->token_ids[1] : -1,
              input_count > 2 ? span->token_ids[2] : -1,
              input_count > 0 ? span->token_ids[input_count - 1] : -1);
      fflush(stderr);
    }
    input_begin += input_count;"""

if new in s:
    print("already patched")
else:
    if s.count(old) != 1:
        raise SystemExit("anchor %d/1" % s.count(old))
    s = s.replace(old, new, 1)
    for inc in ("#include <stdio.h>", "#include <stdlib.h>"):
        if inc not in s:
            s = s.replace("#include", inc + "\n#include", 1)
    open(p, "w").write(s)
    print("patched epoch_plan.c (per-span input window trace)")
