"""TEMPORARY instrumentation: emit each shard's per-step plan of record.

Both shards of a ring run in one loom-serve process, so both traces land in the
same log interleaved and can be compared directly. Inert unless LOOM_PLAN_TRACE
is set. Remove before any commit.
"""
import sys

ROOT = sys.argv[1] + "/loom/src/loom/serve/service/text/"


def edit(rel, old, new, want=1):
    p = ROOT + rel
    s = open(p).read()
    if new in s:
        print("  %s already patched" % rel); return
    if s.count(old) != want:
        raise SystemExit("%s: anchor %d/%d:\n%s" % (rel, s.count(old), want, old[:200]))
    open(p, "w").write(s.replace(old, new, want))
    print("  patched %s" % rel)


# shard index accessor, beside the shard-count one added earlier
edit("model.h",
     """// Shards this model is split across; one when unsharded.
iree_host_size_t loom_serve_text_model_shards(
    const loom_serve_text_model_t* model);""",
     """// Shards this model is split across; one when unsharded.
iree_host_size_t loom_serve_text_model_shards(
    const loom_serve_text_model_t* model);

// This model's index within its ring; zero when unsharded.
iree_host_size_t loom_serve_text_model_shard(
    const loom_serve_text_model_t* model);""")

edit("model.c",
     """iree_host_size_t loom_serve_text_model_shards(
    const loom_serve_text_model_t* model) {
  return model->shards;
}""",
     """iree_host_size_t loom_serve_text_model_shards(
    const loom_serve_text_model_t* model) {
  return model->shards;
}

iree_host_size_t loom_serve_text_model_shard(
    const loom_serve_text_model_t* model) {
  return model->shard;
}""")

edit("service.c",
     """  state->epoch_tokens = service->epoch.input_count;
  iree_slim_mutex_unlock(&service->heartbeat.mutex);""",
     """  state->epoch_tokens = service->epoch.input_count;
  iree_slim_mutex_unlock(&service->heartbeat.mutex);
  // TEMPORARY INSTRUMENTATION - remove before commit. Emits this shard's
  // plan of record for one step so the two shards of a ring can be compared.
  // Inert unless LOOM_PLAN_TRACE is set.
  if (loom_serve_text_model_shards(service->model) > 1 && getenv("LOOM_PLAN_TRACE")) {
    char line[2048];
    int n = snprintf(line, sizeof(line),
                     "PLANTRACE shard=%u serial=%llu spans=%u inputs=%u",
                     (unsigned)loom_serve_text_model_shard(service->model),
                     (unsigned long long)service->epoch.start.serial,
                     (unsigned)service->epoch.count,
                     (unsigned)service->epoch.input_count);
    for (iree_host_size_t pi = 0;
         pi < service->epoch.count && n > 0 && n < (int)sizeof(line); ++pi) {
      const loom_serve_text_span_t* ps = &service->epoch.spans[pi];
      n += snprintf(line + n, sizeof(line) - (size_t)n,
                    " [%u:row=%u,len=%u,off=%u,fl=%u]", (unsigned)pi,
                    (unsigned)ps->row_index, (unsigned)ps->token_count,
                    (unsigned)ps->input_offset, (unsigned)ps->flags);
    }
    fprintf(stderr, "%s\\n", line);
    fflush(stderr);
  }
  """)

# make sure the headers we use are present
p = ROOT + "service.c"
s = open(p).read()
for inc in ("#include <stdio.h>", "#include <stdlib.h>"):
    if inc not in s:
        s = s.replace("#include", inc + "\n#include", 1)
        print("  added %s to service.c" % inc)
open(p, "w").write(s)
print("plantrace instrumentation applied")
