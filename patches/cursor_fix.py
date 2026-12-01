"""Pins a sharded model's packet order so every shard derives it identically.

The cross-card reduce pairs partials by PACKET POSITION (peer_sync.loom's
peer_copy/peer_accumulate index row_origin = row * hidden * 4). Packet position
comes from a cursor each shard advances on its own epochs (packing.c walks
row = (cursor + visited) % row_count), so two shards holding the same active
rows can place them in different positions and the reduce then sums one
request's partial into another request's hidden state. At one active row there
is only position zero, which is why single-stream was correct and this went
unseen.

Ascending row order is the one order every shard derives identically without
communicating. The cursor's rotation exists for fairness across rows, so the
pin is gated on the shard count and leaves every unsharded model exactly as it
was.
"""
import sys

ROOT = sys.argv[1] + "/loom/src/loom/serve/service/text/"


def edit(rel, old, new, want=1):
    path = ROOT + rel
    src = open(path).read()
    if new in src and src.count(old) == 0:
        print("  %s already patched" % rel)
        return
    if src.count(old) != want:
        raise SystemExit("%s: anchor %d/%d:\n%s" % (rel, src.count(old), want, old[:300]))
    open(path, "w").write(src.replace(old, new, want))
    print("  patched %s" % rel)


# --- the shard count has to reach the planner -------------------------------
edit("epoch.h",
     """  // Maximum distinct rows the service can admit in one device epoch.
  iree_host_size_t span_capacity;
} loom_serve_text_epoch_options_t;""",
     """  // Maximum distinct rows the service can admit in one device epoch.
  iree_host_size_t span_capacity;
  // Shards this model is split across; one when unsharded. Above one, packing
  // order must be identical on every shard: the cross-card reduce pairs
  // partials by packet position, not by token identity.
  iree_host_size_t shards;
} loom_serve_text_epoch_options_t;""")

edit("model.h",
     """iree_host_size_t loom_serve_text_model_context_capacity(
    const loom_serve_text_model_t* model);""",
     """iree_host_size_t loom_serve_text_model_context_capacity(
    const loom_serve_text_model_t* model);

// Shards this model is split across; one when unsharded.
iree_host_size_t loom_serve_text_model_shards(
    const loom_serve_text_model_t* model);""")

edit("model.c",
     """iree_host_size_t loom_serve_text_model_context_capacity(
    const loom_serve_text_model_t* model) {
  return model->context_capacity;
}""",
     """iree_host_size_t loom_serve_text_model_context_capacity(
    const loom_serve_text_model_t* model) {
  return model->context_capacity;
}

iree_host_size_t loom_serve_text_model_shards(
    const loom_serve_text_model_t* model) {
  return model->shards;
}""")

edit("service.c",
     """          .span_capacity = span_capacity ? span_capacity : options->row_count}};""",
     """          .span_capacity = span_capacity ? span_capacity : options->row_count,
          .shards = loom_serve_text_model_shards(model)}};""")

# --- the pin itself ---------------------------------------------------------
edit("epoch.c",
     """  const iree_host_size_t cursor = plan->next_span;""",
     """  // A sharded model's packet order must be identical on every card. The
  // cross-card reduce pairs partials by packet POSITION, so a cursor each
  // shard advances on its own epochs can seat the same row at different
  // positions and sum one request's partial into another's hidden state -
  // correct at one active row, silently wrong at two. Ascending row order is
  // the one order every shard derives identically without communicating, and
  // the rotation it replaces only exists for fairness between rows, so the pin
  // is gated and an unsharded model keeps rotating exactly as before.
  const iree_host_size_t cursor = options->shards > 1 ? 0 : plan->next_span;""")

print("cursor fix applied")
