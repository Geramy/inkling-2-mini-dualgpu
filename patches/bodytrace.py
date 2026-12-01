p = '/root/src/hrx-system/loom/src/loom/serve/service/text/service.c'
s = open(p).read()
anchor = '''  loom_serve_text_mirror_t* mirror = NULL;
  loom_serve_text_consumer_t consumer;'''
assert s.count(anchor) == 1, s.count(anchor)
trace = '''  // TEMPORARY INSTRUMENTATION - remove before commit.
  if (getenv("LOOM_PLAN_TRACE")) {
    fprintf(stderr,
            "MIRRORBODY shard=%u ring_seq=%llu body=%u name=%u ckpt=%u "
            "head=%.40s\\n",
            (unsigned)service->shard.index, (unsigned long long)sequence,
            (unsigned)body.size, (unsigned)name.size, (unsigned)checkpoint.size,
            body.size ? body.data : "<empty>");
    fflush(stderr);
  }
''' + anchor
open(p, 'w').write(s.replace(anchor, trace, 1))
print('mirror body trace added')
