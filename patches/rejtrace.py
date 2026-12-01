p = '/root/src/hrx-system/loom/src/loom/serve/service/text/request_admission.c'
s = open(p).read()
import re
m = re.search(r'static (?:iree_status_t|bool) loom_serve_text_reject_prepared\([^)]*\)\s*\{', s, re.S)
assert m, 'reject_prepared not found'
at = m.end()
trace = '''
  // TEMPORARY INSTRUMENTATION - remove before commit. A mirror's reject
  // delivers nothing, so a peer-side preparation failure is otherwise silent.
  if (service->shard.count > 1 && getenv("LOOM_PLAN_TRACE")) {
    char buf[320];
    iree_host_size_t len = 0;
    if (!iree_status_format(status, sizeof(buf), buf, &len)) len = 0;
    buf[len] = 0;
    fprintf(stderr, "REJECT shard=%u ring_seq=%llu status=%.*s\\n",
            (unsigned)service->shard.index,
            (unsigned long long)(service->pending.prepared.request
                                     ? service->pending.prepared.request
                                           ->ring_sequence
                                     : 0),
            (int)len, buf);
    fflush(stderr);
  }
'''
s = s[:at] + trace + s[at:]
for inc in ('#include <stdio.h>', '#include <stdlib.h>'):
    if inc not in s:
        s = s.replace('#include', inc + '\n#include', 1)
open(p, 'w').write(s)
print('reject trace added')
