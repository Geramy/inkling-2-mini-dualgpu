import sys
p = '/root/src/hrx-system/loom/src/loom/serve/service/text/request_admission.c'
s = open(p).read()
# repair the mangled fprintf emitted by a shell-quoted heredoc
bad_start = s.find('      if (trace_reserve) {')
if bad_start == -1:
    print('no trace block found'); sys.exit(0)
bad_end = s.find('      }', bad_start)
bad_end = s.find('\n', bad_end) + 1
good = '''      if (trace_reserve) {
        fprintf(stderr, "RESERVE shard=%u row=%u result=%s\\n",
                (unsigned)service->shard.index,
                (unsigned)loom_serve_text_row_index(selected->row),
                admission == LOOM_SERVE_TEXT_RESERVE_DEFERRED ? "QUEUED"
                                                              : "CAPACITY");
        fflush(stderr);
      }
'''
s = s[:bad_start] + good + s[bad_end:]
for inc in ('#include <stdio.h>', '#include <stdlib.h>'):
    if inc not in s:
        s = s.replace('#include', inc + '\n#include', 1)
open(p, 'w').write(s)
print('fprintf repaired')
