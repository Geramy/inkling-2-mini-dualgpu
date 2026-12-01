"""Removes every temporary instrumentation block and control hook.

Each block is an `if (...) { ... }` immediately preceded by a line containing
TEMPORARY INSTRUMENTATION, so the comment locates it and brace matching finds
its end. The two hand-written hooks (a trace flag and the negative-control
ternary) are handled explicitly.
"""
import os, re

R = '/root/src/hrx-system/loom/src/loom/serve/'
FILES = ['service/text/service.c', 'service/text/request_admission.c',
         'service/text/pending_queue.c', 'service/text/epoch_plan.c',
         'server/model_registration.c']

def strip_blocks(s):
    out, removed = s, 0
    while True:
        m = re.search(r'[ \t]*//[^\n]*TEMPORARY INSTRUMENTATION[^\n]*\n', out)
        if not m:
            break
        start = m.start()
        # consume any further comment lines, then the statement that follows
        i = m.end()
        while True:
            line_end = out.find('\n', i) + 1
            line = out[i:line_end]
            if line.strip().startswith('//'):
                i = line_end
                continue
            break
        brace = out.find('{', i)
        semi = out.find(';', i)
        if brace == -1 or (semi != -1 and semi < brace):
            end = out.find('\n', semi) + 1          # a plain statement
        else:
            depth, j = 0, brace
            while j < len(out):
                if out[j] == '{': depth += 1
                elif out[j] == '}':
                    depth -= 1
                    if depth == 0: break
                j += 1
            end = out.find('\n', j) + 1
        out = out[:start] + out[end:]
        removed += 1
    return out, removed

total = 0
for rel in FILES:
    p = R + rel
    if not os.path.exists(p):
        continue
    s = open(p).read()
    s, n = strip_blocks(s)
    if n:
        open(p, 'w').write(s)
        print('  %-42s removed %d block(s)' % (rel, n))
        total += n

# the reserve trace flag
p = R + 'service/text/request_admission.c'
s = open(p).read()
flag = '''  const bool trace_reserve =
      service->shard.count > 1 && getenv("LOOM_PLAN_TRACE") != NULL;
'''
if flag in s:
    s = s.replace(flag, '', 1); print('  removed the reserve trace flag')
open(p, 'w').write(s)

# the negative-control hook: keep the fix, drop the escape hatch
p = R + 'service/text/pending_queue.c'
s = open(p).read()
old = '''    const iree_string_view_t selecting =
        (loom_serve_text_mirror_owns(pending->consumer) &&
         !getenv("LOOM_BREAK_MIRROR_MODEL"))
            ? iree_string_view_empty()
            : name;'''
new = '''    const iree_string_view_t selecting =
        loom_serve_text_mirror_owns(pending->consumer) ? iree_string_view_empty()
                                                       : name;'''
if old in s:
    s = s.replace(old, new, 1); print('  removed the negative-control hook, kept the fix')
open(p, 'w').write(s)

print('stripped %d instrumentation block(s)' % total)
print('remaining markers:',
      sum(open(R + f).read().count('TEMPORARY INSTRUMENTATION')
          for f in FILES if os.path.exists(R + f)))
