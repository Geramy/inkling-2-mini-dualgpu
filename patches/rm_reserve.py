import re
p = '/root/src/hrx-system/loom/src/loom/serve/service/text/request_admission.c'
s = open(p).read()
m = re.search(r'[ \t]*if \(trace_reserve\) \{.*?\n[ \t]*\}\n', s, re.S)
assert m, 'reserve trace block not found'
s = s[:m.start()] + s[m.end():]
open(p, 'w').write(s)
print('removed the leftover reserve trace; remaining mentions:', s.count('trace_reserve'))
