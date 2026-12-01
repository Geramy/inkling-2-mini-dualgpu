import re
p = '/root/src/hrx-system/loom/src/loom/serve/service/text/BUILD.bazel'
s = open(p).read()
m = re.search(r'(loom_cc_library\(\n    name = "pending_queue",.*?deps = \[\n)', s, re.S)
assert m, 'pending_queue rule not found'
if '":mirror",' in s[m.end():m.end() + 800]:
    print('already depends on :mirror')
else:
    s = s[:m.end()] + '        ":mirror",\n' + s[m.end():]
    open(p, 'w').write(s)
    print('added ":mirror" to pending_queue deps')
