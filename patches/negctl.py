# Restore the ring, then put the negative control on the fix that actually matters:
# re-enable the model-name check for mirrored requests and confirm it breaks again.
import shutil
shutil.copy('/root/tp/mr.bak',
            '/root/src/hrx-system/loom/src/loom/serve/server/model_registration.c')
print('ring restored (row-uniqueness control removed)')

p = '/root/src/hrx-system/loom/src/loom/serve/service/text/pending_queue.c'
s = open(p).read()
old = '''    const iree_string_view_t selecting =
        loom_serve_text_mirror_owns(pending->consumer) ? iree_string_view_empty()
                                                       : name;'''
new = '''    const iree_string_view_t selecting =
        (loom_serve_text_mirror_owns(pending->consumer) &&
         !getenv("LOOM_BREAK_MIRROR_MODEL"))
            ? iree_string_view_empty()
            : name;'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
if '#include <stdlib.h>' not in s:
    s = s.replace('#include', '#include <stdlib.h>\n#include', 1)
open(p, 'w').write(s)
print('negative control installed on the model-name fix')
