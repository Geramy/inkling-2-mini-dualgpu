import re
R = '/root/src/hrx-system/loom/src/loom/serve/service/text/'

# 1) chat.c: an empty model name means "already routed", so skip the equality check.
p = R + 'chat.c'
s = open(p).read()
old = '''  if (!iree_string_view_equal(iree_string_builder_view(&history->scratch),
                              history->model_name)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "select model %.*s",
                            (int)history->model_name.size,
                            history->model_name.data);
  }'''
new = '''  // An empty model name means the request has already been routed and the
  // field has nothing left to select: a tensor-parallel ring mirrors one
  // client request onto every shard verbatim, so the body names the shard that
  // accepted it rather than the shard preparing it. Re-validating the name on
  // a peer would reject every mirrored request, which is a silent evaporation
  // because a mirror delivers nothing and its rejection reaches no client.
  if (history->model_name.size &&
      !iree_string_view_equal(iree_string_builder_view(&history->scratch),
                              history->model_name)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "select model %.*s",
                            (int)history->model_name.size,
                            history->model_name.data);
  }'''
assert s.count(old) == 1, ('chat.c', s.count(old))
open(p, 'w').write(s.replace(old, new, 1))
print('chat.c: empty model name skips the routed-already check')

# 2) mirror.h/.c: let callers recognise a mirror consumer.
p = R + 'mirror.h'
s = open(p).read()
anchor = re.search(r'\n#ifdef __cplusplus\n\}  // extern "C"\n#endif', s)
assert anchor, 'mirror.h tail not found'
decl = '''
// Whether |consumer| is a mirror, i.e. a peer shard's copy of a request some
// other shard of its ring accepted from a client.
bool loom_serve_text_mirror_owns(loom_serve_text_consumer_t consumer);
'''
s = s[:anchor.start()] + decl + s[anchor.start():]
open(p, 'w').write(s)
print('mirror.h: declared loom_serve_text_mirror_owns')

p = R + 'mirror.c'
s = open(p).read()
# the vtable is a function-local static; hoist it to file scope so it can be compared
old_vt = '''  static const loom_serve_text_consumer_vtable_t vtable = {'''
new_vt = '''  static const loom_serve_text_consumer_vtable_t vtable = loom_serve_text_mirror_vtable_storage;
  (void)0;
  static const loom_serve_text_consumer_vtable_t unused_vtable = {'''
# simpler: add a file-scope definition and a comparison helper that reuses the same function pointers
helper = '''
// The vtable a mirror installs. Defined at file scope so a caller can ask
// whether a consumer is a mirror by identity rather than by behaviour.
static const loom_serve_text_consumer_vtable_t
    loom_serve_text_mirror_consumer_vtable = {
        .is_open = loom_serve_text_mirror_is_open,
        .is_blocked = loom_serve_text_mirror_is_blocked,
        .begin = loom_serve_text_mirror_begin,
        .append = loom_serve_text_mirror_append,
        .complete = loom_serve_text_mirror_complete,
        .fail = loom_serve_text_mirror_fail,
        .publish = loom_serve_text_mirror_publish,
        .reject = loom_serve_text_mirror_reject,
        .end = loom_serve_text_mirror_end};

bool loom_serve_text_mirror_owns(loom_serve_text_consumer_t consumer) {
  return consumer.vtable == &loom_serve_text_mirror_consumer_vtable;
}
'''
# replace the function-local static with a reference to the file-scope one
m = re.search(r'  static const loom_serve_text_consumer_vtable_t vtable = \{.*?\};\n', s, re.S)
assert m, 'mirror vtable literal not found'
s = s[:m.start()] + s[m.end():]
s = s.replace('(loom_serve_text_consumer_t){.self = mirror, .vtable = &vtable}',
              '(loom_serve_text_consumer_t){\n          .self = mirror,\n          .vtable = &loom_serve_text_mirror_consumer_vtable}', 1)
# insert the helper before the allocate function that used it
ins = s.find('iree_status_t loom_serve_text_mirror_allocate(')
assert ins != -1, 'mirror_allocate not found'
s = s[:ins] + helper + '\n' + s[ins:]
open(p, 'w').write(s)
print('mirror.c: vtable hoisted to file scope, owns() added')

# 3) pending_queue.c: a mirrored request prepares with no model name to select.
p = R + 'pending_queue.c'
s = open(p).read()
old = '''  if (!encodes && !pending->chat.policy) {
    status = loom_serve_text_chat_initialize(
        loom_serve_text_model_chat_policy(queue->model), name, pending->body,
        pending->receipt.serial, default_max_tokens, queue->host_allocator,
        &pending->chat);
  }'''
new = '''  if (!encodes && !pending->chat.policy) {
    // A mirrored request carries the body of the shard that accepted it, which
    // names that shard's model. It has already been routed, so there is no
    // model left to select here and an empty name tells the parser to skip the
    // check rather than reject a correctly delivered request.
    const iree_string_view_t selecting =
        loom_serve_text_mirror_owns(pending->consumer) ? iree_string_view_empty()
                                                       : name;
    status = loom_serve_text_chat_initialize(
        loom_serve_text_model_chat_policy(queue->model), selecting,
        pending->body, pending->receipt.serial, default_max_tokens,
        queue->host_allocator, &pending->chat);
  }'''
assert s.count(old) == 1, ('pending_queue.c', s.count(old))
s = s.replace(old, new, 1)
if '#include "loom/serve/service/text/mirror.h"' not in s:
    s = s.replace('#include "loom/serve/service/text/pending_queue.h"',
                  '#include "loom/serve/service/text/pending_queue.h"\n\n#include "loom/serve/service/text/mirror.h"', 1)
open(p, 'w').write(s)
print('pending_queue.c: mirrored requests prepare without a model to select')
