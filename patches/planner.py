"""Co-schedules arrivals into one packet by draining the queue before planning.

An epoch is submitted as soon as any row is ready, so four requests that arrive
within a few milliseconds of each other are prefilled in four separate packets
and pay the per-pass overhead four times. Holding the submission until the
arrival queue has drained puts them in one packet instead.

The condition is a pure function of state every shard of a ring shares - the
count of unadmitted requests and the number of ready rows - so the shards of a
tensor-parallel ring reach the same decision without coordinating. A wall-clock
window cannot claim that: two shards would cut their own window by their own
clock and could plan different row counts, which is exactly the divergence the
ring's row-of-record exists to prevent.

It is bounded by construction: deferral requires an unadmitted request, so a
drained queue never defers, and a full ready set never defers either.
"""
R = '/root/src/hrx-system/loom/src/loom/serve/service/text/'

p = R + 'service.c'
s = open(p).read()

helper = '''
// Whether to hold this turn's epoch so arrivals still queued can join it.
//
// Submitting as soon as one row is ready prefills co-arriving requests in
// separate packets and pays the per-pass cost once each; holding while the
// queue drains puts them in one packet. Four 30-token prompts in one prefill
// pass rather than four is the whole of the saving, and prefill is where the
// per-pass overhead lives.
//
// Every term is state a ring's shards share identically - fan-out admits a
// request on every card or none - so they decide alike without coordinating. A
// wall-clock window could not: each shard would cut its own window by its own
// clock and might plan a different row count, which is the disagreement the
// row-of-record exists to prevent. Bounded because deferral needs an unadmitted
// request, so a drained queue proceeds and a full ready set proceeds.
static bool loom_serve_text_holds_for_arrivals(
    const loom_serve_text_service_t* service, const loom_serve_ready_span_t* ready) {
  if (!service->pending.count) {
    return false;
  }
  iree_host_size_t ready_rows = 0;
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    ready_rows += ready[i].token_count ? 1 : 0;
  }
  if (!ready_rows || ready_rows >= service->scheduling.span_capacity) {
    return false;
  }
  // An idle row is required for a queued request to become ready at all.
  for (iree_host_size_t i = 0; i < service->row_count; ++i) {
    if (!service->sessions[i]->request.consumer.self &&
        !service->sessions[i]->preparing) {
      return true;
    }
  }
  return false;
}
'''

anchor = 'static iree_status_t loom_serve_text_submit_epoch('
assert s.count(anchor) == 1
s = s.replace(anchor, helper.lstrip('\n') + '\n' + anchor, 1)

old = '''    loom_serve_packed_span_t* spans = service->epoch.planning.scheduled;
    const loom_serve_packing_plan_t plan = loom_serve_pack_spans('''
new = '''    loom_serve_packed_span_t* spans = service->epoch.planning.scheduled;
    if (loom_serve_text_holds_for_arrivals(service, ready)) {
      // Admission progressed this turn, so the owner will advance again with
      // the newly admitted row included rather than stalling here.
      *out_progress = true;
      return status;
    }
    const loom_serve_packing_plan_t plan = loom_serve_pack_spans('''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
open(p, 'w').write(s)
print('planner: epoch submission holds while arrivals are still queued')
