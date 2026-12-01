p = '/root/src/hrx-system/loom/src/loom/serve/service/text/request_admission.c'
s = open(p).read()
old = '''    char buf[320];
    iree_host_size_t len = 0;
    if (!iree_status_format(status, sizeof(buf), buf, &len)) len = 0;
    buf[len] = 0;
    fprintf(stderr, "REJECT shard=%u ring_seq=%llu status=%.*s\\n",
            (unsigned)service->shard.index,
            (unsigned long long)(service->pending.prepared.request
                                     ? service->pending.prepared.request
                                           ->ring_sequence
                                     : 0),
            (int)len, buf);'''
new = '''    fprintf(stderr, "REJECT shard=%u ring_seq=%llu code=%d (%s)\\n",
            (unsigned)service->shard.index,
            (unsigned long long)(service->pending.prepared.request
                                     ? service->pending.prepared.request
                                           ->ring_sequence
                                     : 0),
            (int)iree_status_code(status),
            iree_status_code_string(iree_status_code(status)));'''
assert s.count(old) == 1, s.count(old)
open(p, 'w').write(s.replace(old, new, 1))
print('reject trace now prints the status code')
