p = "/root/src/hrx-system/loom/src/loom/runtime/device/device_group_test.cc"
s = open(p).read()
fixes = [
    ('"%llu MiB budget each ====\\n",\n          bytes >> 20, limit >> 20);',
     '"%llu MiB budget each ====\\n",\n          (unsigned long long)(bytes >> 20),\n          (unsigned long long)(limit >> 20));'),
    ('fprintf(stderr, "[pair] %llu MiB each -> %s\\n", bytes >> 20,',
     'fprintf(stderr, "[pair] %llu MiB each -> %s\\n",\n          (unsigned long long)(bytes >> 20),'),
]
for old, new in fixes:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open(p, "w").write(s)
print("formats fixed")
