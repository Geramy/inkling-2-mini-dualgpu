p = "/root/src/hrx-system/loom/src/loom/runtime/device/device_group_test.cc"
s = open(p).read()
old = '''  const iree_host_size_t reader = (placement + 1) % kMemberCount;
  const uint64_t limit = bytes + (64ull << 20);
  fprintf(stderr,
          "\\n[sweep] ==== spanning elastic budgeted, placement=device%d "
          "reader=device%d payload=%llu MiB budget=%llu MiB ====\\n",
          (int)placement, (int)reader, (unsigned long long)(bytes >> 20),
          (unsigned long long)(limit >> 20));
  const iree_time_t started = iree_time_now();
  const std::string outcome =
      ProbePool("sweep", 3, placement, reader, true, limit,
                (iree_device_size_t)bytes);'''
new = '''  // LOOM_PROBE_MASK=local isolates the declaration to its placement device, so
  // the same payload is measured with and without a peer in the scope.
  const char* mask_text = getenv("LOOM_PROBE_MASK");
  const bool local = mask_text && strcmp(mask_text, "local") == 0;
  const uint64_t device_mask = local ? (UINT64_C(1) << placement) : UINT64_C(3);
  const iree_host_size_t reader =
      local ? placement : (placement + 1) % kMemberCount;
  const uint64_t limit = bytes + (64ull << 20);
  fprintf(stderr,
          "\\n[sweep] ==== %s elastic budgeted, placement=device%d "
          "reader=device%d payload=%llu MiB budget=%llu MiB ====\\n",
          local ? "device-local" : "spanning", (int)placement, (int)reader,
          (unsigned long long)(bytes >> 20),
          (unsigned long long)(limit >> 20));
  const iree_time_t started = iree_time_now();
  const std::string outcome =
      ProbePool("sweep", device_mask, placement, reader, true, limit,
                (iree_device_size_t)bytes);'''
assert s.count(old) == 1
s = s.replace(old, new)
if "#include <cstring>" not in s:
    s = s.replace("#include <cstdio>", "#include <cstdio>\n#include <cstring>", 1)
open(p, "w").write(s)
print("mask added")
