p = "/root/src/hrx-system/loom/src/loom/runtime/device/device_group_test.cc"
s = open(p).read()

tail = r'''
// Exactly /root/tp-devices-span18.json's shape, held simultaneously: one
// budgeted pool per card, each spanning both cards, each placed on its own
// card. A serving deployment's two bulk shard pools coexist, so a limit that
// only one of them can satisfy is invisible to a probe that holds one at a
// time. Payload comes from LOOM_PROBE_PAIR_BYTES so each size is measured in
// its own process.
TEST_F(DeviceGroupTest, TwoSpanningBudgetedPoolsOnePerCard) {
  const char* requested = getenv("LOOM_PROBE_PAIR_BYTES");
  if (!requested) {
    GTEST_SKIP() << "set LOOM_PROBE_PAIR_BYTES to the per-pool payload";
  }
  const unsigned long long bytes = strtoull(requested, nullptr, 0);
  ASSERT_GT(bytes, 0u);
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  LOOM_PROBE_REQUIRE_PLACEMENT(kMemberCount)
  const uint64_t limit = bytes + (64ull << 20);
  fprintf(stderr,
          "\n[pair] ==== two spanning budgeted pools, %llu MiB payload / "
          "%llu MiB budget each ====\n",
          bytes >> 20, limit >> 20);
  fprintf(stderr, "[pair] start           %s\n", VramUsage().c_str());

  std::array<loom_runtime_pool_t*, kMemberCount> pools = {};
  std::array<loom_runtime_virtual_buffer_t*, kMemberCount> owned = {};
  std::array<loom_runtime_storage_statistics_t, kMemberCount> accounting = {};
  std::array<iree_hal_buffer_t*, kMemberCount> payload = {};
  std::string failure;

  for (iree_host_size_t i = 0; i < kMemberCount && failure.empty(); ++i) {
    char name[32];
    snprintf(name, sizeof(name), "shard.%d", (int)i);
    loom_runtime_pool_options_t options = {
        .elastic = true,
        .weight_slab_size = kSlabBytes,
        .state_slab_size = kSlabBytes,
        .memory_limit = limit,
    };
    options.placement.kind = LOOM_RUNTIME_POOL_PLACEMENT_DEVICE;
    options.placement.ordinal = (uint32_t)i;
    iree_status_t status = loom_runtime_device_group_create_pool(
        group_, {iree_make_cstring_view(name), UINT64_C(3)}, &options,
        &pools[i]);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("create", status);
      break;
    }
    status = loom_runtime_virtual_buffer_allocate(
        loom_runtime_pool_memory(pools[i]),
        loom_runtime_pool_weight_geometry(pools[i]),
        (iree_device_size_t)bytes, 4096, &accounting[i], &owned[i]);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("reserve", status);
      break;
    }
    status = loom_runtime_virtual_buffer_commit(owned[i], 0,
                                                (iree_device_size_t)bytes);
    fprintf(stderr, "[pair] shard.%d committed %s\n", (int)i,
            VramUsage().c_str());
    if (!iree_status_is_ok(status)) {
      char stage[32];
      snprintf(stage, sizeof(stage), "commit shard.%d", (int)i);
      failure = DescribeStage(stage, status);
      break;
    }
    payload[i] = loom_runtime_virtual_buffer_handle(owned[i]);
  }

  // Each shard is written on its own card and read back through the other
  // card's queue, which is the access the spanning membership exists for.
  for (iree_host_size_t i = 0; i < kMemberCount && failure.empty(); ++i) {
    iree_status_t status = loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, i), pools[i], &executions_[i]);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("execution", status);
    }
  }
  for (iree_host_size_t i = 0; i < kMemberCount && failure.empty(); ++i) {
    const iree_host_size_t peer = (i + 1) % kMemberCount;
    const iree_device_size_t offsets[2] = {
        0, (iree_device_size_t)(bytes - sizeof(uint32_t))};
    for (int k = 0; k < 2 && failure.empty(); ++k) {
      const uint32_t pattern = 0x5A5A0000u + (uint32_t)(i * 2 + k);
      iree_status_t status = TryFillThrough(executions_[i], payload[i],
                                            offsets[k], pattern,
                                            sizeof(pattern));
      if (!iree_status_is_ok(status)) {
        failure = DescribeStage("fill", status);
        break;
      }
      uint32_t observed = 0;
      status = TryDownloadThrough(executions_[peer], payload[i], offsets[k],
                                  &observed, sizeof(observed));
      if (!iree_status_is_ok(status)) {
        failure = DescribeStage("peer-read", status);
        break;
      }
      if (observed != pattern) {
        char text[160];
        snprintf(text, sizeof(text),
                 "verify shard.%d offset %lld read 0x%08x expected 0x%08x",
                 (int)i, (long long)offsets[k], observed, pattern);
        failure.assign(text);
      }
    }
  }

  fprintf(stderr, "[pair] both held      %s\n", VramUsage().c_str());
  fprintf(stderr, "[pair] %llu MiB each -> %s\n", bytes >> 20,
          failure.empty() ? "ok" : failure.c_str());

  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    if (!executions_[i]) continue;
    IREE_EXPECT_OK(loom_runtime_execution_drain(executions_[i]));
    loom_runtime_execution_release(executions_[i]);
    executions_[i] = nullptr;
  }
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    if (owned[i]) IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(owned[i]));
  }
  fprintf(stderr, "[pair] after free     %s\n", VramUsage().c_str());
  fprintf(stderr, "[pair] ==== END ====\n");
}

}  // namespace
'''
closing = '\n}  // namespace\n'
assert s.endswith(closing), repr(s[-40:])
s = s[: -len(closing)] + tail
open(p, "w").write(s)
print("pair test added")
