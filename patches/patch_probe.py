import io, sys, re

path = "/root/src/hrx-system/loom/src/loom/runtime/device/device_group_test.cc"
src = open(path).read()

# ---------------------------------------------------------------- 1. Try* split
old_fill = '''  void FillThrough(iree_host_size_t member, iree_hal_buffer_t* buffer,
                   iree_device_size_t offset, uint32_t pattern,
                   iree_device_size_t length) {
    const iree_hal_fill_region_t region = {'''
new_fill = '''  static iree_status_t TryFillThrough(loom_runtime_execution_t* execution,
                                      iree_hal_buffer_t* buffer,
                                      iree_device_size_t offset,
                                      uint32_t pattern,
                                      iree_device_size_t length) {
    const iree_hal_fill_region_t region = {'''
assert src.count(old_fill) == 1
src = src.replace(old_fill, new_fill)

old_fill_tail = '''    uint64_t value = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(executions_[member], 1, &fill, &value));
    IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[member]));
  }
'''
new_fill_tail = '''    uint64_t value = 0;
    IREE_RETURN_IF_ERROR(
        loom_runtime_execution_transfer(execution, 1, &fill, &value));
    return loom_runtime_execution_drain(execution);
  }

  void FillThrough(iree_host_size_t member, iree_hal_buffer_t* buffer,
                   iree_device_size_t offset, uint32_t pattern,
                   iree_device_size_t length) {
    IREE_ASSERT_OK(
        TryFillThrough(executions_[member], buffer, offset, pattern, length));
  }
'''
assert src.count(old_fill_tail) == 1
src = src.replace(old_fill_tail, new_fill_tail)

old_dl = '''  void DownloadThrough(iree_host_size_t member, iree_hal_buffer_t* buffer,
                       iree_device_size_t offset, void* target,
                       iree_device_size_t length) {
    const iree_hal_transfer_region_t region = {'''
new_dl = '''  static iree_status_t TryDownloadThrough(loom_runtime_execution_t* execution,
                                          iree_hal_buffer_t* buffer,
                                          iree_device_size_t offset,
                                          void* target,
                                          iree_device_size_t length) {
    const iree_hal_transfer_region_t region = {'''
assert src.count(old_dl) == 1
src = src.replace(old_dl, new_dl)

old_dl_tail = '''    uint64_t value = 0;
    IREE_ASSERT_OK(loom_runtime_execution_transfer(executions_[member], 1,
                                                   &download, &value));
    IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[member]));
  }
'''
new_dl_tail = '''    uint64_t value = 0;
    IREE_RETURN_IF_ERROR(
        loom_runtime_execution_transfer(execution, 1, &download, &value));
    return loom_runtime_execution_drain(execution);
  }

  void DownloadThrough(iree_host_size_t member, iree_hal_buffer_t* buffer,
                       iree_device_size_t offset, void* target,
                       iree_device_size_t length) {
    IREE_ASSERT_OK(TryDownloadThrough(executions_[member], buffer, offset,
                                      target, length));
  }
'''
assert src.count(old_dl_tail) == 1
src = src.replace(old_dl_tail, new_dl_tail)

# ------------------------------------------------- 2. ProbePool declaration
anchor = '''  void MeasureExchangeChain(iree_host_size_t shard_count);
'''
decl = '''  void MeasureExchangeChain(iree_host_size_t shard_count);

  // One peer-access probe over a pool declared the way a serving deployment
  // declares its bulk shard storage: loom_runtime_device_group_create_pool
  // with an explicit DEVICE placement on group device 0, rather than the
  // create_pool_shards set the cases above use. |span| selects whether the
  // membership also admits device 1, |elastic| the backing, |memory_limit| the
  // budget in bytes (zero leaves it unbudgeted) and |bytes| the payload
  // reserved, written through device 0's queue and read back through the
  // reading device's own queue. Returns "ok" or the first refusing stage and
  // its status, so the caller reports which stage a configuration dies at
  // instead of aborting on the first one.
  std::string ProbePool(const char* name, bool span, bool elastic,
                        uint64_t memory_limit, iree_device_size_t bytes);
'''
assert src.count(anchor) == 1
src = src.replace(anchor, decl)

# ------------------------------------------------- 3. definition + test cases
tail = '''
// ---------------------------------------------------------------------------
// Peer access to BUDGETED spanning-pool storage.
//
// The shard-set cases above prove peer transfer and peer dispatch access over
// a spanning storage set, but that set is created through
// create_pool_shards: fixed backing, no budget, placement chosen internally.
// A serving deployment instead declares each bulk pool itself with an
// explicit DEVICE placement, elastic backing and a memory_bytes budget. The
// probe below holds the payload and the peer read fixed and varies only
// membership, backing and budget, so a refusal names which of the three it
// belongs to rather than being attributed to volume.
// ---------------------------------------------------------------------------

// Stage label and status text of one refused probe stage. Consumes |status|.
std::string DescribeStage(const char* stage, iree_status_t status) {
  std::string text(stage);
  text.append(": ");
  char* buffer = nullptr;
  iree_host_size_t length = 0;
  iree_allocator_t allocator = iree_allocator_system();
  if (iree_status_to_string(status, &allocator, &buffer, &length)) {
    text.append(buffer, length);
    iree_allocator_free(allocator, buffer);
  } else {
    text.append(iree_status_code_string(iree_status_code(status)));
  }
  iree_status_ignore(status);
  return text;
}

std::string DeviceGroupTest::ProbePool(const char* name, bool span,
                                       bool elastic, uint64_t memory_limit,
                                       iree_device_size_t bytes) {
  const uint64_t device_mask = span ? UINT64_C(3) : UINT64_C(1);
  const iree_host_size_t reader = span ? 1 : 0;
  loom_runtime_pool_options_t options = {
      .elastic = elastic,
      .weight_slab_size = kSlabBytes,
      .state_slab_size = kSlabBytes,
      .memory_limit = memory_limit,
  };
  options.placement.kind = LOOM_RUNTIME_POOL_PLACEMENT_DEVICE;
  options.placement.ordinal = 0;
  loom_runtime_pool_t* pool = nullptr;
  iree_status_t status = loom_runtime_device_group_create_pool(
      group_, {iree_make_cstring_view(name), device_mask}, &options, &pool);
  if (!iree_status_is_ok(status)) {
    return DescribeStage("create", status);
  }

  std::string failure;
  // The storage half of peer access, asked of the created pool exactly as the
  // shard-set case asks it: every member's transfer family moves these bytes
  // and every member's dispatch family binds them.
  for (iree_host_size_t member = 0; member < 2 && failure.empty(); ++member) {
    if (!(device_mask & (UINT64_C(1) << member))) continue;
    auto* device = loom_runtime_device_group_at(group_, member);
    status = iree_hal_pool_validate_family_usage(
        loom_runtime_pool_storage(pool),
        iree_hal_queue_family(loom_runtime_device_transfer_queue(device)),
        IREE_HAL_BUFFER_USAGE_TRANSFER);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("qualify-transfer", status);
      break;
    }
    status = iree_hal_pool_validate_family_usage(
        loom_runtime_pool_storage(pool),
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
        IREE_HAL_BUFFER_USAGE_STORAGE);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("qualify-storage", status);
    }
  }

  // Storage is acquired the way the declared backing acquires it: an elastic
  // pool through a virtual reservation and an explicit commit, which is the
  // path a materializing parameter bank takes, and a fixed pool through one
  // pool allocation.
  loom_runtime_virtual_buffer_t* reservation = nullptr;
  loom_runtime_storage_statistics_t statistics = {};
  iree_hal_buffer_t* buffer = nullptr;
  if (failure.empty()) {
    if (elastic) {
      status = loom_runtime_virtual_buffer_allocate(
          loom_runtime_pool_memory(pool),
          loom_runtime_pool_weight_geometry(pool), bytes, 4096, &statistics,
          &reservation);
      if (!iree_status_is_ok(status)) {
        failure = DescribeStage("reserve", status);
      } else {
        status = loom_runtime_virtual_buffer_commit(reservation, 0, bytes);
        if (!iree_status_is_ok(status)) {
          failure = DescribeStage("commit", status);
        } else {
          buffer = loom_runtime_virtual_buffer_handle(reservation);
        }
      }
    } else {
      status = iree_hal_pool_allocate_buffer(
          loom_runtime_pool_storage(pool),
          iree_hal_make_pool_reservation_request(bytes, 4096),
          iree_infinite_timeout(), &buffer);
      if (!iree_status_is_ok(status)) {
        failure = DescribeStage("allocate", status);
      }
    }
  }

  // Independent timelines on the writing and reading devices, both against
  // this one pool, so the read crosses cards without a second pool mediating.
  for (iree_host_size_t member = 0; member < 2 && failure.empty(); ++member) {
    if (member != 0 && member != reader) continue;
    if (executions_[member]) continue;
    status = loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, member), pool,
        &executions_[member]);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("execution", status);
    }
  }

  // First and last word of the reservation, so a reservation whose tail slab
  // never materialized is caught rather than reported as a pass.
  const iree_device_size_t offsets[2] = {
      0, bytes >= 2 * sizeof(uint32_t)
             ? (iree_device_size_t)(bytes - sizeof(uint32_t))
             : 0};
  for (int i = 0; i < 2 && failure.empty(); ++i) {
    const uint32_t pattern = 0xA5A50000u + (uint32_t)i;
    status = TryFillThrough(executions_[0], buffer, offsets[i], pattern,
                            sizeof(pattern));
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("fill", status);
      break;
    }
    uint32_t observed = 0;
    status = TryDownloadThrough(executions_[reader], buffer, offsets[i],
                                &observed, sizeof(observed));
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("peer-read", status);
      break;
    }
    if (observed != pattern) {
      char text[128];
      snprintf(text, sizeof(text),
               "verify: offset %lld read 0x%08x, expected 0x%08x",
               (long long)offsets[i], observed, pattern);
      failure.assign(text);
    }
  }

  // Every probe retires its own resources; the group keeps the pool, which
  // holds no backing once the reservation is freed.
  for (iree_host_size_t member = 0; member < 2; ++member) {
    if (!executions_[member]) continue;
    IREE_EXPECT_OK(loom_runtime_execution_drain(executions_[member]));
    loom_runtime_execution_release(executions_[member]);
    executions_[member] = nullptr;
  }
  if (!elastic) {
    iree_hal_buffer_release(buffer);
  }
  if (reservation) {
    IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(reservation));
  }
  return failure.empty() ? std::string("ok") : failure;
}

// Skips unless both cards can own an explicit allocation domain, which every
// placement case here requires.
#define LOOM_PROBE_REQUIRE_PLACEMENT(count)                            \\
  for (iree_host_size_t i = 0; i < (count); ++i) {                     \\
    const uint32_t node = PhysicalNode(i);                             \\
    if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||              \\
        !PlacementIsEnforceable(i, node)) {                            \\
      GTEST_SKIP() << "group device " << i                             \\
                   << " cannot own a pool's allocation domain";        \\
    }                                                                  \\
  }

// Membership, backing and budget varied independently at one small payload.
// The device-local rows establish that each backing materializes and verifies
// at all on this host; the spanning rows add only the peer read.
TEST_F(DeviceGroupTest, BudgetedSpanningPoolPeerAccessByDeclaration) {
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  LOOM_PROBE_REQUIRE_PLACEMENT(kMemberCount)
  constexpr iree_device_size_t kProbeBytes = 4 * 1024 * 1024;
  constexpr uint64_t kBudget = 64 * 1024 * 1024;
  struct Case {
    const char* name;
    bool span;
    bool elastic;
    uint64_t limit;
  };
  const Case cases[] = {
      {"local-fixed-unbudgeted", false, false, 0},
      {"local-fixed-budgeted", false, false, kBudget},
      {"local-elastic-unbudgeted", false, true, 0},
      {"local-elastic-budgeted", false, true, kBudget},
      {"span-fixed-unbudgeted", true, false, 0},
      {"span-fixed-budgeted", true, false, kBudget},
      {"span-elastic-unbudgeted", true, true, 0},
      {"span-elastic-budgeted", true, true, kBudget},
  };
  fprintf(stderr,
          "\\n[probe] ==== placement=device0 payload=%lld B budget=%lld B "
          "====\\n",
          (long long)kProbeBytes, (long long)kBudget);
  for (const auto& probe : cases) {
    const std::string outcome =
        ProbePool(probe.name, probe.span, probe.elastic, probe.limit,
                  kProbeBytes);
    fprintf(stderr, "[probe] %-26s span=%d elastic=%d budget=%-10llu -> %s\\n",
            probe.name, probe.span ? 1 : 0, probe.elastic ? 1 : 0,
            (unsigned long long)probe.limit, outcome.c_str());
    EXPECT_EQ(outcome, "ok") << probe.name;
  }
  fprintf(stderr, "[probe] ==== END ====\\n");
}

// The same spanning budgeted declaration at growing payloads. A ceiling shows
// up as the first size whose commit or peer read refuses while every smaller
// one verified.
TEST_F(DeviceGroupTest, BudgetedSpanningPoolPeerAccessSizeSweep) {
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  LOOM_PROBE_REQUIRE_PLACEMENT(kMemberCount)
  const uint64_t sizes[] = {
      4ull * 1024 * 1024,   64ull * 1024 * 1024,  256ull * 1024 * 1024,
      1024ull * 1024 * 1024, 4ull << 30,          9ull << 30,
      18ull << 30,
  };
  fprintf(stderr,
          "\\n[sweep] ==== spanning, elastic, budgeted, placement=device0 "
          "====\\n");
  for (const uint64_t bytes : sizes) {
    char name[64];
    snprintf(name, sizeof(name), "sweep-%llumib",
             (unsigned long long)(bytes >> 20));
    // The budget covers the payload plus the reservation's own minimum
    // mapping, which is charged to the same allowance.
    const uint64_t limit = bytes + (64ull * 1024 * 1024);
    const iree_time_t started = iree_time_now();
    const std::string outcome =
        ProbePool(name, true, true, limit, (iree_device_size_t)bytes);
    const int64_t elapsed_ms = (iree_time_now() - started) / 1000000;
    fprintf(stderr, "[sweep] %8llu MiB budget %8llu MiB %6lld ms -> %s\\n",
            (unsigned long long)(bytes >> 20),
            (unsigned long long)(limit >> 20), (long long)elapsed_ms,
            outcome.c_str());
    if (outcome != "ok") {
      fprintf(stderr, "[sweep] stopping at first refusal\\n");
      break;
    }
  }
  fprintf(stderr, "[sweep] ==== END ====\\n");
}

}  // namespace
'''
closing = '\n}  // namespace\n'
assert src.endswith(closing), repr(src[-40:])
src = src[: -len(closing)] + tail
open(path, "w").write(src)
print("patched", len(src))
