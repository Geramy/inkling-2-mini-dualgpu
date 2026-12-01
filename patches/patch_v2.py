path = "/root/src/hrx-system/loom/src/loom/runtime/device/device_group_test.cc"
src = open("/root/tp/device_group_test.cc.orig").read()

# ------------------------------------------------- 1. status-returning Try*
old = '''  void FillThrough(iree_host_size_t member, iree_hal_buffer_t* buffer,
                   iree_device_size_t offset, uint32_t pattern,
                   iree_device_size_t length) {
    const iree_hal_fill_region_t region = {'''
new = '''  static iree_status_t TryFillThrough(loom_runtime_execution_t* execution,
                                      iree_hal_buffer_t* buffer,
                                      iree_device_size_t offset,
                                      uint32_t pattern,
                                      iree_device_size_t length) {
    const iree_hal_fill_region_t region = {'''
assert src.count(old) == 1
src = src.replace(old, new)

old = '''    uint64_t value = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(executions_[member], 1, &fill, &value));
    IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[member]));
  }
'''
new = '''    uint64_t value = 0;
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
assert src.count(old) == 1
src = src.replace(old, new)

old = '''  void DownloadThrough(iree_host_size_t member, iree_hal_buffer_t* buffer,
                       iree_device_size_t offset, void* target,
                       iree_device_size_t length) {
    const iree_hal_transfer_region_t region = {'''
new = '''  static iree_status_t TryDownloadThrough(loom_runtime_execution_t* execution,
                                          iree_hal_buffer_t* buffer,
                                          iree_device_size_t offset,
                                          void* target,
                                          iree_device_size_t length) {
    const iree_hal_transfer_region_t region = {'''
assert src.count(old) == 1
src = src.replace(old, new)

old = '''    uint64_t value = 0;
    IREE_ASSERT_OK(loom_runtime_execution_transfer(executions_[member], 1,
                                                   &download, &value));
    IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[member]));
  }
'''
new = '''    uint64_t value = 0;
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
assert src.count(old) == 1
src = src.replace(old, new)

# ------------------------------------------------- 2. declaration
anchor = '''  void MeasureExchangeChain(iree_host_size_t shard_count);
'''
decl = '''  void MeasureExchangeChain(iree_host_size_t shard_count);

  // One peer-access probe over a pool declared the way a serving deployment
  // declares its bulk shard storage: loom_runtime_device_group_create_pool
  // with an explicit DEVICE placement, rather than the create_pool_shards set
  // the cases above use. |device_mask| is the pool's membership, |placement|
  // the group device whose allocation domain it requires, |reader| the group
  // device whose own queue reads the payload back, |elastic| the backing,
  // |memory_limit| the budget in bytes (zero leaves it unbudgeted) and |bytes|
  // the payload reserved, written through the placement device's queue and
  // verified through the reader's. Returns "ok" or the first refusing stage
  // and its status, so a caller reports which stage a declaration dies at
  // instead of aborting on the first one, and prints each card's own VRAM
  // accounting around the commit so the backing is attributed to a card rather
  // than assumed to be where it was asked for.
  std::string ProbePool(const char* name, uint64_t device_mask,
                        iree_host_size_t placement, iree_host_size_t reader,
                        bool elastic, uint64_t memory_limit,
                        iree_device_size_t bytes);
'''
assert src.count(anchor) == 1
src = src.replace(anchor, decl)

# ------------------------------------------------- 3. definitions + cases
tail = r'''
// ---------------------------------------------------------------------------
// Peer access to BUDGETED spanning-pool storage.
//
// The shard-set cases above prove peer transfer and peer dispatch access over
// a spanning storage set, but that set is created through create_pool_shards:
// fixed backing, no budget, placement chosen internally. A serving deployment
// instead declares each bulk pool itself with an explicit DEVICE placement,
// elastic backing and a memory_bytes budget. The probe below holds the payload
// and the peer read fixed and varies only membership, backing, budget and the
// declared placement, so a refusal names which of those it belongs to rather
// than being attributed to volume.
// ---------------------------------------------------------------------------

// Stage label and status text of one refused probe stage. Consumes |status|.
std::string DescribeStage(const char* stage, iree_status_t status) {
  std::string text(stage);
  text.append(": ");
  char* buffer = nullptr;
  iree_host_size_t length = 0;
  iree_allocator_t allocator = iree_allocator_system();
  if (iree_status_to_string(status, &allocator, &buffer, &length)) {
    // The driver's own refusal is the measurement; its stack is not, and a
    // stack per probe would bury the table it belongs to.
    std::string full(buffer, length);
    const size_t stack = full.find("; stack:");
    text.append(stack == std::string::npos ? full : full.substr(0, stack));
    iree_allocator_free(allocator, buffer);
  } else {
    text.append(iree_status_code_string(iree_status_code(status)));
  }
  iree_status_ignore(status);
  return text;
}

// Per-card native VRAM accounting, read from each DRM node this host exposes.
// A declared placement is an application coordinate; this is the only
// observation that says which physical card the backing reached.
std::string VramUsage() {
  std::string text;
  for (int card = 0; card < 8; ++card) {
    char path[128];
    snprintf(path, sizeof(path),
             "/sys/class/drm/card%d/device/mem_info_vram_used", card);
    FILE* file = fopen(path, "r");
    if (!file) continue;
    unsigned long long used = 0;
    if (fscanf(file, "%llu", &used) != 1) used = 0;
    fclose(file);
    char line[64];
    snprintf(line, sizeof(line), "card%d=%lluMiB ", card,
             used / (1024ull * 1024ull));
    text.append(line);
  }
  return text;
}

std::string DeviceGroupTest::ProbePool(const char* name, uint64_t device_mask,
                                       iree_host_size_t placement,
                                       iree_host_size_t reader, bool elastic,
                                       uint64_t memory_limit,
                                       iree_device_size_t bytes) {
  loom_runtime_pool_options_t options = {
      .elastic = elastic,
      .weight_slab_size = kSlabBytes,
      .state_slab_size = kSlabBytes,
      .memory_limit = memory_limit,
  };
  options.placement.kind = LOOM_RUNTIME_POOL_PLACEMENT_DEVICE;
  options.placement.ordinal = (uint32_t)placement;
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

  fprintf(stderr, "[probe]   %-18s before-commit %s\n", name,
          VramUsage().c_str());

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

  fprintf(stderr, "[probe]   %-18s after-commit  %s\n", name,
          VramUsage().c_str());

  // Independent timelines on the placement and reading devices, both against
  // this one pool, so the read crosses cards without a second pool mediating.
  const iree_host_size_t members[2] = {placement, reader};
  for (int i = 0; i < 2 && failure.empty(); ++i) {
    if (executions_[members[i]]) continue;
    status = loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, members[i]), pool,
        &executions_[members[i]]);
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
    status = TryFillThrough(executions_[placement], buffer, offsets[i], pattern,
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
      char text[160];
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
  fprintf(stderr, "[probe]   %-18s after-free    %s\n", name,
          VramUsage().c_str());
  return failure.empty() ? std::string("ok") : failure;
}

// Skips unless both cards can own an explicit allocation domain, which every
// placement case here requires.
#define LOOM_PROBE_REQUIRE_PLACEMENT(count)                     \
  for (iree_host_size_t i = 0; i < (count); ++i) {              \
    const uint32_t node = PhysicalNode(i);                      \
    if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||       \
        !PlacementIsEnforceable(i, node)) {                     \
      GTEST_SKIP() << "group device " << i                      \
                   << " cannot own a pool's allocation domain"; \
    }                                                           \
  }

// Which physical card a declared DEVICE placement actually lands its backing
// on. The pool is device-local, so no peer route is involved and only the
// placement selector varies; a card whose own accounting does not move did
// not receive the payload.
TEST_F(DeviceGroupTest, DeclaredPlacementLandsBackingOnTheNamedCard) {
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  LOOM_PROBE_REQUIRE_PLACEMENT(kMemberCount)
  const iree_device_size_t bytes = 2048ull * 1024 * 1024;
  fprintf(stderr, "\n[probe] ==== device-local placement, %lld MiB ====\n",
          (long long)(bytes / (1024 * 1024)));
  for (iree_host_size_t ordinal = 0; ordinal < kMemberCount; ++ordinal) {
    char name[32];
    snprintf(name, sizeof(name), "local-device%d", (int)ordinal);
    fprintf(stderr, "[probe] placement=device%d node=%u uri=%s\n",
            (int)ordinal, PhysicalNode(ordinal),
            MemberUris(kMemberCount)[ordinal].c_str());
    const std::string outcome =
        ProbePool(name, UINT64_C(1) << ordinal, ordinal, ordinal, true,
                  bytes + (64ull << 20), bytes);
    fprintf(stderr, "[probe] placement=device%d -> %s\n", (int)ordinal,
            outcome.c_str());
  }
  fprintf(stderr, "[probe] ==== END ====\n");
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
    uint64_t mask;
    iree_host_size_t reader;
    bool elastic;
    uint64_t limit;
  };
  const Case cases[] = {
      {"local-fixed-unbudget", 1, 0, false, 0},
      {"local-elastic-unbudget", 1, 0, true, 0},
      {"local-elastic-budget", 1, 0, true, kBudget},
      {"span-fixed-unbudget", 3, 1, false, 0},
      {"span-elastic-unbudget", 3, 1, true, 0},
      {"span-elastic-budget", 3, 1, true, kBudget},
  };
  fprintf(stderr,
          "\n[probe] ==== placement=device0 payload=%lld B budget=%lld B "
          "====\n",
          (long long)kProbeBytes, (long long)kBudget);
  for (const auto& probe : cases) {
    const std::string outcome = ProbePool(probe.name, probe.mask, 0,
                                          probe.reader, probe.elastic,
                                          probe.limit, kProbeBytes);
    fprintf(stderr, "[probe] %-24s mask=%llu reader=%d elastic=%d budget=%-10llu -> %s\n",
            probe.name, (unsigned long long)probe.mask, (int)probe.reader,
            probe.elastic ? 1 : 0, (unsigned long long)probe.limit,
            outcome.c_str());
    EXPECT_EQ(outcome, "ok") << probe.name;
  }
  fprintf(stderr, "[probe] ==== END ====\n");
}

// One spanning, elastic, budgeted declaration at the payload named by
// LOOM_PROBE_BYTES, so each size is measured in its own process and no earlier
// size's backing is still accounted when the next one is asked for.
TEST_F(DeviceGroupTest, BudgetedSpanningPoolPeerAccessAtRequestedSize) {
  const char* requested = getenv("LOOM_PROBE_BYTES");
  if (!requested) {
    GTEST_SKIP() << "set LOOM_PROBE_BYTES to the payload to probe";
  }
  const unsigned long long bytes = strtoull(requested, nullptr, 0);
  ASSERT_GT(bytes, 0u);
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  LOOM_PROBE_REQUIRE_PLACEMENT(kMemberCount)
  const char* placement_text = getenv("LOOM_PROBE_PLACEMENT");
  const iree_host_size_t placement =
      placement_text ? (iree_host_size_t)strtoul(placement_text, nullptr, 0)
                     : 0;
  const iree_host_size_t reader = (placement + 1) % kMemberCount;
  const uint64_t limit = bytes + (64ull << 20);
  fprintf(stderr,
          "\n[sweep] ==== spanning elastic budgeted, placement=device%d "
          "reader=device%d payload=%llu MiB budget=%llu MiB ====\n",
          (int)placement, (int)reader, bytes >> 20, limit >> 20);
  const iree_time_t started = iree_time_now();
  const std::string outcome =
      ProbePool("sweep", 3, placement, reader, true, limit,
                (iree_device_size_t)bytes);
  fprintf(stderr, "[sweep] %8llu MiB %6lld ms -> %s\n", bytes >> 20,
          (long long)((iree_time_now() - started) / 1000000),
          outcome.c_str());
  fprintf(stderr, "[sweep] ==== END ====\n");
}

}  // namespace
'''
closing = '\n}  // namespace\n'
assert src.endswith(closing), repr(src[-40:])
src = src[: -len(closing)] + tail
open(path, "w").write(src)
print("patched v2", len(src))
