import sys
p = "/root/src/hrx-system/loom/src/loom/runtime/device/device_group_test.cc"
s = open(p).read()

anchor = """  EXPECT_EQ(loom_runtime_pool_flag_offset(1), LOOM_RUNTIME_POOL_FLAG_STRIDE);
}
"""
assert s.count(anchor) == 1, s.count(anchor)

add = """  EXPECT_EQ(loom_runtime_pool_flag_offset(1), LOOM_RUNTIME_POOL_FLAG_STRIDE);
}

// Reports, per member, which atomic operations the ordering flag pool actually
// guarantees at each access site: the queue site of the exchange lane, the
// queue site of the lane models dispatch on, and the PROGRAM site of that same
// dispatch family. A kernel that spins on a flag word issues its atomic at the
// PROGRAM site, so that column is what such a spin may rely on; an unqualified
// site reports zero.
TEST_F(DeviceGroupTest, FlagPoolAtomicSitesReportWhatAKernelMayRelyOn) {
  constexpr iree_host_size_t kMemberCount = 2;
  constexpr uint64_t kMemberMask = (UINT64_C(1) << kMemberCount) - 1;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  loom_runtime_pool_t* flags = nullptr;
  if (!CreateFlagPool(IREE_SV("flags"), kMemberMask, &flags)) {
    GTEST_SKIP() << "no native route carries peer-visible ordering flags: "
                 << flag_pool_refusal_;
  }
  const iree_hal_pool_t* storage = loom_runtime_pool_storage(flags);
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    auto* device = loom_runtime_device_group_at(group_, i);
    const iree_hal_queue_family_t* exchange =
        iree_hal_queue_family(loom_runtime_device_exchange_queue(device));
    const iree_hal_queue_family_t* dispatch =
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device));
    fprintf(stderr, "member %d exchange_family=%p dispatch_family=%p same=%d\\n",
            (int)i, (const void*)exchange, (const void*)dispatch,
            exchange == dispatch ? 1 : 0);
    struct {
      const char* label;
      iree_hal_memory_site_t site;
    } probes[] = {
        {"QUEUE(exchange)", {IREE_HAL_MEMORY_SITE_QUEUE, exchange}},
        {"QUEUE(dispatch)", {IREE_HAL_MEMORY_SITE_QUEUE, dispatch}},
        {"PROGRAM(exchange)", {IREE_HAL_MEMORY_SITE_PROGRAM, exchange}},
        {"PROGRAM(dispatch)", {IREE_HAL_MEMORY_SITE_PROGRAM, dispatch}},
    };
    for (const auto& probe : probes) {
      iree_hal_memory_scope_t scope = {};
      iree_status_t resolved = iree_hal_device_group_resolve_memory_scope(
          loom_runtime_device_group_handle(group_), probe.site, &scope);
      if (!iree_status_is_ok(resolved)) {
        fprintf(stderr, "  member %d %-18s RESOLVE FAILED\\n", (int)i,
                probe.label);
        iree_status_ignore(resolved);
        continue;
      }
      const auto ops = iree_hal_pool_query_atomic_operations(storage, scope);
      fprintf(stderr,
              "  member %d %-18s device32=0x%08x system32=0x%08x\\n", (int)i,
              probe.label, ops.device_scope_32, ops.system_scope_32);
    }
  }
}
"""
open(p, "w").write(s.replace(anchor, add, 1))
print("inserted FlagPoolAtomicSitesReportWhatAKernelMayRelyOn")
