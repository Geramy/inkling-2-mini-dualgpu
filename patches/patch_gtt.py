p = "/root/src/hrx-system/loom/src/loom/runtime/device/device_group_test.cc"
s = open(p).read()
old = '''// Per-card native VRAM accounting, read from each DRM node this host exposes.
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
}'''
new = '''// One DRM node's counter in MiB, or -1 when the node does not expose it.
long long CardCounter(int card, const char* counter) {
  char path[160];
  snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/%s", card,
           counter);
  FILE* file = fopen(path, "r");
  if (!file) return -1;
  unsigned long long used = 0;
  const bool read = fscanf(file, "%llu", &used) == 1;
  fclose(file);
  return read ? (long long)(used / (1024ull * 1024ull)) : -1;
}

// Per-card native accounting, read from each DRM node this host exposes. A
// declared placement is an application coordinate; VRAM is the only
// observation that says which physical card the backing reached. GTT is
// reported beside it because that is where a peer-imported allocation lands on
// cards with no shared memory fabric, so a card paying for a peer's storage
// shows up here and nowhere in its own VRAM.
std::string VramUsage() {
  std::string text;
  for (int card = 0; card < 8; ++card) {
    const long long vram = CardCounter(card, "mem_info_vram_used");
    if (vram < 0) continue;
    const long long gtt = CardCounter(card, "mem_info_gtt_used");
    char line[96];
    snprintf(line, sizeof(line), "card%d[vram=%lldMiB gtt=%lldMiB] ", card,
             vram, gtt);
    text.append(line);
  }
  return text;
}'''
assert s.count(old) == 1
s = s.replace(old, new)
open(p, "w").write(s)
print("gtt added")
