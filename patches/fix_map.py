p = "/root/tp/HANDOFF.md"
s = open(p).read()
a = """  permanently, not just now. Note the DRM numbering: `card0` is `amdgpu://0`
  and **`card2`** is `amdgpu://1`; there is no `card1` counter."""
b = """  permanently, not just now. **The device ordinals are INVERTED relative to
  the DRM card numbers**, established by a staged placement probe:

      amdgpu://0  =  DRM card2  =  PCI 08:00.0
      amdgpu://1  =  DRM card0  =  PCI 07:00.0

  and there is no `card1` counter. The same ordinals apply to `rdna://`.
  `placement` IS honored - the declaration is respected exactly, the ordinal
  simply does not mean the DRM number. **This map was recorded backwards for a
  whole session**, which made a correct span18 result look like an anomaly: we
  read "shard.0's placement card sat untouched while the other filled" when in
  fact shard.0 was placed on card2 and filling it was exactly correct. Always
  report the URI and the DRM card together so a reading cannot be misattributed
  later."""
assert s.count(a) == 1
open(p, "w").write(s.replace(a, b, 1))
print("inverted device mapping recorded with its consequence")
