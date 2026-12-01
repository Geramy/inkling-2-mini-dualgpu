p = "/root/tp/HANDOFF.md"
s = open(p).read()

# --- 1. Correct the "retiring frees nothing" claim, which was contaminated --
a = """That last point is measured, not inferred. A model that had reached `ready` was
retired with `mode: abort`, and the card's used-VRAM counter read **31,208 MiB
before and 31,208 MiB after - a change of exactly zero.** So retiring even a
fully prepared model reclaims nothing of a startup reservation."""
b = """**CORRECTION: THAT IS WRONG, AND SO WAS THE MEASUREMENT I OFFERED FOR IT.**
Retiring a model DOES release its memory. Measured cleanly later:

    card2  21,770 MiB  ->    154 MiB   on retiring a prepared model
    card0  23,261 MiB  ->    834 MiB   on retiring a prepared model

The earlier "31,208 MiB before and after, a change of exactly zero" reading was
taken during a window when another agent's `device_group_test` held 16.9 GiB on
that card with no live owner visible to me. The reading was real; the
attribution was not. I had recorded it as an upgrade "from inference to
measurement", which made a contaminated number look like the firmest fact in
the section.

**By extension, treat "startup pool reservations are never released" as
unverified too** - it rests on the same window. Terminating a process certainly
releases; retiring a model also releases; whether an unused pool reservation
lingers is simply not established.

The operational lesson stands and is sharpened: **a reading that will carry an
argument must be attributed to a live owner before it is trusted.** Scan
`/proc/*/fd` for `/dev/dri` and kfd handles."""
assert s.count(a) == 1
s = s.replace(a, b, 1)

# --- 2. New section: residency wave 1 -------------------------------------
anchor = "--------------------------------------------------------------------------------\n## 7d. A GAP AGAINST THE STATED GOAL"
new = """--------------------------------------------------------------------------------
## 7e. RESIDENCY WAVE 1: THE MECHANISM, AND FIVE TRAPS IN IT

Wave 1 makes `@prepare_weight` return real per-shard slices instead of 0, for
tensors that slice contiguously and need no repack. The pilot is
`output.weight`; `gate_up` carries the memory and is next. Patch:
`/root/tp/resident_head_patch.py`, in the rebuild chain after the policy copy.

### The two paths, and which applies

`weights.c:365-370` is the contract. With **no** preparer command, the captured
inputs must cover the reflected parameter **exactly and without gaps** - both
`byte_length` and `payload_length`. So the no-command path cannot describe a
subset of what the dispatch declares; it can only cover it. The way to slice a
tensor is therefore to **shrink what the dispatch declares** and have the policy
capture exactly that.

    contiguous slice  ->  shrink the declared view + one @input over this card's
                          range + return that length.  NO @stage call.
    strided slice     ->  @declare_slice, which captures the WHOLE source and
                          lets kernel/weight_slice.loom gather. This is what
                          ffn_down_exps and attn_output need.

A per-card declared view is expressible: `attn_output` already does it with
`view<2304x[%oproj_blocks]x34xi8>`, a config-derived extent.

### Trap 1: `@parameter` reports the SOURCE length, not the reflected one

`@parameter(0, key, ...)` returns the **checkpoint tensor's** byte length. It is
NOT the per-card reflected size, so it is the right thing to assert the file's
geometry against (a requant or changed vocabulary) and the wrong thing to
compare a per-card slice to. The per-card side needs no assertion at all: the
runtime enforces it via the contract above.

### Trap 2: `@key_ends_with` collides on `output.weight`

`"blk.0.attn_output.weight"` **ends with** `"output.weight"`. A suffix match for
the output head therefore claims all 24 attention tensors and slices them to the
vocabulary's geometry. Use `@key_equals` (whole-key equality) for any tensor that
is not layer-qualified. This was caught by the runtime's own range check -
`input range offset 0 length 244870992 exceeds checkpoint tensor length
7520256` - which named the tensor and gave it away.

### Trap 3: the existing `.attn_output.weight` arm has never executed

Its assertion is correct in form - it checks the source length against
7,520,256, which is what `@parameter` reports - but **the branch runs only when
sharded, and no sharded preparation had ever reached it before wave 1.** So it
is unvalidated code that looks like working code. The same is true of the whole
`%sharded` branch of the policy prior to wave 1. Do not assume any of it is
proven just because N=1 gates pass; N=1 never enters that branch at all.

### Trap 4: `output.weight` and `token_embd.weight` are a trap for the reader

Identical shape, identical size (2304 x 201024 Q8_0, 0.4583 GiB each), and only
one of them is splittable:

* `output.weight` - the LM head, a **matmul** over vocab. Splittable.
* `token_embd.weight` - the embedding, a **lookup by token id**, with no vocab
  offset anywhere in the embed path. Every card must embed arbitrary input
  tokens, so a card holding only some rows reads garbage for the rest.
  **NOT splittable** without a cross-card gather that does not exist.

### Trap 5: the head split is conditional, and the policy must agree

`prepare.loom` splits the vocabulary only when `inkling.sampling_decomposable`
is set, because a vocabulary split makes `top_p` wrong otherwise. The residency
policy must read the **same option from the same options object** and gate on it
identically, or it will slice a weight the dispatch still expects whole. Note
also that the split covers the **logical 200058** rows, not the tensor's 201024,
so 966 padding rows are resident on no card once split. Nothing computes them.

### The detector, and why it exists

The N=1 digest gate is **structurally blind** to a wrong slice-and-offset
pairing: at one shard `vocab_first` is 0 and the slice is the whole tensor, so
the correct and broken forms are byte-identical. So the invariant is checked at
startup instead, in `prepare.loom`:

    vocab_weight_first + vocab_count <= vocab_rows_resident

**Demonstrated firing**, not assumed: with the origin deliberately left at
`vocab_first` while the weight was sliced, registration failed with
*"the output head would read past the rows of output.weight resident on this
card, so its weight slice and its row origin disagree"*, and the correct build
reached `ready` immediately afterwards. An assertion never observed to fire is
an assumption, not an instrument.

### Measuring residency: `ready` is NOT residency

**Preparation is lazy.** A model can report `registration: ready` with
`waiting: None` while the cards hold a few hundred MiB; the bulk materializes
only when an inference request is driven to completion. Reading the counters
straight after registration shows a few hundred MiB for every arm and makes any
slice look like it did nothing.

So each measurement arm must: register, **drive at least one request to
completion**, read both counters on both cards, tear down, and confirm the
counters return to baseline before the next arm.

And `pool_backing: fixed` reports no retained memory, so a commit delta must be
measured on **elastic** backing with a `memory_bytes` budget -
`loom_runtime_pool_options_validate` rejects a budget with fixed backing, so the
two come together, which is also what the real `shard.N` pools use.

--------------------------------------------------------------------------------
## 7d. A GAP AGAINST THE STATED GOAL"""
assert s.count(anchor) == 1
s = s.replace(anchor, new, 1)

# --- 3. the inverted device mapping ---------------------------------------
a3 = """  `mem_info_vram_total`and decide whether the reservation is affordable"""
if a3 not in s:
    a3 = """  `mem_info_vram_total` and decide whether the reservation is affordable"""
b3 = """  `mem_info_vram_total` and decide whether the reservation is affordable"""
if a3 in s:
    s = s.replace(a3, b3, 1)

a4 = """  `mem_info_vram_total`. Note the DRM numbering: `card0` is `amdgpu://0`
  and **`card2`** is `amdgpu://1`; there is no `card1` counter."""
b4 = """  `mem_info_vram_total`. **The device ordinals are INVERTED relative to the
  DRM card numbers**, measured by a staged placement probe:

      amdgpu://0  =  DRM card2  =  PCI 08:00.0
      amdgpu://1  =  DRM card0  =  PCI 07:00.0

  and there is no `card1` counter. `placement` IS honored - the declaration is
  respected exactly, the ordinal simply does not mean the DRM number. This map
  had been recorded backwards for a whole session and caused a correct span18
  result to be read as an anomaly. Always report the URI and the DRM card
  together."""
if a4 in s:
    s = s.replace(a4, b4, 1)
    print("device mapping corrected")
else:
    print("NOTE: device-mapping anchor not found; mapping recorded in 7e instead")

open(p, "w").write(s)
print("handoff updated with wave 1 and the retirement correction")
