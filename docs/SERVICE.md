# Running loom-serve as a service

Two machines are described. The first part is the 4x R9700 machine (gfx1201,
`10.10.12.41`, user `nexus`). The W7900 host (gfx1100, `10.6.132.151`, user
`gloveles`) is described in its own section at the end.

## R9700 host (gfx1201, 10.10.12.41)

The same layout as the W7900 host: two dual-card replicas, each a `systemd --user`
`loom-serve` running the two-card tensor-parallel program on one pair of cards,
behind `loom-router` on port 8000. Clients name the model `inkling-2-mini`.

| | |
|---|---|
| replica A | `loom-serve-a.service`, cards 0 and 1, `127.0.0.1:8001`, config `~/tp/service-a/` |
| replica B | `loom-serve-b.service`, cards 2 and 3, `127.0.0.1:8002`, config `~/tp/service-b/` |
| router | `loom-router.service`, `~/tp/loom-router --config=~/tp/router.json`, `0.0.0.0:8000`, log `~/tp/router.log` |
| models | `inkling-2-mini` (shard 0) and `inkling-2-mini-shard1` on both replicas |
| geometry | `shards: 2`, `context_capacity: 262144`, `rows: 8`, `pending_requests: 128`, `checkpoint_capacity: 64`, `spill_ram_percent: 10`, store pools `29gib` |
| sources | `deploy/gfx1201/`, installed by `bash deploy/gfx1201/install.sh` |
| binaries | `~/tp/loom-serve`, `~/tp/loom-router`, built from hrx-system `tp/r9700-merged` |
| persistence | all three enabled at boot, `Linger=yes` |

`tp/r9700-merged` (pushed to the fork as a branch) is the fork's
`loom-serve-spill-io-off-owner` (the top of the PR stack, which carries every PR
from "Qualify system-scope atomics" up) with `loom-router`,
`loom-serve-tool-args-object`, `loom-serve-fork-slot-docs`,
`loomc-static-analysis-tool`, `loom-serve-tool-call-type-default` and
`loom-serve-tool-name-from-call-id` merged in. The last two conflict in `chat.c`
and `tool_policy_test.py`; the merge keeps both sides.

The spill RAM budget is 10 percent rather than the W7900's 35 because this host
is a container capped at 64 GiB. The percentage applies to each shard, so a
replica parks up to 20 percent (12.8 GiB) in RAM and the two replicas up to 40
percent; at 35 percent the four shards could ask for 140 percent of the memory
that exhausted the container once already.

The single-pair `loom-serve.service` this host used before is **disabled**; do
not start it alongside the replicas — it competes for port 8000 and the cards.

## On and off

```bash
ssh nexus@10.10.12.41
export XDG_RUNTIME_DIR=/run/user/1001

systemctl --user start loom-serve-a loom-serve-b loom-router     # on
systemctl --user stop  loom-router loom-serve-a loom-serve-b     # off
systemctl --user is-active loom-serve-a loom-serve-b loom-router
curl -s http://10.10.12.41:8000/router/status
tail -f ~/tp/service-a/loom-serve.log ~/tp/service-b/loom-serve.log ~/tp/router.log
```

Stop the router first and start it last, so clients see one clean gap instead
of a router forwarding to a replica that is going away.

Boot behaviour: `enable` to start at boot, `disable` to stop that. All three are
currently **enabled**.

Rebuild after pulling program changes: `bash harness/rebuild.sh` installs
`program/` and the package files into `~/tp/pkg-tp`, then restart the replicas.

## Is it actually serving?

Registration proves nothing — the Loom program parses **lazily at the first
request**. Readiness, then one real request:

```bash
curl -s http://10.10.12.41:8000/router/status  # both replicas healthy, models ready
curl -s http://127.0.0.1:8001/v1/models        # on the host: expect inkling-2-mini AND inkling-2-mini-shard1

curl -s http://10.10.12.41:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 times 23? Reply with only the number."}],"max_tokens":200,"temperature":0}'
```

The answer must be `391`. Both shard models listed means both shards registered;
a correct answer means the exchange ran. Send one request to each replica
(`:8001`, `:8002` on the host) after a start — a cold replica compiles its
program on the first request.

Reasoning arrives in `reasoning_content`, separate from `content`. The model
thinks by **default at `high`** (`llm_config.json`: `thinking: always`,
`reasoning_effort_default: high`), so a small `max_tokens` can be consumed
entirely by reasoning and return empty `content`. Pass `reasoning_effort` —
`none`, `minimal`, `low`, `medium`, `high`, `xhigh` — or raise `max_tokens`.

## Four things that will bite

**It cannot run at the same time as vLLM.** vLLM takes all four cards at
~24.7 GiB each, leaving ~7.9 GiB against the ~12.3 GiB per card this needs. They
are mutually exclusive. vLLM is currently stopped **and disabled** so a reboot
does not let it retake the GPUs first. To go back:

```bash
systemctl --user disable --now loom-serve
systemctl --user enable  --now vllm-server vllm-monitor
```

**`systemctl --user` must run as `nexus`.** `.41` is the LXD container
`UWB-NX01-LLM-CT` on host `10.10.12.38`, and `lxc exec` lands as **root**, which
cannot reach nexus's user bus — it fails with *"Failed to connect to user scope
bus… Operation not permitted."* Wrap it:

```bash
ssh nexus@10.10.12.38
lxc exec UWB-NX01-LLM-CT -- su - nexus -c \
  'export XDG_RUNTIME_DIR=/run/user/1001; systemctl --user restart loom-serve'
```

**When SSH to `.41` hangs, the container is out of memory.** TCP on port 22
accepts but `sshd` never sends a banner, and `lxc exec … /bin/true` times out
too. `lxc info` showing memory pinned at its 64 GiB cap confirms it. Recover from
the LXD host — never by touching GPU drivers:

```bash
ssh nexus@10.10.12.38 'lxc restart UWB-NX01-LLM-CT'
```

Concurrent builds plus more than one two-card server in that container is what
exhausts it.

**`context_capacity` must be divisible by 64.** `prepare.loom:486-497` refuses
anything else outright — *"inkling requires pooled packed epochs without MTP,
context divisible by 64…"*. So 262,100 fails and 262,144 is the nearest valid
value.

## Changing geometry

Edit `deploy/gfx1201/deploy-s0.json` and `-s1.json` in the repo —
`definition.rows` for streams per replica, `definition.context_capacity` for
context (divisible by 64) — commit, pull on the host, rerun
`bash deploy/gfx1201/install.sh`, and restart the replicas. `install.sh` rewrites
`~/tp/service-a/` and `~/tp/service-b/` from those documents, so hand edits
there are overwritten. Context and rows both cost VRAM (~16 KiB per position per
card measured), and the store pools are capped at 29 GiB per card.

The units' flags are the real ones: `--devices=`, repeated `--model=` (not
`--deploy=`), and `--listen=host:port` (not `--port=`). The replicas bind
`127.0.0.1` and only the router listens on the network.

## W7900 host (gfx1100, 10.6.132.151)

Ubuntu 26.10 on host `shark-mkm-x`, four Radeon Pro W7900 cards of 48 GiB each,
user `gloveles`. The service is two dual-card replicas, each a `systemd --user`
`loom-serve` process running the two-card tensor-parallel program on one pair of
cards, behind a router.

| | |
|---|---|
| replica A | `loom-serve-a.service`, cards 0 and 3, `127.0.0.1:8001`, config `~/tp/service-a/` |
| replica B | `loom-serve-b.service`, cards 1 and 2, `127.0.0.1:8002`, config `~/tp/service-b/` |
| router | `loom-router.service`, `~/tp/loom-router --config=~/tp/router.json`, `0.0.0.0:8000`, log `~/tp/router.log` |
| models | `inkling-2-mini` (shard 0) and `inkling-2-mini-shard1` on both replicas; clients name `inkling-2-mini` |
| geometry | `shards: 2`, `context_capacity: 262144`, `rows: 8`, `pending_requests: 128`, `checkpoint_capacity: 64`, `spill_ram_percent: 35`, store pools `44gib` |
| sources | `deploy/gfx1100/` |

`bash deploy/gfx1100/install.sh` substitutes `%h` in the JSON documents (the units
expand it themselves), creates `~/tp/service-a` and `~/tp/service-b`, installs the
three units and reloads systemd. It enables and starts nothing. The router unit
expects this repository at `~/inkling-loom-serve-2gpu`.

### On and off

```bash
systemctl --user start loom-serve-a loom-serve-b loom-router
systemctl --user stop  loom-router loom-serve-a loom-serve-b
systemctl --user is-active loom-serve-a loom-serve-b loom-router
curl -s http://10.6.132.151:8000/router/status
tail -f ~/tp/service-a/loom-serve.log ~/tp/service-b/loom-serve.log
```

Both replicas and the router are enabled at boot (`systemctl --user enable
loom-serve-a loom-serve-b loom-router`; linger is on for `gloveles`). The replica units restart
on failure at most three times in fifteen minutes, one minute apart. Benchmarks
on cards 0 and 3 take `~/gpu-pair03.lock`, stop `loom-router loom-serve-a`, and
start them again when done.

Both replicas are enabled. Card 1 (`03:00.0`) left the bus twice on 2026-12-03,
once with no load, and card 2 (`c3:00.0`) once reported uncorrectable VRAM ECC
errors, so replica B is the one most likely to drop; the router sets an
unreachable replica aside and the unit restarts it. The host boots with
`amdgpu.runpm=0` because card 3 once failed to resume from runtime power-down.

Parked conversations stay in host memory up to 35% of the host's 498 GiB per
replica (`spill_ram_percent: 35`), and older ones go to `~/tp/service-<replica>/spill`
oldest first. A full-length checkpoint is about 8.3 GiB across the two shards.
Spilling a two-card checkpoint needs a loom-serve with the hrx-system change
"Keep spill file I/O off the serialized owner of a ring"; earlier builds
page-fault the device when they wake one from disk.

### The router

`loom-router` is the hrx-system tool next to `loom-serve`
(`loom/src/loom/tools/loom-router`, built into `~/tp/loom-router`). Its only flag
is `--config`; `deploy/gfx1100/router.json`, installed as `~/tp/router.json`,
lists the two replicas and the models each serves.

It probes each replica's `/v1/status` every second and places by what the
replica reports (queued, active and held requests, model readiness), divided by
the instance `weight`. A new conversation goes to the least loaded replica that
serves its model; a returning one goes back to the replica that served it unless
that replica is busier than the other by more than `max_skew` and the
conversation is shorter than `reprefill_tokens`. Requests naming `X-Loom-Session`
or `X-Loom-Checkpoint`, and checkpoint controls, go only to the replica that holds
them. A refusal (429, 503) falls through to the next replica; a failure or an
unreachable replica is set aside for `cooloff_ms`. `/router/status` reports each
instance's probe, load and counters. The router takes one request per client
connection.

### Requests

Requests must name the model `inkling-2-mini`; the exchange runs across both shards of the
replica from there.

```bash
curl -s http://10.6.132.151:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 times 23? Reply with only the number."}],"max_tokens":60,"temperature":0}'
```

A cold replica compiles its program on the first request and holds the requests
that arrive meanwhile; `--held_requests=128` in the unit sets how many it holds
before answering 429. Send one request to each replica after starting it.

### Ring pools must be fixed and uncached

The ring pools in `devices.json` set `"pool_backing": "fixed"` and no
`memory_bytes`. gfx11 has no L2 write-back for a system-scope release, so the
partials the ring publishes must live in uncached memory for the peer card to
see them. The elastic ring pools with `memory_bytes` of `64mib` in
`deploy/devices-twopool.json` do not work on gfx11.

Each ring pool also sets `"uncached": true`, which asks for uncached native
memory. The configuration parser rejects `uncached` together with elastic
backing or `memory_bytes`, naming the pool. Builds from before commit 6709fe830b
(hrx-system `tp/merged-all`) chose uncached memory by a pool name beginning
`ring` and do not know this key. With this build a pool named `ring` without the
key is cached; on the W7900 host that configuration returned wrong text that
varied from run to run, and the same pools with `"uncached": true` answered 391
five times in a row.

### Chat markers and K/V reuse

The upstream tokenizer marks the chat marker tokens special, and the server hides
special tokens when it decodes, so the Loom chat program never sees
`<|content_thinking|>` and the other markers. Reasoning then arrives inside
`content`, no completion is reusable, and the session cache, prefix cache and
checkpoints do nothing: every request reported `cached_tokens` 0. The deployment
definition key `nonspecial_tokens` lists the tokens to decode anyway; the gfx1100
shard documents carry the twelve in `chat.nonspecial_tokens` of
`package/llm_config.json`. The end-of-sequence tokens stay hidden.

### Spilling parked K/V to disk

`spill_directory`, `spill_ram_percent` (default 25, of host MemTotal) and
`spill_ram_bytes` in the deployment definition keep parked checkpoint K/V in host
RAM up to the budget and write the oldest-parked snapshots to files in the
directory past it. `checkpoint_capacity` sets how many checkpoints can be pinned.

Measured on one card of the W7900 host, 32 streams of 1000 to 12000 tokens, each
planted under `X-Loom-Session`, pinned with `POST /v1/checkpoints/NAME`, parked
with `.../suspend` and resumed with `X-Loom-Checkpoint`: with every park written to
disk (10.9 GB in 32 files) all 32 streams recalled their own planted number and
164885 of 165461 prompt tokens came back cached; with a 4 GB RAM budget 21 of 32
snapshots were on disk and the results were the same. A resumed request must
resend the assistant turn with its `reasoning_content`, and checkpoint calls need
the `X-Loom-Model` header and a retry on 503 `model control queue is full`.

One truncated spill file failed exactly one resume (15 of 16 succeeded) and every
checkpoint could still be released.

On a two-card pair, checkpoints work with a loom-serve that carries the ring
checkpoint change ("Apply checkpoint controls and resumes across every shard
of a ring", in `tp/r9700-merged`). Measured
through the router on the R9700 host: a second session turn came back with 1997
of 2014 prompt tokens cached and recalled the planted number; a pin returned 201,
suspend returned 200 with 416612352 bytes parked in host RAM, a resume in a new
session came back with 2202 of 2220 cached and the right answer, and release
returned 200. Checkpoint `POST`s take an empty body; `{}` is refused with 400.
Past the RAM budget a pair spills to disk: 30 checkpoints of 4234 to 12151
prompt tokens pinned and suspended on replica A held host memory flat at about
12.8 GiB above idle from the 25th on, with 16 files (3.89 GiB) in the spill
directory; all 30 resumed with their own planted number and all but 17 prompt
tokens each cached, and releasing them emptied the directory. Older builds
refuse a pair resume with `checkpoint is not pinned`.

Idle histories are not parked on a pair. The pressure-driven parking in
"Park idle detached histories by size and wake or recompute by cost" refuses
its keys on a tensor-parallel ring and never parks a ring shard; under
admission pressure a pair releases idle histories, which are recomputed if
their conversation returns. Only explicitly pinned and suspended checkpoints
reach RAM and disk.

### Mutual exclusion

`loom-serve` and the vLLM stack cannot run at the same time; stop one before
starting the other, as on the R9700 host.
