# Running loom-serve as a service

Two machines are described. The first part is the 4x R9700 machine (gfx1201,
`10.10.12.41`, user `nexus`). The W7900 host (gfx1100, `10.6.132.151`, user
`gloveles`) is described in its own section at the end.

## R9700 host (gfx1201, 10.10.12.41)

Two-card tensor-parallel Inkling-2-Mini, served at `http://10.10.12.41:8000`
as a `systemd --user` unit owned by `nexus`.

| | |
|---|---|
| unit | `loom-serve.service` (`~nexus/.config/systemd/user/`) |
| endpoint | `http://10.10.12.41:8000` — models `tp0`, `tp1` |
| config | `/home/nexus/tp/service/` — `devices.json`, `deploy-s0.json`, `deploy-s1.json` |
| log | `/home/nexus/tp/service/loom-serve.log` |
| geometry | `shards: 2`, `context_capacity: 262144`, `rows: 4` |
| persistence | `enabled`, and `Linger=yes` so it survives logout and reboot |

## On and off

```bash
ssh nexus@10.10.12.41
export XDG_RUNTIME_DIR=/run/user/1001

systemctl --user start   loom-serve     # on
systemctl --user stop    loom-serve     # off
systemctl --user restart loom-serve
systemctl --user is-active loom-serve
tail -f /home/nexus/tp/service/loom-serve.log
```

Boot behaviour: `enable` to start at boot, `disable` to stop that. It is
currently **enabled**.

## Is it actually serving?

Registration proves nothing — the Loom program parses **lazily at the first
request**. Readiness, then one real request:

```bash
curl -s http://10.10.12.41:8000/v1/status      # wait for "ready"
curl -s http://10.10.12.41:8000/v1/models      # expect tp0 AND tp1

curl -s http://10.10.12.41:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tp0","messages":[{"role":"user","content":"What is 17 times 23? Reply with only the number."}],"max_tokens":60,"temperature":0}'
```

The answer must be `391`. Two models listed means both shards registered; a
correct answer means the exchange ran.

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

Edit `/home/nexus/tp/service/deploy-s0.json` and `-s1.json` — `definition.rows`
for stream count, `definition.context_capacity` for context (divisible by 64) —
then restart. Capacity measured ~16 KiB per position per card, so context and
rows both cost VRAM; at 262144 × 4 the footprint has headroom on 32,624 MiB
cards, but a large increase in either can exhaust them.

The unit's flags are the real ones: `--devices=`, repeated `--model=` (not
`--deploy=`), and `--listen=host:port` (not `--port=`). Default binding would be
`127.0.0.1:8080`, which is unreachable from the network, so it binds
`0.0.0.0:8000` explicitly.

## W7900 host (gfx1100, 10.6.132.151)

Ubuntu 26.10 on host `shark-mkm-x`, four Radeon Pro W7900 cards of 48 GiB each,
user `gloveles`. The service is a `systemd --user` unit running the same
two-card tensor-parallel program on cards 0 and 1.

| | |
|---|---|
| unit | `loom-serve.service` (`~/.config/systemd/user/`) |
| endpoint | `http://10.6.132.151:8000` -- models `tp0`, `tp1` |
| config | `~/tp/service/` -- `devices.json`, `deploy-s0.json`, `deploy-s1.json` |
| log | `~/tp/service/loom-serve.log` |
| geometry | `shards: 2`, `context_capacity: 32768` |
| sources | `deploy/gfx1100/` |

The files in `deploy/gfx1100/` use `%h` for the home directory. The unit
expands it itself; the JSON documents do not, so substitute it when installing:

```bash
mkdir -p ~/.config/systemd/user ~/tp/service
cp deploy/gfx1100/loom-serve.service ~/.config/systemd/user/
for f in devices.json deploy-s0.json deploy-s1.json; do
  sed "s#%h#$HOME#g" deploy/gfx1100/$f > ~/tp/service/$f
done
systemctl --user daemon-reload
```

### On and off

```bash
systemctl --user start   loom-serve
systemctl --user stop    loom-serve
systemctl --user restart loom-serve
systemctl --user is-active loom-serve
tail -f ~/tp/service/loom-serve.log
```

After a host reboot the user service restarts on its own and takes cards 0 and 1.

### Requests

Requests must name the model `tp0`; the exchange runs across both shards from
there.

```bash
curl -s http://10.6.132.151:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tp0","messages":[{"role":"user","content":"What is 17 times 23? Reply with only the number."}],"max_tokens":60,"temperature":0}'
```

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

Not working yet: on the two-card pair a resume is refused with `checkpoint is not
pinned`, because checkpoint calls reach one shard while the request is mirrored to
both. Use one card per process for this.

### Mutual exclusion

`loom-serve` and the vLLM stack cannot run at the same time; stop one before
starting the other, as on the R9700 host.
