# Running loom-serve as a service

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
