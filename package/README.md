# Package files outside `program/`

`program/` holds the Loom program. These are the rest of the served package —
hand-edited as part of the tensor-parallel work and, until now, present only on
the serving host.

| file | why it is here |
|---|---|
| `weights.loom` | declares each parameter's residency. Independently derives the output head's row slice and calls `@declare_contiguous`, and the runtime requires that capture to cover the reflected parameter exactly — so head residency cannot be changed without editing this. |
| `model.json` | the manifest. `loom-serve` reads it first; weights origin, presets, variants. |
| `llm_config.json` | model geometry the program reads through config. |
| `model.json.lock` | companion lock to the manifest. |

`tokenizer.json` is deliberately **not** here: 12 MB of upstream data rather than
our work. It lives on the host and comes from the checkpoint.

`rebuild.sh` installs `program/` only. Installing these too is open work — see
the bead on the incomplete source of record.
