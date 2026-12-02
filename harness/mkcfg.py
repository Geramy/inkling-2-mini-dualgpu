#!/usr/bin/env python3
import json
import os
import sys

out, pkg, gpus = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
n = len(gpus)
rows = int(os.environ.get("ROWS", "8"))
context = int(os.environ.get("CTX", "32768"))
store = os.environ.get("STORE_BYTES", "38gib")

definition = {"kind": "text", "context_capacity": context, "rows": rows}
if os.environ.get("PENDING"):
    definition["pending_requests"] = int(os.environ["PENDING"])
if os.environ.get("DEFEXTRA"):
    definition.update(json.loads(os.environ["DEFEXTRA"]))
if os.environ.get("NONSPECIAL"):
    with open(f"{pkg}/llm_config.json") as handle:
        definition["nonspecial_tokens"] = json.load(handle)["chat"]["nonspecial_tokens"]

devices = {f"gpu{i}": {"uri": f"amdgpu://{g}"} for i, g in enumerate(gpus)}
pools = {}
for i in range(n):
    pools[f"store.{i}"] = {"devices": [f"gpu{i}"], "placement": {"device": f"gpu{i}"},
                           "memory_bytes": store}
if n > 1:
    for i in range(n):
        pools[f"ring.{i}"] = {"devices": [f"gpu{j}" for j in range(n)],
                              "placement": {"device": f"gpu{i}"},
                              "pool_backing": "fixed", "uncached": True}
with open(f"{out}/devices.json", "w") as handle:
    json.dump({"devices": devices, "pools": pools}, handle, indent=2)
for i in range(n):
    document = {"name": f"bench{i}", "device": f"gpu{i}", "pool": f"store.{i}",
                "model": {"path": f"{pkg}/model.json", "preset": "chat-r9700"},
                "definition": definition}
    if n > 1:
        document.update({"ring_pool": f"ring.{i}", "shards": n, "shard": i})
    with open(f"{out}/deploy-s{i}.json", "w") as handle:
        json.dump(document, handle, indent=2)
