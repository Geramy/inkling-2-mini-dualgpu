#!/usr/bin/env python3
import json, sys

d, pkg, gpus = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
n = len(gpus)
devs = {f"gpu{i}": {"uri": f"amdgpu://{g}"} for i, g in enumerate(gpus)}
pools = {}
for i in range(n):
    pools[f"store.{i}"] = {"devices": [f"gpu{i}"], "placement": {"device": f"gpu{i}"},
                           "memory_bytes": "38gib"}
if n > 1:
    for i in range(n):
        pools[f"ring.{i}"] = {"devices": [f"gpu{j}" for j in range(n)],
                              "placement": {"device": f"gpu{i}"},
                              "pool_backing": "fixed"}
json.dump({"devices": devs, "pools": pools}, open(f"{d}/devices.json", "w"), indent=2)
for i in range(n):
    doc = {"name": f"bench{i}", "device": f"gpu{i}", "pool": f"store.{i}",
           "model": {"path": f"{pkg}/model.json", "preset": "chat-r9700"},
           "definition": {"kind": "text", "context_capacity": 32768, "rows": 8}}
    if n > 1:
        doc.update({"ring_pool": f"ring.{i}", "shards": n, "shard": i})
    json.dump(doc, open(f"{d}/deploy-s{i}.json", "w"), indent=2)
