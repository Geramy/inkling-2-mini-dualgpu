"""Installs the package's new provider sources and registers them in model.json."""
import json
import shutil

PROVIDERS = (
    ("/root/tp/weight_slice.loom", "program/kernel/weight_slice.loom"),
    ("/root/tp/peer_sync.loom", "program/kernel/peer_sync.loom"),
)

for source, path in PROVIDERS:
    shutil.copy(source, "/root/tp/pkg-tp/" + path)

manifest = "/root/tp/pkg-tp/model.json"
document = json.load(open(manifest))
libraries = document["programs"]["source"]["libraries"]
added = []
for _, path in PROVIDERS:
    if not any(entry.get("path") == path for entry in libraries):
        libraries.append({"path": path, "origin": "@document/" + path})
        added.append(path)
if added:
    json.dump(document, open(manifest, "w"), indent=2)
print("providers installed; model.json additions: %s" % (added or "none, already present"))
