import sys
sys.path.insert(0, "/root/loom-skills/skills/loom-benchmark/scripts")
from bench_common import stream
url, model = "http://127.0.0.1:8084", "tp"
E = "Write a 400-word essay about the history of the printing press."
stream(url, model, [{"role": "user", "content": "[warm] " + E}], 300)
r = []
for i in range(3):
    s = stream(url, model, [{"role": "user", "content": "[r%d] " % i + E}], 300)
    r.append(s["decode_tps"])
    print("  run %d: %s tokens %.2f tok/s" % (i, s["tokens"], s["decode_tps"]))
r.sort()
print("MEDIAN %.2f tok/s   (ms/token %.3f)" % (r[1], 1000.0 / r[1]))
