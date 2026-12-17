"""Print the scalar metrics of a neuron-explorer summary-json that say where a NEFF's time went (BENCH SUMMARY lines)."""
import json
import sys

raw = open(sys.argv[1]).read()  # view prints a banner line before the JSON
d = json.JSONDecoder().raw_decode(raw[raw.index("{"):])[0]
d = d[0] if isinstance(d, list) else d
flat = {}


def walk(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, f"{pre}{k}.")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        flat[pre[:-1]] = o


walk(d)
words = ("time", "percent", "dma", "matmul", "instruction", "hbm", "util", "bytes", "flops", "packet")
for k in sorted(k for k in flat if any(w in k.lower() for w in words))[:120]:
    print(f"BENCH SUMMARY {k} = {flat[k]}")
