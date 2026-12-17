"""Print one variant of the vision serving job: its own name, node, compile-cache tag and env overrides.

  python3 scripts/mkvariant.py NAME NODE_SUFFIX [KEY=VALUE ...] | kubectl --context CTX apply -f -

NODE_SUFFIX is the last octet of the node's ip-192-168-192-<n> name (kept out of the committed yaml). A KEY that the
job already sets is overridden in place; a new KEY is added after QWEN3_VL_VISION_TIMING. CACHE_TAG defaults to
the variant name, so variants compiling at the same time on one node never share a cache directory."""
import re
import sys

JOB = "qwen3-vl-30b-a3b-sglang-trn3-vision-job.yaml"
name, node, *pairs = sys.argv[1:]
env = dict(p.split("=", 1) for p in pairs)
env.setdefault("CACHE_TAG", name)
s = open(JOB).read()
s = s.replace("  name: qwen3-vl-30b-a3b-sglang-trn3-vision\n", f"  name: {name}\n", 1)
s = s.replace("        node-type: trn3-dev1",
              f"        node-type: trn3-dev1\n        kubernetes.io/hostname: ip-192-168-192-{node}.us-east-2.compute.internal")
anchor = '            - {name: QWEN3_VL_VISION_TIMING, value: "1"}'
present = {k for k in env if re.search(r"- \{name: " + re.escape(k) + r", value: ", s)}
for k, v in env.items():  # new keys first, while the anchor still reads as committed
    if k not in present:
        s = s.replace(anchor, anchor + f'\n            - {{name: {k}, value: "{v}"}}', 1)
for k in present:
    pat = re.compile(r"(            - \{name: " + re.escape(k) + r", value: )\"[^\"]*\"\}")
    s = pat.sub(lambda m: m.group(1) + f'"{env[k]}"' + "}", s, count=1)
sys.stdout.write(s)
