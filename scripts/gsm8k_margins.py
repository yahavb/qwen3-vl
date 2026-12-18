"""Compare two GSM8K runs made with gsm8k_openai.py --margins: for each question whose answer differs, the first output
position where the token ids diverge and each run's top-1 minus top-2 logprob there (a knife-edge change has a small
margin in both runs, and the other run's token as its runner-up).

    python scripts/gsm8k_margins.py run_a.log run_b.log [--knife 0.5]
"""
import argparse
import base64
import gzip
import json
import re

p = argparse.ArgumentParser()
p.add_argument("a")
p.add_argument("b")
p.add_argument("--knife", type=float, default=0.5, help="a divergence with both margins below this is knife-edge")
args = p.parse_args()


def load(path):
    text = open(path, errors="replace").read()
    preds = json.loads(re.search(r"GSM8K_PREDS (\[.*?\])", text).group(1))
    chunks = dict((int(k), v) for k, v in re.findall(r"^MARGINS (\d+) (\S+)$", text, re.M))
    blob = "".join(chunks[k] for k in sorted(chunks))
    return preds, json.loads(gzip.decompress(base64.b64decode(blob)))


pa, ma = load(args.a)
pb, mb = load(args.b)
diff = [i for i, (x, y) in enumerate(zip(pa, pb)) if x != y]
seq_diff = sum(ma[i]["ids"] != mb[i]["ids"] for i in range(len(ma)))
knife = 0
for i in diff:
    a, b = ma[i], mb[i]
    j = next((k for k, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), min(len(a["ids"]), len(b["ids"])))
    ga = a["gap"][j] if j < len(a["gap"]) else None
    gb = b["gap"][j] if j < len(b["gap"]) else None
    swap = j < len(a["ids"]) and j < len(b["ids"]) and a["alt"][j] == b["ids"][j] and b["alt"][j] == a["ids"][j]
    edge = ga is not None and gb is not None and ga < args.knife and gb < args.knife
    knife += edge
    print(f"DIVERGENCE q{i}: answer {pa[i]} vs {pb[i]}, first token {j}, margin {ga} vs {gb}, "
          f"runner-up swap {swap}{', knife-edge' if edge else ''}")
print(f"MARGINS SUMMARY: {len(diff)} answers differ ({knife} knife-edge below {args.knife}); "
      f"{seq_diff} of {len(ma)} outputs differ anywhere")
