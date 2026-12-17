"""The video gate: each compiled rung's tokens against the eager rung's (V3). Usage: compare_rungs.py <results dir>"""
import ast
import glob
import os
import sys


def tokens(path):
    for line in open(path, errors="replace"):
        if line.startswith("MAIN_TOKENS: "):
            return ast.literal_eval(line[len("MAIN_TOKENS: "):].strip())
    return None


runs = {os.path.basename(p)[5:-4]: tokens(p) for p in sorted(glob.glob(os.path.join(sys.argv[1], "rung_V*.txt")))}
ref = runs.get("V3")
if ref is None and len(sys.argv) > 2:  # a committed eager reference (results/video_v3_eager_tokens.txt)
    ref = tokens(sys.argv[2])
for rung, toks in runs.items():
    if toks is None:
        print(f"GATE {rung}: no tokens (rung failed)")
    elif ref is None or rung == "V3":
        print(f"GATE {rung}: reference" if rung == "V3" else f"GATE {rung}: no V3 reference")
    else:
        same = next((i for i, (a, b) in enumerate(zip(ref, toks)) if a != b), min(len(ref), len(toks)))
        print(f"GATE {rung} vs V3: first {same}/{len(ref)} tokens identical -> {'PASS' if same == len(ref) else 'DIVERGES'}")
