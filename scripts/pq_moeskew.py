"""Per-layer expert-kernel spans of one rank's prefill execution, for a cross-rank skew estimate: instructions whose NKI
source is the hybrid MoE kernel (PQM_FILES, default bwmm_shard_on_I.py,moe_cte_utils.py) split into invocations at gaps
over PQM_GAP_US (default 40). Prints each invocation's span and the gap after it to the next instruction of any other
source (the exposed collective and wait that follows the experts). Combine several ranks' lines offline.
Usage: PQM_RANK=<label> pq_moeskew.py <parquet dir>"""
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
df = pq.read_table(files["Instruction"]).to_pandas()
want = [w for w in os.environ.get("PQM_FILES", "bwmm_shard_on_I.py,moe_cte_utils.py").split(",") if w]
gap = float(os.environ.get("PQM_GAP_US", "40")) * 1e3
label = os.environ.get("PQM_RANK", "?")
src = df["nki_source_location"].fillna("").astype(str).str.replace(r".*/", "", regex=True)
df = df.assign(src=src)
for e in sorted(df["execution_index"].unique()):
    g = df[df["execution_index"] == e].sort_values("start_ts")
    t0, t1 = int(g["start_ts"].min()), int(g["end_ts"].max())
    if (t1 - t0) < 10e6:
        continue  # a decode or barrier execution
    mine = g["src"].apply(lambda s: any(w in s for w in want)).to_numpy()
    st = g["start_ts"].astype(np.int64).to_numpy()
    en = g["end_ts"].astype(np.int64).to_numpy()
    ks, ke = st[mine], en[mine]
    if not len(ks):
        continue
    order = np.argsort(ks)
    ks, ke = ks[order], np.maximum.accumulate(ke[order])
    spans, cur_s, cur_e = [], ks[0], ke[0]
    for s, e2 in zip(ks[1:], ke[1:]):
        if s - cur_e > gap:
            spans.append((cur_s, cur_e))
            cur_s = s
        cur_e = max(cur_e, e2)
    spans.append((cur_s, cur_e))
    other_st = np.sort(st[~mine])
    after = []
    for s, e2 in spans:
        i = np.searchsorted(other_st, e2)
        after.append((other_st[i] - e2) / 1e3 if i < len(other_st) else float("nan"))
    print(f"PQM rank {label} exec {e} wall {(t1 - t0) / 1e6:.3f} ms layers {len(spans)} "
          f"expert sum {sum(b - a for a, b in spans) / 1e6:.3f} ms")
    print(f"PQM rank {label} exec {e} spans_us " + ",".join(f"{(b - a) / 1e3:.1f}" for a, b in spans))
    print(f"PQM rank {label} exec {e} after_us " + ",".join(f"{x:.1f}" for x in after))
