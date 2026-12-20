"""Rank skew of the 13-row decode experts and all-reduces from per-rank parquet exports (one dir per rank).

For each rank dir: the first execution's moe_lowc invocations (instructions whose NKI source contains PQS_FILE, default
moe_lowc, split at gaps over 3 us) and its all-reduces (CcOp rows, ALLREDUCE). Per layer index i: the expert span on
each rank, the slowest minus the median; per all-reduce index j: each rank's CcOp duration (trigger to end), and the
longest minus the shortest. A rank that reaches an all-reduce last waits least, so the spread of the durations over
ranks is the entry skew. Usage: pq_rankskew.py <rank dir> [<rank dir> ...]"""
import glob
import os
import statistics
import sys

import numpy as np
import pyarrow.parquet as pq

want = os.environ.get("PQS_FILE", "moe_lowc")
gap = 3000
spans, ars = {}, {}
for d in sys.argv[1:]:
    files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
    if "Instruction" not in files:
        continue
    df = pq.read_table(files["Instruction"], columns=["execution_index", "start_ts", "duration_ns",
                                                       "nki_source_location"]).to_pandas()
    if "pcore_idx" in pq.read_schema(files["Instruction"]).names:
        pc = pq.read_table(files["Instruction"], columns=["pcore_idx"]).to_pandas()["pcore_idx"]
        df = df[pc.to_numpy() == pc.min()]
    x0 = sorted(df["execution_index"].unique())[0]
    g = df[df["execution_index"] == x0].sort_values("start_ts")
    k = g[g["nki_source_location"].fillna("").astype(str).str.contains(want, regex=False)]
    s = k["start_ts"].to_numpy(np.int64)
    e = s + k["duration_ns"].to_numpy(np.int64)
    cut = np.where(np.diff(s) > gap)[0] + 1
    spans[d] = [(int(e[i].max() - s[i].min())) / 1000 for i in np.split(np.arange(len(k)), cut)]
    if "CcOp" in files:
        c = pq.read_table(files["CcOp"]).to_pandas()
        c = c[c["operation"].astype(str).str.upper().str.contains("ALLREDUCE")].sort_values("start_ts")
        lo, hi = g["start_ts"].min(), g["start_ts"].max() + g["duration_ns"].max()
        c = c[(c["start_ts"] >= lo) & (c["start_ts"] <= hi)]
        ars[d] = (c["duration_ns"].to_numpy() / 1000).tolist()
    print(f"PQS rank {os.path.basename(d.rstrip('/'))}: {len(spans[d])} expert spans (median "
          f"{statistics.median(spans[d]):.1f} us), {len(ars.get(d, []))} all-reduces (median "
          f"{statistics.median(ars[d]) if ars.get(d) else 0:.1f} us)", flush=True)
R = [d for d in spans if spans[d]]
n = min(len(spans[d]) for d in R)
lay = []
for i in range(n):
    v = [spans[d][i] for d in R]
    lay.append(max(v) - statistics.median(v))
print(f"PQS ranks {len(R)}, layers {n}: expert slowest minus median per layer: median {statistics.median(lay):.2f} us, "
      f"p90 {np.percentile(lay, 90):.2f}, sum {sum(lay):.1f} us", flush=True)
slow = [max(R, key=lambda d: spans[d][i]) for i in range(n)]
print("PQS slowest rank counts", {os.path.basename(k.rstrip('/')): slow.count(k) for k in set(slow)}, flush=True)
A = [d for d in R if ars.get(d)]
if A:
    m = min(len(ars[d]) for d in A)
    sk = [max(ars[d][j] for d in A) - min(ars[d][j] for d in A) for j in range(m)]
    print(f"PQS all-reduces {m}: duration longest minus shortest over ranks: median {statistics.median(sk):.2f} us, "
          f"p90 {np.percentile(sk, 90):.2f}, sum {sum(sk):.1f} us; shortest-duration (last to arrive) rank counts "
          f"{ {os.path.basename(k.rstrip('/')): c for k, c in zip(*np.unique([min(A, key=lambda d: ars[d][j]) for j in range(m)], return_counts=True))} }",
          flush=True)
    for d in A:
        print(f"PQS rank {os.path.basename(d.rstrip('/'))} all-reduce median {statistics.median(ars[d][:m]):.2f} us, "
              f"min {min(ars[d][:m]):.2f}", flush=True)
