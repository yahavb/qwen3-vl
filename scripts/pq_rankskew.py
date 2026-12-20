"""Rank skew in one decode step from per-rank parquet exports (one dir per rank, the same profiled step on each).

Per rank, the first execution's all-reduces (CcOp ALLREDUCE rows in order). Clocks are aligned across ranks by the
median offset of the all-reduce end times (an all-reduce ends together on every rank). Then:
- entry skew of all-reduce j: latest minus earliest trigger (trigger_start_ts, else start_ts) over ranks;
- compute segment j (from the end of all-reduce j to the trigger of all-reduce j+1) per rank, and the span of the
  PQS_FILE kernel (default moe_lowc) instructions inside it; per segment the slowest rank minus the median.
Usage: pq_rankskew.py <rank dir> [<rank dir> ...]"""
import glob
import os
import statistics
import sys

import numpy as np
import pyarrow.parquet as pq

want = os.environ.get("PQS_FILE", "moe_lowc")
R = {}
for d in sys.argv[1:]:
    files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
    if "Instruction" not in files or "CcOp" not in files:
        print(f"PQS {d}: no Instruction or CcOp table")
        continue
    df = pq.read_table(files["Instruction"], columns=["execution_index", "start_ts", "end_ts",
                                                       "nki_source_location"]).to_pandas()
    x0 = sorted(df["execution_index"].unique())[0]
    g = df[df["execution_index"] == x0]
    lo, hi = int(g["start_ts"].min()), int(g["end_ts"].max())
    k = g[g["nki_source_location"].fillna("").astype(str).str.replace(r".*/", "", regex=True).str.contains(want, regex=False)]
    c = pq.read_table(files["CcOp"]).to_pandas()
    c = c[(c["operation"].astype(str) == "ALLREDUCE") & (c["start_ts"] >= lo) & (c["start_ts"] <= hi)].sort_values("start_ts")
    trig = c["trigger_start_ts"].where(c["trigger_start_ts"].notna(), c["start_ts"]).to_numpy(np.int64)
    R[os.path.basename(d.rstrip("/"))] = dict(trig=trig, start=c["start_ts"].to_numpy(np.int64),
                                             end=c["end_ts"].to_numpy(np.int64),
                                             ks=k["start_ts"].to_numpy(np.int64), ke=k["end_ts"].to_numpy(np.int64))
    print(f"PQS {os.path.basename(d.rstrip('/'))}: {len(c)} all-reduces, {len(k)} {want} instructions, execution "
          f"{(hi - lo) / 1e3:.1f} us", flush=True)
names = list(R)
m = min(len(R[n]["end"]) for n in names)
ref = R[names[0]]["end"][:m]
off = {n: int(np.median(R[n]["end"][:m] - ref)) for n in names}
endsk = [max(R[n]["end"][j] - off[n] for n in names) - min(R[n]["end"][j] - off[n] for n in names) for j in range(m)]
print(f"PQS ranks {len(names)}, all-reduces {m}; after alignment, all-reduce end spread median "
      f"{np.median(endsk) / 1e3:.2f} us (alignment check)")
T = np.array([[R[n]["trig"][j] - off[n] for j in range(m)] for n in names])
sk = (T.max(0) - T.min(0)) / 1e3
last = [names[i] for i in T.argmax(0)]
print(f"PQS all-reduce entry skew (latest minus earliest trigger): median {np.median(sk):.2f} us, p90 "
      f"{np.percentile(sk, 90):.2f}, max {sk.max():.2f}, sum {sk.sum():.1f} us a step")
print("PQS last-to-arrive rank counts", {n: last.count(n) for n in sorted(set(last), key=last.count, reverse=True)})
lat = np.array([[(R[n]["end"][j] - R[n]["trig"][j]) / 1e3 for j in range(m)] for n in names])
print(f"PQS all-reduce trigger-to-end per rank, median over ranks of the median: {np.median(np.median(lat, 1)):.2f} us; "
      f"of the last-arriving rank: median {np.median(lat.min(0)):.2f} us")
seg, kern = [], []
for j in range(m - 1):
    s_ = [(R[n]["trig"][j + 1] - R[n]["end"][j]) / 1e3 for n in names]
    seg.append(max(s_) - statistics.median(s_))
    kk = []
    for n in names:
        a, b = R[n]["end"][j], R[n]["trig"][j + 1]
        i = (R[n]["ks"] >= a) & (R[n]["ks"] < b)
        if i.any():
            kk.append((R[n]["ke"][i].max() - R[n]["ks"][i].min()) / 1e3)
    if len(kk) == len(names):
        kern.append((j, statistics.median(kk), max(kk) - statistics.median(kk), names[int(np.argmax(kk))]))
seg = np.array(seg)
print(f"PQS compute segment between all-reduces, slowest rank minus median: median {np.median(seg):.2f} us, p90 "
      f"{np.percentile(seg, 90):.2f}, sum {seg.sum():.1f} us a step")
if kern:
    ex = np.array([x[2] for x in kern])
    print(f"PQS {want} span per layer ({len(kern)} segments): median {np.median([x[1] for x in kern]):.2f} us; slowest "
          f"rank minus median: median {np.median(ex):.2f} us, p90 {np.percentile(ex, 90):.2f}, sum {ex.sum():.1f} us a step")
    sl = [x[3] for x in kern]
    print("PQS slowest expert rank counts", {n: sl.count(n) for n in sorted(set(sl), key=sl.count, reverse=True)})
