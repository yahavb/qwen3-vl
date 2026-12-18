"""Per-invocation spans of one NKI kernel file in a profiled execution: instructions whose NKI source location contains
PQK_FILE (e.g. moe_lowc_t1.py) are split into invocations at gaps over PQK_GAP_US (default 3); prints each
invocation's span, the median span, and per source line the median offset (first start, last end) from the start of
its invocation, plus the idle gap before each invocation and what ran last before it.
Usage: PQK_FILE=moe_lowc_t1.py pq_kspan.py <parquet dir>"""
import glob
import os
import statistics
import sys

import numpy as np
import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
df = pq.read_table(files["Instruction"]).to_pandas()
want = os.environ.get("PQK_FILE", "moe_lowc")
gap = float(os.environ.get("PQK_GAP_US", "3")) * 1e3
src = df["nki_source_location"].fillna("").astype(str)
df = df.assign(src=src.str.replace(r".*/", "", regex=True))
for e in sorted(df["execution_index"].unique())[:2]:
    g = df[df["execution_index"] == e].sort_values("start_ts")
    t0 = int(g["start_ts"].min())
    k = g[g["src"].str.contains(want, regex=False)]
    if not len(k):
        print(f"PQK exec {e}: no {want} instructions")
        continue
    s = k["start_ts"].to_numpy(np.int64)
    cut = np.where(np.diff(s) > gap)[0] + 1
    groups = np.split(np.arange(len(k)), cut)
    spans, lines = [], {}
    for gi in groups:
        kk = k.iloc[gi]
        a, b = int(kk["start_ts"].min()), int(kk["end_ts"].max())
        spans.append((a, b))
        for ln, r in kk.groupby("src"):
            lines.setdefault(ln, []).append(((r["start_ts"].min() - a) / 1e3, (r["end_ts"].max() - a) / 1e3))
    dur = [(b - a) / 1e3 for a, b in spans]
    print(f"PQK exec {e}: {len(spans)} invocations of {want}; span us median {statistics.median(dur):.2f} "
          f"min {min(dur):.2f} max {max(dur):.2f}; execution {(g['end_ts'].max() - t0) / 1e3:.1f} us")
    print("PQK spans:", " ".join(f"{(a - t0) / 1e3:.1f}+{(b - a) / 1e3:.1f}" for a, b in spans[:60]))
    for ln, v in sorted(lines.items(), key=lambda kv: statistics.median(x[0] for x in kv[1])):
        print(f"PQK line {ln:40s} first {statistics.median(x[0] for x in v):7.2f} last {statistics.median(x[1] for x in v):7.2f}")
    # what precedes each invocation: the last non-kernel instruction end before it
    other = g[~g["src"].str.contains(want, regex=False) & (g["opcode"].astype(str) != "EVENT_SEMAPHORE")]
    oe = other["end_ts"].to_numpy(np.int64)
    osrc = other["src"].to_numpy()
    prev = []
    for a, b in spans:
        i = np.searchsorted(np.sort(oe), a) - 1
        idx = np.argsort(oe)
        if i >= 0:
            prev.append(((a - np.sort(oe)[i]) / 1e3, osrc[idx[i]]))
    if prev:
        print(f"PQK idle before an invocation: median {statistics.median(p[0] for p in prev):.2f} us; "
              f"previous source e.g. {prev[len(prev) // 2][1]}")
