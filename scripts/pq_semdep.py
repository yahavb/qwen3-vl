"""What each long semaphore wait is waiting for, from a NEFF + NTFF parquet export.

For every EVENT_SEMAPHORE of the first execution on one physical core that lasts at least PQD_MIN_US (default 2),
finds what finished just before the wait ended: the last DMA transfer to complete (DmaPacketAggregated: queue,
variable, bytes) and the last instruction to end on another engine. Aggregates by the wait's source line and prints,
per line, the total wait and the most common releasers. Also prints the Instruction table's columns.
Usage: pq_semdep.py <parquet dir>"""
import collections
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
df = pq.read_table(files["Instruction"]).to_pandas()
print("PQD instruction columns", list(df.columns))
x0 = int(os.environ.get("PQD_EXEC", sorted(df["execution_index"].unique())[0]))  # PQD_EXEC: which execution
df = df[df["execution_index"] == x0]
pc = None
if "pcore_idx" in df.columns:
    pc = sorted(df["pcore_idx"].unique())[0]
    df = df[df["pcore_idx"] == pc]
df = df.sort_values("end_ts")
df["src"] = df["nki_source_location"].fillna("").astype(str).str.split("/").str[-1]
df["op"] = df["opcode"].astype(str)
ecol = next(c for c in ("engine", "engine_name", "queue") if c in df.columns)
df["eng"] = df[ecol].astype(str)
t0, t1 = df["start_ts"].min(), df["end_ts"].max()
dma = None
if "DmaPacketAggregated" in files:
    dma = pq.read_table(files["DmaPacketAggregated"]).to_pandas()
    if pc is not None and "pcore_idx" in dma.columns:
        dma = dma[dma["pcore_idx"] == pc]
    dma = dma[(dma["end_ts"] >= t0) & (dma["start_ts"] <= t1)].sort_values("end_ts")
    dma_end = dma["end_ts"].to_numpy()
mn = float(os.environ.get("PQD_MIN_US", "2")) * 1000
sem = df[(df["op"] == "EVENT_SEMAPHORE") & ((df["end_ts"] - df["start_ts"]) >= mn)]
comp = df[(df["op"] != "EVENT_SEMAPHORE")]
cend = comp["end_ts"].to_numpy()
tot = collections.Counter()
cnt = collections.Counter()
rel_dma = collections.defaultdict(collections.Counter)
rel_ins = collections.defaultdict(collections.Counter)
for s, e, src, eng in zip(sem["start_ts"], sem["end_ts"], sem["src"], sem["eng"]):
    key = f"{eng} {src or '(no source)'}"
    tot[key] += (e - s) / 1000
    cnt[key] += 1
    if dma is not None and len(dma):
        i = np.searchsorted(dma_end, e + 200) - 1
        if i >= 0:
            r = dma.iloc[i]
            rel_dma[key][f"{r.get('queue_name', '?')} {str(r.get('variable', ''))[:40]} gap {round((e - r['end_ts']) / 1000, 1)}us"] += 1
    j = np.searchsorted(cend, e + 50) - 1
    while j >= 0 and comp.iloc[j]["eng"] == eng:
        j -= 1
    if j >= 0:
        r = comp.iloc[j]
        rel_ins[key][f"{r['eng']} {r['src'] or '(no source)'} {r['op']} gap {round((e - r['end_ts']) / 1000, 1)}us"] += 1
for key, v in tot.most_common(12):
    print(f"PQD wait {key}: {v:.1f} us in {cnt[key]}")
    for k, c in rel_dma[key].most_common(3):
        print(f"PQD    last DMA done: {k}  x{c}")
    for k, c in rel_ins[key].most_common(3):
        print(f"PQD    last other-engine instruction: {k}  x{c}")
