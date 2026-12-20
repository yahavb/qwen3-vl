"""Which DMA transfers are in flight while a semaphore wait at one source line runs (NEFF + NTFF parquet export).

For each EVENT_SEMAPHORE at PQC_LINE (e.g. attention_tkg.py:2380) in the first execution on one physical core, sums
the DMA transfer time (DmaPacketAggregated) overlapping the wait, grouped by queue type/name prefix and by variable
name, and prints the top groups as us a wait. Shows whether the wait shares its DMA queues with other traffic.
Usage: PQC_LINE=attention_tkg.py:2380 pq_qctx.py <parquet dir>"""
import collections
import glob
import os
import re
import sys

import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
df = pq.read_table(files["Instruction"]).to_pandas()
x0 = sorted(df["execution_index"].unique())[0]
df = df[df["execution_index"] == x0]
pc = sorted(df["pcore_idx"].unique())[0] if "pcore_idx" in df.columns else None
if pc is not None:
    df = df[df["pcore_idx"] == pc]
line = os.environ.get("PQC_LINE", "attention_tkg.py:2380")
src = df["nki_source_location"].fillna("").astype(str)
w = df[(df["opcode"].astype(str) == "EVENT_SEMAPHORE") & src.str.endswith(line)]
w = w[(w["end_ts"] - w["start_ts"]) > 1000]
dma = pq.read_table(files["DmaPacketAggregated"]).to_pandas()
if pc is not None and "pcore_idx" in dma.columns:
    dma = dma[dma["pcore_idx"] == pc]
print(f"PQC {line}: {len(w)} waits over 1 us, median {((w.end_ts - w.start_ts).median() / 1000):.1f} us")
byq, byv = collections.Counter(), collections.Counter()
for s, e in zip(w["start_ts"], w["end_ts"]):
    o = dma[(dma["end_ts"] > s) & (dma["start_ts"] < e)]
    for qn, v, a, b in zip(o["queue_name"].astype(str), o["variable"].astype(str), o["start_ts"], o["end_ts"]):
        t = (min(b, e) - max(a, s)) / 1000
        byq[re.sub(r"\d+$", "", qn.split("-")[0])] += t
        byv[re.sub(r"_?\d+$", "", v)[:50]] += t
n = max(1, len(w))
for title, c in (("queue", byq), ("variable", byv)):
    print(f"PQC transfer time in flight during a wait, by {title} (us a wait, summed over queues):")
    for k, v in c.most_common(12):
        print(f"PQC   {k:52s} {v / n:8.2f}")
