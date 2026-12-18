"""Timeline of one execution of a NEFF + NTFF pair (neuron-explorer parquet): every instruction in start order
(engine, opcode, start and duration in us from the execution's first instruction, NKI source line), then per NKI source
line its first start, last end, summed time and count, then the DMA tables' queues (first start, last end, bytes).
PQT_EXEC picks the execution (default: the middle one); PQT_MAX caps the instruction rows (default 600).
Usage: pq_timeline.py <parquet dir>"""
import glob
import os
import sys

import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
df = pq.read_table(files["Instruction"]).to_pandas()
eng = next(k for k in ("engine", "engine_name", "queue_name") if k in df.columns)
ex = sorted(df["execution_index"].unique())
e = int(os.environ.get("PQT_EXEC", ex[len(ex) // 2]))
g = df[df["execution_index"] == e].sort_values("start_ts")
t0, t1 = int(g["start_ts"].min()), int(g["end_ts"].max())
print(f"PQT executions {list(ex)}; execution {e}: {len(g)} instructions, {(t1 - t0) / 1e3:.2f} us")
src = g["nki_source_location"].fillna("").astype(str).str.replace(r".*/", "", regex=True).str.slice(0, 60)
g = g.assign(src=src, s=(g["start_ts"] - t0) / 1e3, du=(g["end_ts"] - g["start_ts"]) / 1e3)
for r in g.head(int(os.environ.get("PQT_MAX", "600"))).itertuples():
    print(f"PQT {r.s:8.3f} {r.du:7.3f} {str(getattr(r, eng))[:10]:10s} {str(r.opcode)[:28]:28s} {r.src}")
agg = g.groupby("src").agg(first=("s", "min"), last=("s", "max"), dur=("du", "sum"), n=("du", "size"),
                           eng=(eng, lambda v: ",".join(sorted(set(map(str, v)))))).sort_values("first")
for k, r in agg.iterrows():
    print(f"PQL {r['first']:8.3f} {r['last']:8.3f} sum {r['dur']:7.3f} n {r['n']:4d} {r['eng'][:30]:30s} {k}")
for name in ("DmaPacketAggregated", "DmaPacket", "Dma", "DmaQueue"):
    if name not in files:
        continue
    t = pq.read_table(files[name]).to_pandas()
    print(f"PQD {name} columns {list(t.columns)}")
    if "execution_index" in t.columns:
        t = t[t["execution_index"] == e]
    s = next((k for k in ("start_ts", "start_timestamp", "timestamp") if k in t.columns), None)
    en = next((k for k in ("end_ts", "end_timestamp") if k in t.columns), None)
    q = next((k for k in ("queue_name", "dma_queue", "queue", "engine", "ring") if k in t.columns), None)
    b = next((k for k in ("size", "bytes", "size_bytes", "transfer_size") if k in t.columns), None)
    if not (s and en and q):
        print(t.head(3).to_string())
        continue
    t = t[(t[en] >= t0) & (t[s] <= t1)]
    for k, r in t.groupby(q):
        nb = int(r[b].sum()) if b else -1
        print(f"PQD {name} {str(k)[:40]:40s} {(r[s].min() - t0) / 1e3:8.3f} .. {(r[en].max() - t0) / 1e3:8.3f} us"
              f" {len(r):6d} rows {nb / 1e6:8.3f} MB")
