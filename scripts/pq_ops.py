"""Instruction-level attribution of one NEFF + NTFF pair from neuron-explorer's parquet tables: per engine, the
heaviest operations by summed instruction time, named by HLO op, NKI source line and BIR source location.
Usage: pq_ops.py <parquet dir>"""
import glob
import sys

import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
print("PQ tables:", sorted(files))
if "Instruction" not in files:
    sys.exit("PQ no Instruction table")
t = pq.read_table(files["Instruction"])
print("PQ Instruction rows", t.num_rows, "columns", t.column_names)
df = t.to_pandas()
dur = next((c for c in ("duration", "duration_ns", "elapsed", "latency") if c in df.columns), None)
if dur is None and {"timestamp", "end_timestamp"} <= set(df.columns):
    df["duration"] = df["end_timestamp"] - df["timestamp"]; dur = "duration"
eng = next((c for c in ("engine", "engine_name", "queue", "opcode_engine") if c in df.columns), None)
keys = [c for c in ("hlo_name", "nki_source_location", "bir_debug_info_source_location", "opcode") if c in df.columns]
print("PQ using duration", dur, "engine", eng, "keys", keys)
total = df[dur].sum()
for e, g in (df.groupby(eng) if eng else [("all", df)]):
    print(f"PQ engine {e}: {len(g)} instructions, {100 * g[dur].sum() / total:.1f}% of instruction time")
    for k in keys:
        top = g.groupby(k)[dur].sum().sort_values(ascending=False).head(6)
        for name, v in top.items():
            print(f"    {k}: {100 * v / total:5.1f}%  {str(name)[:150]}")
