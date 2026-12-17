"""Per-program device time from a Neuron system trace converted to parquet (neuron-explorer view -d <session>
--output-format parquet --output-file <out> --ingest-only): prints the schema, then for the events that name a NEFF or
model, their count, median and total duration, largest total first. Usage: systrace_programs.py <parquet dir>"""
import glob
import sys

import pyarrow.parquet as pq

files = glob.glob(f"{sys.argv[1]}/**/*.parquet", recursive=True)
print("SYSTRACE files:", [f.split("/")[-1] for f in files])
for f in files:
    t = pq.read_table(f)
    print(f"SYSTRACE {f.split('/')[-1]}: {t.num_rows} rows; columns {t.column_names}")
    df = t.to_pandas()
    for c in df.columns:
        if df[c].dtype == object:
            vals = df[c].dropna().astype(str).value_counts().head(8)
            print(f"  {c}: " + "; ".join(f"{k[:60]} x{v}" for k, v in vals.items()))
    dur = next((c for c in df.columns if "duration" in c.lower()), None)
    if dur is None and {"start", "end"} <= set(df.columns):
        df["duration"] = df["end"] - df["start"]; dur = "duration"
    if dur is None and {"timestamp", "end_timestamp"} <= set(df.columns):
        df["duration"] = df["end_timestamp"] - df["timestamp"]; dur = "duration"
    keys = [c for c in df.columns if any(k in c.lower() for k in ("neff", "model_name", "nc_model", "name"))]
    for key in keys[:3]:
        if dur is None:
            break
        g = df.groupby(key)[dur].agg(["count", "median", "sum"]).sort_values("sum", ascending=False).head(25)
        print(f"SYSTRACE by {key} ({dur}):")
        for k, r in g.iterrows():
            print(f"  {str(k)[:70]:70s} n={int(r['count']):6d} median={r['median']:.1f} total={r['sum']:.1f}")
