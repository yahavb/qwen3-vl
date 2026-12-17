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

# device executions by program: the NEFF named in each nc_exec_running event's attributes
import json

for f in files:
    if not f.endswith("SystemProfileEvents.parquet"):
        continue
    df = pq.read_table(f).to_pandas()
    ex = df[df["name"] == "nc_exec_running"].copy()
    attrs = ex["extra_attributes_json"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
    print("SYSTRACE exec attribute keys:", sorted({k for a in attrs.head(50) for k in a}))
    key = next((k for k in ("neff_name", "model_name", "nc_model_name", "neff", "model_id", "nrt_model_id")
                if any(k in a for a in attrs.head(50))), None)
    if key is None:
        print("SYSTRACE exec sample attributes:", attrs.head(3).tolist())
        continue
    ex["program"] = attrs.map(lambda a: str(a.get(key)))
    g = ex.groupby("program")["duration_ns"].agg(["count", "median", "min", "max", "sum"]).sort_values("sum", ascending=False)
    print(f"SYSTRACE device executions by {key} (ms):")
    for k, r in g.iterrows():
        print(f"  {k[:60]:60s} n={int(r['count']):5d} median={r['median'] / 1e6:8.3f} min={r['min'] / 1e6:8.3f} "
              f"max={r['max'] / 1e6:8.3f} total={r['sum'] / 1e6:9.1f}")

# collectives inside each program's executions: cc_running events that fall in an nc_exec_running window on the same
# NeuronCore (nc_idx, pcore_idx), summed per execution, then the median per program
import numpy as np

for f in files:
    if not f.endswith("SystemProfileEvents.parquet"):
        continue
    df = pq.read_table(f).to_pandas()
    ex = df[df["name"] == "nc_exec_running"].copy()
    ex["program"] = ex["extra_attributes_json"].map(lambda s: (json.loads(s) if isinstance(s, str) and s else {}).get("model_name", "?"))
    cc_names = [n for n in df["name"].unique() if str(n).startswith("cc_")]
    print("SYSTRACE collective event kinds:", cc_names)
    for kind in cc_names:
        cc = df[df["name"] == kind]
        rows = []
        # the runtime records collectives on pcore 0 and executions on the logical core's physical cores (4, 5 at
        # LNC2): match by time on one physical core's executions
        first_pcore = ex["pcore_idx"].min()
        for (nc, pc), exg in ex[ex["pcore_idx"] == first_pcore].groupby(["nc_idx", "pcore_idx"]):
            ccg = cc[cc["nc_idx"] == nc].sort_values("start_ts")
            starts, ends, durs = ccg["start_ts"].to_numpy(), ccg["end_ts"].to_numpy(), ccg["duration_ns"].to_numpy()
            csum = np.concatenate([[0], np.cumsum(durs)])
            for _, e in exg.iterrows():
                lo, hi = np.searchsorted(starts, e["start_ts"]), np.searchsorted(starts, e["end_ts"])
                rows.append((e["program"], e["duration_ns"], hi - lo, csum[hi] - csum[lo]))
        if not rows:
            continue
        import pandas as pd
        r = pd.DataFrame(rows, columns=["program", "exec_ns", "n", "cc_ns"])
        g = r.groupby("program").median()
        print(f"SYSTRACE {kind} inside executions (median per execution):")
        for k, v in g.iterrows():
            print(f"  {k[:50]:50s} exec={v['exec_ns'] / 1e6:8.3f} ms  {kind} n={v['n']:6.0f}  time={v['cc_ns'] / 1e6:8.3f} ms "
                  f"({100 * v['cc_ns'] / v['exec_ns']:.0f}%)")

# samples, to see how collectives line up with executions (cores, clocks)
for f in files:
    if not f.endswith("SystemProfileEvents.parquet"):
        continue
    df = pq.read_table(f).to_pandas()
    cols = ["name", "start_ts", "end_ts", "duration_ns", "nc_idx", "pcore_idx", "worker_gid", "thread_id", "extra_attributes_json"]
    for kind in ("nc_exec_running", "cc_running", "cc_exec_barrier"):
        s = df[df["name"] == kind]
        print(f"SYSTRACE sample {kind}: n={len(s)} nc_idx={sorted(s['nc_idx'].dropna().unique().tolist())[:8]} "
              f"pcore={sorted(s['pcore_idx'].dropna().unique().tolist())[:8]} ts=[{s['start_ts'].min()}, {s['start_ts'].max()}]")
        for _, r in s.head(2).iterrows():
            print("   ", {c: (str(r[c])[:160]) for c in cols})
    ex = df[df["name"] == "nc_exec_running"]
    cc = df[df["name"] == "cc_running"]
    big = ex[ex["duration_ns"] > 40e6].head(3)
    for _, e in big.iterrows():
        inside = cc[(cc["start_ts"] >= e["start_ts"]) & (cc["start_ts"] < e["end_ts"])]
        print(f"SYSTRACE prefill exec {e['duration_ns'] / 1e6:.2f} ms on nc {e['nc_idx']}/{e['pcore_idx']}: cc_running inside "
              f"(any core) n={len(inside)} sum={inside['duration_ns'].sum() / 1e6:.2f} ms; per core "
              f"{inside.groupby(['nc_idx', 'pcore_idx'])['duration_ns'].agg(['count', 'sum']).to_dict('index')}")
