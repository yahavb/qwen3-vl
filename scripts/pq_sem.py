"""What the semaphore waits at given NKI source lines overlap: for every EVENT_SEMAPHORE instruction whose source
location contains one of PQS_LINES (comma list, e.g. "output_projection_tkg.py:1494,attention_tkg.py:2380"), the
share of its wait spent while a collective ran (CcOp), while other engines were busy, and while nothing else ran.
Also prints the Instruction columns that look like semaphore / queue fields, and one sample row.
Usage: pq_sem.py <parquet dir>"""
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
df = pq.read_table(files["Instruction"]).to_pandas()
cols = [c for c in df.columns if any(k in c.lower() for k in ("sem", "queue", "engine", "wait", "event"))]
print("PQS columns", cols)
want = [w for w in os.environ.get("PQS_LINES", "").split(",") if w]
src = df["nki_source_location"].fillna("").astype(str)
cc = []
if "CcOp" in files:
    c = pq.read_table(files["CcOp"]).to_pandas()
    s = next((k for k in ("start_ts", "start_timestamp", "timestamp") if k in c.columns), None)
    e = next((k for k in ("end_ts", "end_timestamp") if k in c.columns), None)
    if s and e:
        cc = list(zip(c[s].astype(np.int64), c[e].astype(np.int64)))
eng = next((k for k in ("engine", "engine_name", "queue_name") if k in df.columns), None)
n_exec = max(1, df["execution_index"].nunique())


def overlap(a, b, ivs):
    return sum(max(0, min(b, e) - max(a, s)) for s, e in ivs)


for w in want:
    sem = df[src.str.contains(w, regex=False) & (df["opcode"].astype(str) == "EVENT_SEMAPHORE")]
    if not len(sem):
        print(f"PQS {w}: no EVENT_SEMAPHORE rows")
        continue
    print(f"PQS {w}: {len(sem) // n_exec} waits per execution, sample:\n{sem[cols + ['start_ts', 'end_ts']].head(2).to_string()}")
    tot = in_cc = other = 0
    for row in sem.itertuples():
        a, b = int(row.start_ts), int(row.end_ts)
        tot += b - a
        in_cc += overlap(a, b, cc)
        g = df[(df["execution_index"] == row.execution_index) & (df["end_ts"] > a) & (df["start_ts"] < b)
               & (df["opcode"].astype(str) != "EVENT_SEMAPHORE")]
        if eng:
            g = g[g[eng] != getattr(row, eng)]
        ivs = sorted(zip(g["start_ts"].astype(np.int64), g["end_ts"].astype(np.int64)))
        merged = []
        for s, e in ivs:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        other += overlap(a, b, merged)
    tot = max(tot, 1)
    print(f"PQS {w}: wait {tot / 1e6 / n_exec:.3f} ms/exec; during a collective {100 * in_cc / tot:.0f}%, "
          f"other engines busy {100 * other / tot:.0f}%")
    if eng:
        g = sem.groupby(eng)["duration_ns"].sum() / 1e6 / n_exec
        print("PQS", w, "per engine ms:", g.round(3).to_dict())
