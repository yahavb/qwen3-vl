"""Wall-time attribution of one NEFF + NTFF pair: splits each execution into 1 us bins, charges every bin to
the kernel (NKI source file, else HLO op kind) with the most instruction time in it, to collectives when only a
collective runs, or to idle. The rows add up to the execution's wall time.
Usage: pq_wall.py <parquet dir>"""
import glob
import os
import re
import sys

import numpy as np
import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
df = pq.read_table(files["Instruction"]).to_pandas()
BIN = 1000  # ns


def label(row):
    s = row.get("nki_source_location")
    if isinstance(s, str) and s:
        return s.split("/")[-1].split(":")[0]
    h = row.get("hlo_name")
    if isinstance(h, str) and h:
        m = re.search(r"= ([\w-]+)\(", h)
        return "hlo:" + (m.group(1) if m else h.split(".")[0].lstrip("%"))
    return "op:" + str(row.get("opcode"))


df["label"] = [label(r) for r in df[["nki_source_location", "hlo_name", "opcode"]].to_dict("records")]
cc = None
if "CcOp" in files:
    c = pq.read_table(files["CcOp"]).to_pandas()
    print("PQW CcOp columns", list(c.columns)[:20], "rows", len(c))
    s = next((k for k in ("start_ts", "start_timestamp", "timestamp") if k in c.columns), None)
    e = next((k for k in ("end_ts", "end_timestamp") if k in c.columns), None)
    if s and e:
        cc = c[[s, e] + (["execution_index"] if "execution_index" in c.columns else [])].rename(
            columns={s: "s", e: "e"})
execs = sorted(df["execution_index"].unique())
print("PQW executions", execs)
labels = sorted(df["label"].unique())
idx = {l: i for i, l in enumerate(labels)}
agg = {}
walls = []
for x in execs:
    g = df[df["execution_index"] == x]
    t0, t1 = int(g["start_ts"].min()), int(g["end_ts"].max())
    nb = (t1 - t0) // BIN + 1
    occ = np.zeros((len(labels), nb), dtype=np.float64)
    for s, e, l in zip(g["start_ts"].astype(np.int64), g["end_ts"].astype(np.int64), g["label"]):
        a, b = (s - t0) // BIN, (e - t0) // BIN
        if a == b:
            occ[idx[l], a] += e - s
        else:
            occ[idx[l], a] += BIN - (s - t0) % BIN
            occ[idx[l], a + 1:b] += BIN
            occ[idx[l], b] += (e - t0) % BIN
    ccm = np.zeros(nb, dtype=bool)
    if cc is not None:
        for s, e in zip(cc["s"].astype(np.int64), cc["e"].astype(np.int64)):
            if e > t0 and s < t1:
                ccm[max(0, (s - t0) // BIN):min(nb, (e - t0) // BIN + 1)] = True
    busy = occ.sum(0) > 0
    win = occ.argmax(0)
    row = {}
    for i, l in enumerate(labels):
        row[l] = int(((win == i) & busy).sum())
    row["(collective only)"] = int((~busy & ccm).sum())
    row["(idle)"] = int((~busy & ~ccm).sum())
    walls.append(nb)
    if nb / 1000 >= float(os.environ.get("PQW_EACH_MS", "1e9")):
        # PQW_EACH_MS=<ms>: each execution at least that long on its own line set (a prefill among decodes)
        top = sorted(row.items(), key=lambda kv: -kv[1])[:int(os.environ.get("PQW_EACH_TOP", "16"))]
        print(f"PQW exec {x} wall {nb / 1000:.3f} ms: " + "; ".join(f"{k} {v / 1000:.3f}" for k, v in top))
    for k, v in row.items():
        agg.setdefault(k, []).append(v)
wall = float(np.median(walls))
print(f"PQW wall per execution median {wall / 1000:.3f} ms over {len(execs)} executions (profiled)")
for k, v in sorted(agg.items(), key=lambda kv: -np.median(kv[1])):
    m = float(np.median(v))
    if m >= wall * 0.005:
        print(f"PQW {k:42s} {m / 1000:7.3f} ms {100 * m / wall:5.1f}%")

# the same wall split by source line inside the files named in PQW_LINES (comma list), e.g. sglang_model.py
want = [w for w in os.environ.get("PQW_LINES", "").split(",") if w]
if want:
    src = df["nki_source_location"].fillna("").astype(str)
    for w in want:
        sub = df[src.str.contains(w, regex=False)]
        if not len(sub):
            continue
        lines = sub["nki_source_location"].str.split("/").str[-1]
        tot = sub.groupby(lines)["duration_ns"].sum().sort_values(ascending=False).head(12)
        ops = sub.groupby([lines, "opcode"])["duration_ns"].sum()
        for name, v in tot.items():
            top_ops = ops[name].sort_values(ascending=False).head(3)
            print(f"PQW line {name:40s} instr {v / 1e6 / len(execs):7.3f} ms  "
                  + ", ".join(f"{o} {t / 1e6 / len(execs):.2f}" for o, t in top_ops.items()))

if cc is not None:
    c = pq.read_table(files["CcOp"]).to_pandas()
    keys = [k for k in ("operation", "algorithm", "dtype", "input_size", "replica_group") if k in c.columns]
    g = c.groupby(keys).agg(n=("duration_ns", "size"), med_us=("duration_ns", lambda v: float(np.median(v)) / 1e3),
                            bus_gbps=("bus_bandwidth", "median"), delay_us=("cc_trigger_start_delay",
                                                                            lambda v: float(np.median(v)) / 1e3))
    for k, r in g.sort_values("n", ascending=False).head(8).iterrows():
        print(f"PQW cc {k}: n={int(r.n)} median {r.med_us:.1f} us, bus bw {r.bus_gbps}, trigger delay {r.delay_us:.1f} us")
