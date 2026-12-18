"""Exposed waits of one NEFF + NTFF pair: splits each execution into 0.25 us bins and classes each bin as compute (any
engine runs a non-wait, non-DMA instruction), DMA issue only (only DMA trigger / descriptor instructions run),
collective only (a CcOp runs and no instruction does), or exposed wait (only EVENT_SEMAPHORE instructions, or nothing).
Exposed wait is time no engine computes while the kernel waits on a DMA or another engine: the upper bound of what
prefetching loads earlier could hide. Each wait bin is charged to the NKI source line of the semaphore wait in it.
Usage: pq_wait.py <parquet dir>"""
import glob
import sys

import numpy as np
import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
df = pq.read_table(files["Instruction"]).to_pandas()
BIN = 250  # ns
op = df["opcode"].astype(str)
kind = np.where(op == "EVENT_SEMAPHORE", 2,
                np.where(op.str.startswith("DMA") | op.isin(["TENSOR_LOAD", "WRITE", "MOVE"]), 1, 0))
df["kind"] = kind
src = df["nki_source_location"].fillna("").astype(str)
df["line"] = [s.split("/")[-1] if s else "op:" + o for s, o in zip(src, op)]
cc = None
if "CcOp" in files:
    c = pq.read_table(files["CcOp"]).to_pandas()
    cc = list(zip(c["start_ts"].astype(np.int64), c["end_ts"].astype(np.int64)))
tot = {"compute": [], "dma issue only": [], "collective only": [], "exposed wait": []}
lines = {}
for x in sorted(df["execution_index"].unique()):
    g = df[df["execution_index"] == x]
    t0, t1 = int(g["start_ts"].min()), int(g["end_ts"].max())
    nb = (t1 - t0) // BIN + 1
    occ = np.zeros((3, nb), dtype=bool)
    sem_lines = {}
    for s, e, k, ln in zip(g["start_ts"].astype(np.int64), g["end_ts"].astype(np.int64), g["kind"], g["line"]):
        a, b = (s - t0) // BIN, (e - t0) // BIN + 1
        occ[k, a:b] = True
        if k == 2:
            sem_lines.setdefault(ln, []).append((a, b))
    ccm = np.zeros(nb, dtype=bool)
    for s, e in cc or []:
        if e > t0 and s < t1:
            ccm[max(0, (s - t0) // BIN):min(nb, (e - t0) // BIN + 1)] = True
    comp = occ[0]
    dma = ~comp & occ[1]
    coll = ~comp & ~occ[1] & ccm
    wait = ~comp & ~occ[1] & ~ccm
    for k, m in (("compute", comp), ("dma issue only", dma), ("collective only", coll), ("exposed wait", wait)):
        tot[k].append(int(m.sum()))
    owner = np.full(nb, "", dtype=object)
    for ln, spans in sem_lines.items():
        for a, b in spans:
            seg = owner[a:b]
            seg[seg == ""] = ln
    for ln in np.unique(owner[wait]):
        lines.setdefault(ln or "(no instruction)", []).append(int((wait & (owner == ln)).sum()))
n = len(tot["compute"])
for k, v in tot.items():
    print(f"PQX {k:20s} {np.median(v) * BIN / 1e6:7.3f} ms a step (median of {n})")
for ln, v in sorted(lines.items(), key=lambda kv: -sum(kv[1]))[:25]:
    print(f"PQX wait {ln:50s} {sum(v) / n * BIN / 1e6:7.3f} ms a step")
