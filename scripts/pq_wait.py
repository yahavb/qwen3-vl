"""Exposed waits of one NEFF + NTFF pair: splits each execution into 0.25 us bins and classes each bin as compute (any
engine runs a non-wait, non-DMA instruction), DMA issue only (only DMA trigger / descriptor instructions run),
collective only (a CcOp runs and no instruction does), or exposed wait (only EVENT_SEMAPHORE instructions, or nothing).
Exposed wait is time no engine computes while the kernel waits on a DMA or another engine: the upper bound of what
prefetching loads earlier could hide. Each wait bin is charged to the NKI source line of the semaphore wait in it.
Usage: pq_wait.py <parquet dir>"""
import glob
import os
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
hlo = df["hlo_name"].fillna("").astype(str) if "hlo_name" in df.columns else src
df["file"] = [s.split("/")[-1].split(":")[0] if s else ("hlo:" + h.split("=")[0].strip().lstrip("%").split(".")[0]
              if h else "op:" + o) for s, h, o in zip(src, hlo, op)]
comp_by = {}
comp_line = {}
gaps = {}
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
    # compute bins by the file of the compute instruction covering the bin (first one wins)
    cfile = np.full(nb, "", dtype=object)
    last_end = np.full(nb, "", dtype=object)
    gc = g[g["kind"] == 0]
    for s, e, f in zip(gc["start_ts"].astype(np.int64), gc["end_ts"].astype(np.int64), gc["file"]):
        a, b = (s - t0) // BIN, (e - t0) // BIN + 1
        seg = cfile[a:b]
        seg[seg == ""] = f
    want = [w for w in os.environ.get("PQX_LINES", "moe_lowc_bf16.py,attention_tkg.py").split(",") if w]
    cline = np.full(nb, "", dtype=object)
    gw = gc[gc["file"].isin(want)]
    for s, e, ln, o in zip(gw["start_ts"].astype(np.int64), gw["end_ts"].astype(np.int64), gw["line"], gw["opcode"]):
        a, b = (s - t0) // BIN, (e - t0) // BIN + 1
        seg = cline[a:b]
        seg[seg == ""] = f"{ln} {o}"
    for ln in np.unique(cline[comp]):
        if ln:
            comp_line.setdefault(ln, []).append(int((cline == ln).sum()))
    for f in np.unique(cfile[comp]):
        comp_by.setdefault(f, []).append(int((cfile == f).sum()))
    # gaps with no instruction at all: charged to (file of the last instruction to end before, file of the next)
    anyi = occ.any(0)
    order = g.sort_values("start_ts")
    starts = order["start_ts"].astype(np.int64).to_numpy(); files_s = order["file"].to_numpy()
    ends_sorted = g.sort_values("end_ts"); ends = ends_sorted["end_ts"].astype(np.int64).to_numpy()
    files_e = ends_sorted["file"].to_numpy()
    i = 0
    while i < nb:
        if anyi[i] or ccm[i]:
            i += 1
            continue
        j = i
        while j < nb and not anyi[j] and not ccm[j]:
            j += 1
        ts = t0 + i * BIN
        k = np.searchsorted(ends, ts, side="right") - 1
        m = np.searchsorted(starts, t0 + j * BIN, side="left")
        key = (files_e[k] if k >= 0 else "(start)", files_s[m] if m < len(starts) else "(end)")
        gaps.setdefault(key, []).append(j - i)
        i = j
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
for f, v in sorted(comp_by.items(), key=lambda kv: -sum(kv[1]))[:25]:
    print(f"PQX compute {f:45s} {sum(v) / n * BIN / 1e3:8.1f} us a step")
for ln, v in sorted(comp_line.items(), key=lambda kv: -sum(kv[1]))[:40]:
    print(f"PQX line {ln:55s} {sum(v) / n * BIN / 1e3:8.1f} us a step")
for (a, b), v in sorted(gaps.items(), key=lambda kv: -sum(kv[1]))[:15]:
    print(f"PQX gap {a} -> {b}: {sum(v) / n * BIN / 1e3:.1f} us a step in {len(v) // n} gaps")
for ln, v in sorted(lines.items(), key=lambda kv: -sum(kv[1]))[:12]:
    print(f"PQX wait {ln:50s} {sum(v) / n * BIN / 1e6:7.3f} ms a step")
