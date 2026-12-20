"""Critical path of the decode attention kernel, one layer at a time, from a NEFF + NTFF parquet export.

Finds each layer's attention window (instructions from PQA_FILE, default attention_tkg.py, grouped where gaps exceed
PQA_GAP_US, default 5 us), then over the median layer of the first execution reports:
  - window length, per-engine busy time and the time each engine is the only one busy (serial);
  - time no engine computes (only semaphore waits or nothing), split by which DMA queues are moving data then;
  - the top source lines on the serial path and the semaphore waits by line;
  - DMA queues active in the window (from the DMA tables when present) with their busy time.
Usage: pq_attn.py <parquet dir>"""
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
print("PQA tables", sorted(files))
df = pq.read_table(files["Instruction"]).to_pandas()
src = df["nki_source_location"].fillna("").astype(str)
df["line"] = [s.split("/")[-1] if s else "op:" + str(o) for s, o in zip(src, df["opcode"])]
df["file"] = [s.split("/")[-1].split(":")[0] if s else "" for s in src]
ecol = next(c for c in ("engine", "engine_name", "queue", "opcode_engine") if c in df.columns)
df["eng"] = df[ecol].astype(str)
_op = df["opcode"].astype(str)
df["kind"] = np.where(_op == "EVENT_SEMAPHORE", "sem",
                      np.where(_op.str.startswith("DMA") | _op.isin(["TENSOR_LOAD", "WRITE", "MOVE"]), "dma", "comp"))
want = set(os.environ.get("PQA_FILE", "attention_tkg.py,attention_block_tkg.py,attn_hwdge.py").split(","))
gap = float(os.environ.get("PQA_GAP_US", "8")) * 1000
minw = float(os.environ.get("PQA_MIN_US", "10")) * 1000
print("PQA instruction columns", list(df.columns))
if "pcore_idx" in df.columns:
    pc = sorted(df["pcore_idx"].unique())
    print("PQA pcores", pc, "using", pc[0])
    df = df[df["pcore_idx"] == pc[0]]
BIN = 50  # ns

x0 = sorted(df["execution_index"].unique())[0]
g = df[df["execution_index"] == x0].sort_values("start_ts")
a = g[g["file"].isin(want)]
st = a["start_ts"].astype(np.int64).to_numpy()
en = a["end_ts"].astype(np.int64).to_numpy()
wins, s0, e0 = [], st[0], en[0]
for s, e in zip(st[1:], en[1:]):
    if s - e0 > gap:
        wins.append((s0, e0)); s0 = s
    e0 = max(e0, e)
wins.append((s0, e0))
wins = [w for w in wins if w[1] - w[0] >= minw]
lens = [(e - s) / 1000 for s, e in wins]
print(f"PQA {sorted(want)}: {len(wins)} windows in execution {x0}; length us median {np.median(lens):.1f} "
      f"min {min(lens):.1f} max {max(lens):.1f}; sum {sum(lens) / 1000:.3f} ms")

dma_tabs = [k for k in files if "dma" in k.lower()]
dq = None
for k in dma_tabs:
    t = pq.read_table(files[k]).to_pandas()
    print(f"PQA table {k}: rows {len(t)} columns {list(t.columns)[:30]}")
    qcol = next((c for c in t.columns if c.lower() in ("queue_name", "queue", "dma_queue", "queue_id", "ring",
                                                          "dma_engine", "engine")), None)
    scol = next((c for c in t.columns if c.lower() in ("start_ts", "timestamp", "start_timestamp")), None)
    ecol = next((c for c in t.columns if c.lower() in ("end_ts", "end_timestamp")), None)
    if "pcore_idx" in t.columns and "pcore_idx" in df.columns and len(t):
        t = t[t["pcore_idx"] == df["pcore_idx"].iloc[0]]
    if qcol and scol and ecol and dq is None and len(t):
        cols = [qcol, scol, ecol] + (["transfer_bytes"] if "transfer_bytes" in t.columns else [])
        dq = (k, t[cols].rename(columns={qcol: "q", scol: "s", ecol: "e"}))

order = np.argsort(lens)
pick = [wins[i] for i in order[len(order) // 4: 3 * len(order) // 4]] if len(order) >= 4 else wins
acc = {}
def add(key, v):
    acc.setdefault(key, []).append(v)

for (ws, we) in pick:
    w = g[(g["end_ts"] > ws) & (g["start_ts"] < we)]
    nb = int((we - ws) // BIN) + 1
    engs = sorted(w["eng"].unique())
    occ = {e: np.zeros(nb, dtype=bool) for e in engs}
    semocc = np.zeros(nb, dtype=bool)
    lines_bins = {}
    dmaocc = np.zeros(nb, dtype=bool)
    for s, e, en_, ln, op, kd in zip(w["start_ts"].astype(np.int64), w["end_ts"].astype(np.int64), w["eng"],
                                     w["line"], w["opcode"].astype(str), w["kind"]):
        i0, i1 = max(0, int((s - ws) // BIN)), min(nb, int((e - ws) // BIN) + 1)
        if kd == "sem":
            semocc[i0:i1] = True
            lines_bins.setdefault(("sem", en_, ln), []).append((i0, i1))
            continue
        if kd == "dma":
            dmaocc[i0:i1] = True
            lines_bins.setdefault(("dmaissue:" + op, en_, ln), []).append((i0, i1))
            continue
        occ[en_][i0:i1] = True
        lines_bins.setdefault((op, en_, ln), []).append((i0, i1))
    busy = np.zeros(nb, dtype=int)
    for e in engs:
        busy += occ[e]
    add("window", nb * BIN / 1000)
    add("no engine computes", float((busy == 0).sum() * BIN / 1000))
    for e in engs:
        add(f"busy {e}", float(occ[e].sum() * BIN / 1000))
        add(f"serial {e}", float((occ[e] & (busy == 1)).sum() * BIN / 1000))
    idle = busy == 0
    add("idle with a DMA issue instruction running", float((idle & dmaocc).sum() * BIN / 1000))
    add("idle with only semaphore waits", float((idle & ~dmaocc & semocc).sum() * BIN / 1000))
    add("idle with no instruction", float((idle & ~dmaocc & ~semocc).sum() * BIN / 1000))
    if dq is not None:
        q = dq[1][(dq[1]["e"] > ws) & (dq[1]["s"] < we)]
        qmask = {}
        for qq, s, e in zip(q["q"].astype(str), q["s"].astype(np.int64), q["e"].astype(np.int64)):
            m = qmask.setdefault(qq, np.zeros(nb, dtype=bool))
            m[max(0, int((s - ws) // BIN)):min(nb, int((e - ws) // BIN) + 1)] = True
        anyq = np.zeros(nb, dtype=bool)
        for qq, m in qmask.items():
            add(f"dmaq busy {qq}", float(m.sum() * BIN / 1000))
            add(f"dmaq during-idle {qq}", float((m & idle).sum() * BIN / 1000))
            anyq |= m
        add("idle with a DMA queue moving", float((idle & anyq).sum() * BIN / 1000))
        if "transfer_bytes" in q.columns:
            qq = q[(q["s"] >= ws) & (q["e"] <= we)]
            add("DMA MB moved in window", float(qq["transfer_bytes"].sum() / 1e6))
            add("DMA GB/s over window", float(qq["transfer_bytes"].sum() / max(1, we - ws)))
            add("DMA queue-busy (any) us", float(anyq.sum() * BIN / 1000))
            add("DMA GB/s while any queue busy", float(qq["transfer_bytes"].sum() / max(1, anyq.sum() * BIN)))
        add("idle with nothing moving", float((idle & ~anyq).sum() * BIN / 1000))
    for (op, en_, ln), segs in lines_bins.items():
        m = np.zeros(nb, dtype=bool)
        for i0, i1 in segs:
            m[i0:i1] = True
        if op.startswith("dmaissue:"):
            add(f"dmaissue-idle {en_} {ln} {op[9:]}", float((m & idle).sum() * BIN / 1000))
        elif op == "sem":
            add(f"semwait-idle {en_} {ln}", float((m & idle).sum() * BIN / 1000))
            add(f"semwait {en_} {ln}", float(m.sum() * BIN / 1000))
        else:
            add(f"serial-line {en_} {ln} {op}", float((m & (busy == 1)).sum() * BIN / 1000))
            add(f"count {en_} {ln} {op}", float(len(segs)))

n = len(pick)
def med(k):
    v = acc.get(k, [])
    return float(np.median(v + [0.0] * (n - len(v)))) if v else 0.0

print(f"PQA median over {n} middle layers (us a layer):")
for k in ["window", "no engine computes", "idle with a DMA issue instruction running", "idle with only semaphore waits",
          "idle with no instruction", "idle with a DMA queue moving", "idle with nothing moving",
          "DMA MB moved in window", "DMA GB/s over window", "DMA queue-busy (any) us", "DMA GB/s while any queue busy"]:
    print(f"PQA   {k:40s} {med(k):7.2f}")
for pre in ("busy ", "serial "):
    for k in sorted(k for k in acc if k.startswith(pre)):
        print(f"PQA   {k:40s} {med(k):7.2f}")
for title, pre, top in (("serial path lines", "serial-line ", 20), ("semaphore waits while no engine computes",
                        "semwait-idle ", 15), ("semaphore waits (all)", "semwait ", 15),
                        ("DMA issue while no engine computes", "dmaissue-idle ", 15),
                        ("DMA queue busy", "dmaq busy ", 20), ("DMA queue busy while no engine computes",
                        "dmaq during-idle ", 20)):
    ks = sorted((k for k in acc if k.startswith(pre)), key=lambda k: -med(k))[:top]
    print(f"PQA {title}:")
    for k in ks:
        c = med("count " + k[len(pre):]) if pre == "serial-line " else None
        print(f"PQA   {k[len(pre):]:70s} {med(k):7.2f}" + (f"  (x{c:.0f})" if c else ""))
