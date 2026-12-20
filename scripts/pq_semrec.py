"""Reconcile an execution's semaphore wall time: on each physical core, the 1 us bins where some engine waits on a
semaphore and no engine runs anything else ("all waiting"), split by the waits' lengths (under / at least 5 us), and
the bins where only some engines wait (others busy). Also the count and total of every semaphore wait, any length.
Usage: PQR_EXEC=<execution index> pq_semrec.py <parquet dir>"""
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq

d = sys.argv[1]
files = {f.split("/")[-1].replace(".parquet", ""): f for f in glob.glob(f"{d}/**/*.parquet", recursive=True)}
df = pq.read_table(files["Instruction"]).to_pandas()
x = int(os.environ.get("PQR_EXEC", sorted(df["execution_index"].unique())[0]))
df = df[df["execution_index"] == x]
t0, t1 = int(df["start_ts"].min()), int(df["end_ts"].max())
BIN = 1000
nb = (t1 - t0) // BIN + 1
ecol = next(c for c in ("engine", "engine_name", "queue") if c in df.columns)
print(f"PQR exec {x} wall {nb / 1000:.3f} ms")
for pc in sorted(df["pcore_idx"].unique()):
    g = df[df["pcore_idx"] == pc]
    s = g["start_ts"].astype(np.int64).to_numpy() - t0
    e = g["end_ts"].astype(np.int64).to_numpy() - t0
    is_sem = (g["opcode"].astype(str) == "EVENT_SEMAPHORE").to_numpy()
    dur = e - s
    sem_short = np.zeros(nb, bool)
    sem_long = np.zeros(nb, bool)
    work = np.zeros(nb, bool)
    for a, b, sm, du in zip(s // BIN, e // BIN, is_sem, dur):
        if sm:
            (sem_long if du >= 5000 else sem_short)[a:b + 1] = True
        else:
            work[a:b + 1] = True
    only_long = sem_long & ~work
    only_short = sem_short & ~sem_long & ~work
    idle = ~work & ~sem_long & ~sem_short
    n_sem = int(is_sem.sum())
    print(f"PQR pcore {pc}: all-waiting {(only_long.sum() + only_short.sum()) / 1000:.3f} ms "
          f"(long waits {only_long.sum() / 1000:.3f}, short only {only_short.sum() / 1000:.3f}); "
          f"waits overlapping work {((sem_long | sem_short) & work).sum() / 1000:.3f} ms; idle {idle.sum() / 1000:.3f} ms; "
          f"semaphore waits {n_sem}, total {dur[is_sem].sum() / 1e6:.3f} ms engine-time, "
          f"{int((dur[is_sem] >= 5000).sum())} of at least 5 us")
    for eng in sorted(g[ecol].astype(str).unique()):
        m = (g[ecol].astype(str) == eng).to_numpy() & is_sem
        print(f"PQR   pcore {pc} {eng:8s} waits {int(m.sum()):5d} total {dur[m].sum() / 1e6:7.3f} ms, "
              f"under 5 us {int((dur[m] < 5000).sum()):5d} ({dur[m][dur[m] < 5000].sum() / 1e6:.3f} ms)")
