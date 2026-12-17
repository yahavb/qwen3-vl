"""Per-source-line and per-engine breakdown of one profiled bench execution (neuron-explorer parquet dir as argv[1])."""
import sys

import duckdb

c = duckdb.connect()
R = sys.argv[1]
I = f"'{R}/Instruction*.parquet'"
D = f"'{R}/DmaPacket_*.parquet'"
e = c.execute(f"select execution_start_ts, execution_end_ts from '{R}/ExecutionInfo.parquet' order by row_count desc limit 1").fetchone()
ms = (e[1] - e[0]) / 1e6
print(f"BENCH PROF exec {ms:.3f} ms")
w = f"start_ts>={e[0]} and end_ts<={e[1]}"
for r in c.execute(f"select pcore_idx, engine, round(sum(duration_ns)/1e6,3), count(*) from {I} where {w} group by 1,2 order by 1,3 desc").fetchall():
    print("BENCH PROF engine", r)
q = (f"select regexp_replace(coalesce(nki_source_location,'-'), '.*/site-packages/|.*/repo/', ''), engine, opcode, "
     f"round(sum(duration_ns)/1e6,3), count(*) from {I} where {w} group by 1,2,3 order by 4 desc limit 30")
for r in c.execute(q).fetchall():
    print("BENCH PROF line", r)
for r in c.execute(f"select queue_type, count(*), round(sum(transfer_bytes)/1e6,2), round(avg(duration_ns)) from {D} where {w} group by 1 order by 3 desc").fetchall():
    print("BENCH PROF dma", r)
