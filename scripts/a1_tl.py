"""One attention layer's timeline per physical core from a bench profile (Instruction.parquet): custom calls in
order; the A1_CALL-th (default 2nd) call of the last execution; every instruction with start/dur (us from the
call's first instruction), engine, opcode, source line; then per source line first start, last end, sum, count."""
import os, sys
import pyarrow.parquet as pq
t = pq.read_table(sys.argv[1] + "/Instruction.parquet").to_pandas()
ex = sorted(t.execution_index.unique())
t = t[t.execution_index == ex[int(os.environ.get("A1_EXEC", "-1"))]]
src = t["nki_source_location"].fillna("").astype(str).str.replace(r".*/", "", regex=True).str.slice(0, 44)
t = t.assign(src=src)
mode = os.environ.get("A1_MODE", "tl")
for pc in sorted(t.pcore_idx.unique()):
    f = t[t.pcore_idx == pc].sort_values("start_ts")
    calls = f.groupby("hlo_name").start_ts.min().sort_values()
    cc = [h for h in calls.index if "= custom-call" in str(h)]
    print(f"A1T pcore {pc}: {len(f)} instr, calls {len(cc)}, exec span {(f.end_ts.max()-f.start_ts.min())/1e3:.2f} us")
    for h in cc:
        g = f[f.hlo_name == h]
        print(f"A1T   call {h}: {(g.start_ts.min()-f.start_ts.min())/1e3:8.2f} .. {(g.end_ts.max()-f.start_ts.min())/1e3:8.2f} us")
    k = int(os.environ.get("A1_CALL", "1"))
    if k >= len(cc):
        continue
    # the layer: every instruction of call k, plus anything else (graph ops) after call k-1 ends and before call k
    # ends; times from call k-1's end
    t0 = f[f.hlo_name == cc[k - 1]].end_ts.max()
    t1 = f[f.hlo_name == cc[k]].end_ts.max()
    g = f[(f.hlo_name == cc[k]) | ((f.start_ts >= t0) & (f.start_ts < t1) & ~f.hlo_name.isin(cc))]
    g = g.assign(s=(g.start_ts - t0) / 1e3, du=(g.end_ts - g.start_ts) / 1e3)
    if mode == "tl":
        for r in g.itertuples():
            print(f"A1T {pc} {r.s:7.2f} {r.du:6.2f} {str(r.engine)[:7]:7s} {str(r.opcode)[:24]:24s} {r.src} {str(r.hlo_name)[:18]}")
    agg = g.groupby(["src"]).agg(first=("s", "min"), last=("s", "max"), end=("du", "max"), dur=("du", "sum"), n=("du", "size"),
                                 eng=("engine", lambda v: ",".join(sorted(set(map(str, v)))))).sort_values("first")
    for kk, r in agg.iterrows():
        print(f"A1L {pc} {r['first']:7.2f} {r['last']:7.2f} sum {r['dur']:6.2f} n {r['n']:4d} {r['eng'][:22]:22s} {kk}")
