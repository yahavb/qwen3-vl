#!/usr/bin/env python3
"""Device timeline of a Neuron runtime system trace (SystemProfileEvents.parquet from neuron-explorer view -d ...
--output-format parquet): every program execution (nc_exec_running) on one NeuronCore, with its NEFF name, start
offset and duration; the programs grouped by name (executions, median and total time); and the timeline around the
K-th execution of a chosen program, so the work between one prefill and the next decode is visible.

Usage: systrace_timeline.py EVENTS.parquet [--nc 0] [--around NAME_SUBSTRING] [--k 3] [--window-ms 120]"""
import argparse
import json
import statistics

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("parquet")
ap.add_argument("--nc", type=int, default=None)
ap.add_argument("--around", default="")
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--window-ms", type=float, default=120.0)
a = ap.parse_args()

t = pq.read_table(a.parquet).to_pydict()
names = sorted(set(t["name"]))
print("EVENT kinds:", ", ".join(f"{n}={t['name'].count(n)}" for n in names)[:2000])
ev = []
for i, n in enumerate(t["name"]):
    if n != "nc_exec_running":
        continue
    if a.nc is not None and "nc_idx" in t and t["nc_idx"][i] != a.nc:
        continue
    x = t.get("extra_attributes_json", [None] * len(t["name"]))[i]
    m = (json.loads(x).get("model_name", "?") if x else "?")
    ev.append((int(t["start_ts"][i]), int(t["end_ts"][i]), m, t["nc_idx"][i] if "nc_idx" in t else -1))
ev.sort()
print(f"EXECUTIONS {len(ev)} on nc {a.nc}")
by = {}
for s, e, m, _ in ev:
    by.setdefault(m, []).append((e - s) / 1e6)
for m, d in sorted(by.items(), key=lambda kv: -sum(kv[1]))[:25]:
    print(f"PROGRAM {m[:60]:60s} execs={len(d):6d} median_ms={statistics.median(d):8.3f} total_ms={sum(d):10.1f}")
if a.around:
    hits = [i for i, x in enumerate(ev) if a.around in x[2]]
    print(f"AROUND '{a.around}': {len(hits)} executions")
    for h in hits[a.k - 1:a.k + 2]:
        t0 = ev[h][0]
        print(f"---- execution {hits.index(h) + 1} of '{a.around}'")
        prev_end = None
        for s, e, m, nc in ev:
            if t0 - 30e6 <= s <= t0 + a.window_ms * 1e6:
                gap = "" if prev_end is None else f"gap {(s - prev_end) / 1e6:7.3f}"
                print(f"  {(s - t0) / 1e6:9.3f} ms  dur {(e - s) / 1e6:8.3f}  {gap:14s} {m[:70]}")
                prev_end = e
