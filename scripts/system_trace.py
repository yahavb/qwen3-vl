"""Summarise a runtime-inspector system trace (neuron-explorer view --ignore-device-profile --output-format json):
per NEFF the executions and their device time, and per core the host gap between back-to-back executions.
Usage: system_trace.py system.json"""
import collections
import json
import statistics as st
import sys

d = json.load(open(sys.argv[1]))
events = []


def walk(x):
    if isinstance(x, list):
        if x and isinstance(x[0], dict) and any("event_type" in e or "name" in e for e in x[:5]):
            events.extend(x)
        else:
            for y in x:
                walk(y)
    elif isinstance(x, dict):
        for y in x.values():
            walk(y)


walk(d)
kind = lambda e: e.get("event_type") or e.get("name")
print("TRACE events", len(events), collections.Counter(map(kind, events)).most_common(12))


def span(e):
    for a, b in (("start_timestamp", "end_timestamp"), ("timestamp", "end_timestamp"), ("start", "end")):
        if a in e and b in e:
            return float(e[a]), float(e[b])
    if "timestamp" in e and "duration" in e:
        return float(e["timestamp"]), float(e["timestamp"]) + float(e["duration"])
    return None


def label(e):
    for k in ("neff_name", "model_name", "nn_name", "graph_name", "neff", "model_id"):
        if e.get(k) not in (None, ""):
            return str(e[k])
    args = e.get("args") or {}
    for k in ("neff_name", "model_name", "nn_name", "model_id"):
        if args.get(k) not in (None, ""):
            return str(args[k])
    return "?"


core = lambda e: e.get("nc_idx", e.get("neuron_core", (e.get("args") or {}).get("nc_idx", "?")))
runs = [e for e in events if kind(e) == "nc_exec_running" and span(e)]
if runs:
    print("sample nc_exec_running keys", sorted(runs[0].keys())[:30])
by = collections.defaultdict(list)
for e in runs:
    s, t = span(e)
    by[label(e)].append(t - s)
unit = 1e3 if runs and max(t - s for s, t in map(span, runs)) > 1e5 else 1.0  # ns -> us when large
for name, ds in sorted(by.items(), key=lambda kv: -sum(kv[1])):
    print(f"NEFF {name[:60]}: n={len(ds)} median={st.median(ds) / unit:.1f} sum={sum(ds) / unit / 1e3:.1f} "
          f"({'us, ms' if unit == 1e3 else 'raw units'})")
for c in sorted({core(e) for e in runs}, key=str):
    xs = sorted((span(e) for e in runs if core(e) == c))
    gaps = [b[0] - a[1] for a, b in zip(xs, xs[1:]) if b[0] >= a[1]]
    if gaps:
        print(f"CORE {c}: {len(xs)} executions, gap between executions median={st.median(gaps) / unit:.1f} "
              f"p90={sorted(gaps)[int(len(gaps) * .9)] / unit:.1f}")
