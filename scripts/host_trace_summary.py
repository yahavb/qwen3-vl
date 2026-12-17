"""Summarize a sglang-neuron host trace (SGLANG_NEURON_HOST_TRACE=<dir>, host_rank<r>.tsv) for the vision benchmark.

For every prefill step (a launch row of a P<reqs>x<tokens> batch) it prints the step's rows nested inside it (vision
tower, input build, submit, program-switch fences, extra spans) and the time from the step's start to the end of the
stream row that follows it. Then the median of each row kind per batch shape, which is the per-operation breakdown.

  python3 scripts/host_trace_summary.py /tmp/host_trace/host_rank0.tsv [--first N]
"""

import argparse
import collections
import statistics

p = argparse.ArgumentParser()
p.add_argument("tsv")
p.add_argument("--first", type=int, default=12, help="prefill steps to print one by one")
a = p.parse_args()

rows = []
with open(a.tsv) as f:
    next(f)
    for line in f:
        kind, t0, t1, arg = line.rstrip("\n").split("\t")
        rows.append((int(t0), int(t1), kind, arg))
rows.sort()
ms = lambda ns: ns / 1e6


def shape(arg):
    """P1x1401 -> P1x(2048 bucket class) is left to the reader; group by requests and a 256-token bin."""
    if arg.startswith("P") and "x" in arg:
        n, t = arg[1:].split("x")
        t = t.split("+")[0]
        return f"P{n}x~{(int(t) + 255) // 256 * 256}"
    if arg.startswith("D"):
        return arg.split("+")[0]
    return arg


launches = [r for r in rows if r[2] == "launch"]
by = collections.defaultdict(list)  # (shape, kind) -> durations
printed = 0
for t0, t1, kind, arg in launches:
    s = shape(arg)
    inner = [r for r in rows if r[0] >= t0 and r[1] <= t1 and r[2] != "launch"]
    by[(s, "launch")].append(t1 - t0)
    for r in inner:
        by[(s, r[2])].append(r[1] - r[0])
    if arg.startswith("P"):
        after = [r for r in rows if r[0] >= t1 and r[2] in ("result", "stream")][:2]
        end = max((r[1] for r in after), default=t1)
        by[(s, "launch->streamed")].append(end - t0)
        if printed < a.first:
            printed += 1
            parts = ", ".join(f"{k} {ms(e - b):.1f}" for b, e, k, _ in inner)
            print(f"STEP {arg}: launch {ms(t1 - t0):.1f} ms (to streamed {ms(end - t0):.1f}); inside: {parts}")

print("BREAKDOWN median ms per batch shape and row kind (count):")
for s in sorted({k[0] for k in by}, key=lambda x: (x[0], x)):
    cells = [f"{k} {statistics.median(v) / 1e6:.2f} ({len(v)})" for (ss, k), v in sorted(by.items()) if ss == s]
    print(f"  {s}: " + "; ".join(cells))
