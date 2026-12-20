"""First-token timeline of streamed chat requests, from the server's rows (QWEN3_VL_TFT_TRACE=<dir> in the
sglang-neuron plugin, sglang_neuron/tool_stream.py) and the client's (sglang_grammar_bench.py trace), joined by rid.

Each request's path from the client's send to its first delta (content, or a tool call's first chunk) is cut at the
events below, in order, so the parts add up to the client's first-token time; the medians are over the requests of a
kind (tool: forced tool call; noearly: the same with the parser's own name timing; chat: plain chat on the prompt).

  send -> arrive       client to the chat handler (HTTP)
  arrive -> convert0   request validation
  convert0 -> convert1 chat template and the tool-call grammar's construction (in a worker thread)
  convert1 -> send     tokenization and the request's send to the scheduler
  send -> recv         to TP rank 0's scheduler
  recv -> queued       the scheduler's request handling (grammar: none, cache hit, or miss)
  queued -> launch     the grammar's compile wait (a miss) and the wait for the prefill's launch
  launch -> res1       prefill, its first sample and the result's processing (stream to the detokenizer)
  res1 -> out1         detokenizer and its IPC to the HTTP process
  out1 -> role         the chat stream's first chunk (the role)
  role -> delta        held output: tokens decoded until the first chunk with content or a tool call
  delta -> client      HTTP to the client

Usage: python3 tft_trace_summary.py <dir> (the dir holds tft_<pid>.tsv and client.tsv)
"""
import collections
import glob
import os
import statistics
import sys

ORDER = ["c_send", "arrive", "convert0", "convert1", "send", "recv", "queued", "launch", "res1", "out1", "role",
         "delta", "c_delta"]
LABELS = {"arrive": "client to handler", "convert0": "validation", "convert1": "template + tool grammar build",
          "send": "tokenize + send", "recv": "to scheduler", "queued": "scheduler intake",
          "launch": "grammar wait + prefill queue", "res1": "prefill + first sample + result",
          "out1": "detokenizer + IPC", "role": "chat stream first chunk", "delta": "held tokens (parser)",
          "c_delta": "HTTP to client"}


def load(directory):
    rows = collections.defaultdict(list)
    for path in glob.glob(os.path.join(directory, "*.tsv")):
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 4 and parts[2].isdigit():
                    rows[parts[0]].append((int(parts[2]), parts[1], parts[3]))
    return rows


def points(ev):
    ev.sort()
    first = {}
    for t, name, arg in ev:
        key = name
        if name == "sse":
            key = {"role": "role"}.get(arg, "delta" if arg in ("name", "args", "content") else None)
        elif name in ("c_name", "c_args", "c_content"):
            key = "c_delta"
        elif name == "res" and arg == "1":
            key = "res1"
        elif name == "out" and "out1" not in first:
            key = "out1"
        elif name == "launch0" and arg.startswith("P"):
            key = "launch"
        if key and key not in first:
            first[key] = t
    grammar = next((arg for _, name, arg in ev if name == "queued"), "-")
    compile_ms = next((arg for _, name, arg in ev if name == "gready"), "")
    out_at_delta = None
    if "delta" in first:
        outs = [(t, arg) for t, name, arg in ev if name == "out" and t <= first["delta"]]
        out_at_delta = outs[-1][1] if outs else None
    return first, grammar, compile_ms, out_at_delta


def main():
    rows = load(sys.argv[1])
    kinds = collections.defaultdict(list)
    for rid, ev in rows.items():
        kind = "noearly" if rid.startswith("noearly-") else rid.split("-")[1] if rid.startswith("tft-") else None
        if kind:
            kinds[kind].append((rid, *points(ev)))
    for kind in ("tool", "noearly", "chat"):
        reqs = [r for r in kinds.get(kind, ()) if all(k in r[1] for k in ORDER)]
        if not reqs:
            print(f"TFT {kind}: no complete requests ({len(kinds.get(kind, ()))} partial)")
            continue
        total = statistics.median((r[1]["c_delta"] - r[1]["c_send"]) / 1e6 for r in reqs)
        print(f"TFT {kind}: {len(reqs)} requests, client first delta median {total:.1f} ms; grammar "
              f"{collections.Counter(r[2] for r in reqs).most_common()}, compile ms {[r[3] for r in reqs if r[3]]}, "
              f"completion tokens when the first delta left: {[r[4] for r in reqs]}")
        parts = 0.0
        for a, b in zip(ORDER, ORDER[1:]):
            ms = statistics.median((r[1][b] - r[1][a]) / 1e6 for r in reqs)
            parts += ms
            print(f"  {a:>8} -> {b:<8} {ms:7.2f} ms  {LABELS[b]}")
        print(f"  sum of part medians {parts:.1f} ms against the median total {total:.1f} ms "
              f"({100 * (parts - total) / total:+.1f}%)")


if __name__ == "__main__":
    main()
