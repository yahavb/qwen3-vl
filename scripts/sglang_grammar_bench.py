"""Constrained-decoding check and benchmark for an OpenAI-compatible server (SGLang): forced tool calls and json_schema
responses, as the customer's production requests (every request a forced tool call, some json_schema).

check: greedy forced tool calls and json_schema requests, non-streaming; each output must parse and match its schema.
       --dump writes the outputs (and token counts) so two servers' answers can be compared token for token.
bench: closed-loop streaming forced tool calls at each --concurrency level; per request TTFT (send -> first delta),
       decode tok/s ((completion tokens - 1) / (last - first delta)); medians and p90 per level.

Example:
  python3 sglang_grammar_bench.py check --url http://127.0.0.1:30000 --model M --tokenizer /path --dump out.json
  python3 sglang_grammar_bench.py bench --url http://127.0.0.1:30000 --model M --tokenizer /path --concurrency 1 6 13
"""
import argparse
import http.client
import json
import os
import statistics
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sglang_traffic_bench import make_prompts  # noqa: E402

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "risks": {"type": "array", "items": {"type": "string"}},
        "score": {"type": "integer"},
        "escalate": {"type": "boolean"},
    },
    "required": ["title", "summary", "risks", "score", "escalate"],
}
TOOLS = [{"type": "function", "function": {
    "name": "submit_report", "description": "Submit the structured review of the report.",
    "parameters": REPORT_SCHEMA}}]
# strict: SGLang's structural tag then holds the arguments to the schema (without it, only the call's format)
STRICT_TOOLS = [{"type": "function", "function": dict(TOOLS[0]["function"], strict=True)}]
ASK = ("\n\nCall submit_report. Write a detailed summary of several paragraphs, list every risk you can find, score the "
       "report from 1 to 10, and say whether it should be escalated.")


def _messages(prompts, i):
    msgs = [dict(m) for m in prompts[i % len(prompts)]]
    msgs[-1]["content"] += ASK
    return msgs


def _body(model, messages, kind, max_tokens, stream, sampling, rid=None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": stream, **sampling}
    if rid:
        body["rid"] = rid
    if kind in ("tool", "strict"):
        body["tools"] = TOOLS if kind == "tool" else STRICT_TOOLS
        body["tool_choice"] = {"type": "function", "function": {"name": "submit_report"}}
    elif kind == "json":
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "report", "schema": REPORT_SCHEMA}}
    if stream:
        body["stream_options"] = {"include_usage": True, "continuous_usage_stats": True}
    return body


def _post(url, body):
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    return conn.getresponse()


def _valid(args):
    try:
        obj = json.loads(args)
    except Exception as error:  # noqa: BLE001
        return f"not JSON: {error}"
    missing = [k for k in REPORT_SCHEMA["required"] if k not in obj]
    if missing:
        return f"missing {missing}"
    if not isinstance(obj["score"], int) or not isinstance(obj["escalate"], bool) or not isinstance(obj["risks"], list):
        return "wrong types"
    return "ok"


ENUM_SCHEMA = {"type": "object", "properties": {"animal": {"type": "string", "enum": ["zebra", "quokka"]},
                                               "legs": {"type": "integer"}},
               "required": ["animal", "legs"], "additionalProperties": False}


def check(a, prompts, sampling):
    out = []
    # a schema the model would not follow unprompted: only a working mask gives {"animal": "zebra"|"quokka", ...}
    body = {"model": a.model, "max_tokens": 40, "stream": False, **sampling,
            "messages": [{"role": "user", "content": "Name your favourite bird. Answer in one word."}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": ENUM_SCHEMA}}}
    resp = _post(a.url, body)
    raw = resp.read()
    text = json.loads(raw)["choices"][0]["message"].get("content") if resp.status == 200 else raw[:300]
    try:
        obj = json.loads(text)
        ok = obj.get("animal") in ("zebra", "quokka") and isinstance(obj.get("legs"), int) and len(obj) == 2
    except Exception:  # noqa: BLE001
        ok = False
    print(f"CHECK enum: {'ok' if ok else 'VIOLATED'} {text!r:.200}")
    out.append({"kind": "enum", "verdict": "ok" if ok else "violated", "text": text})
    for kind in ("tool", "strict", "json"):
        for i in range(a.check_requests):
            resp = _post(a.url, _body(a.model, _messages(prompts, i), kind, a.check_tokens, False, sampling))
            raw = resp.read()
            if resp.status != 200:
                print(f"CHECK {kind} {i}: HTTP {resp.status} {raw[:300]!r}")
                out.append({"kind": kind, "i": i, "error": raw[:500].decode(errors="replace")})
                continue
            r = json.loads(raw)
            msg = r["choices"][0]["message"]
            if kind in ("tool", "strict"):
                calls = msg.get("tool_calls") or []
                text = calls[0]["function"]["arguments"] if calls else ""
                name = calls[0]["function"]["name"] if calls else None
            else:
                text, name = msg.get("content") or "", None
            verdict = _valid(text) if (kind == "json" or name == "submit_report") else f"no tool call ({msg!r:.200})"
            n = r["usage"]["completion_tokens"]
            print(f"CHECK {kind} {i}: {verdict}, {n} tokens, finish={r['choices'][0]['finish_reason']}, "
                  f"head={text[:80]!r}")
            out.append({"kind": kind, "i": i, "verdict": verdict, "tokens": n, "text": text})
    good = sum(1 for o in out if o.get("verdict") == "ok")
    print(f"CHECK summary: {good}/{len(out)} valid")
    if a.dump:
        with open(a.dump, "w") as f:
            json.dump(out, f, indent=1)


def _chunk_kind(chunk):
    choices = chunk.get("choices") or []
    if not choices:
        return "usage" if chunk.get("usage") else "other"
    d = choices[0].get("delta") or {}
    if d.get("tool_calls"):
        return "name" if any((c.get("function") or {}).get("name") for c in d["tool_calls"]) else "args"
    if d.get("content"):
        return "content"
    if d.get("role"):
        return "role"
    return "finish" if choices[0].get("finish_reason") else "other"


def _stream(url, body, rows=None):
    """One streamed request: (events, answer). events: (kind, wall ns, completion tokens so far) per chunk, after
    ("send", ns) and ("headers", ns); answer: the streamed tool call (name and arguments) or content."""
    rid = body.get("rid", "")
    ev = [("send", time.time_ns(), 0)]
    resp = _post(url, body)
    ev.append(("headers", time.time_ns(), 0))
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
    name, args, content, n = None, "", "", 0
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        now = time.time_ns()
        chunk = json.loads(data)
        if chunk.get("usage"):
            n = chunk["usage"].get("completion_tokens", n)
        ev.append((_chunk_kind(chunk), now, n))
        for ch in chunk.get("choices") or []:
            d = ch.get("delta") or {}
            content += d.get("content") or ""
            for call in d.get("tool_calls") or []:
                f = call.get("function") or {}
                name = f.get("name") or name
                args += f.get("arguments") or ""
    ev.append(("done", time.time_ns(), n))
    if rows is not None:
        rows.extend(f"{rid}\tc_{k}\t{t}\t{c}" for k, t, c in ev)
    return ev, {"name": name, "arguments": args, "content": content, "tokens": n}


def _first(ev, kinds):
    return next((t for k, t, _ in ev if k in kinds), None)


def _stream_one(a, messages, sampling, rid=None):
    ev, ans = _stream(a.url, _body(a.model, messages, "tool", a.bench_tokens, True, sampling, rid=rid))
    t0 = ev[0][1]
    first = _first(ev, ("name", "args", "content"))
    args = _first(ev, ("args",))
    last = max((t for k, t, _ in ev if k in ("name", "args", "content")), default=None)
    n = ans["tokens"]
    ttft = (first - t0) / 1e9 if first else float("nan")
    ttfa = (args - t0) / 1e9 if args else float("nan")
    tps = (n - 1) / ((last - first) / 1e9) if first and last and last > first and n > 1 else float("nan")
    return ttft, tps, n, ttfa


def bench(a, prompts, sampling):
    start = a.prompt_base
    for c in a.concurrency:
        results, lock, errors = [], threading.Lock(), []
        counter = [start]
        start += a.rounds * c

        def stream(k):
            if a.stagger:
                time.sleep(k * 0.35)
            for _ in range(a.rounds):
                with lock:
                    i = counter[0]
                    counter[0] += 1
                try:
                    rid = f"{a.rid_prefix}b{c}-{i}-{time.time_ns()}" if a.rid_prefix else None
                    r = _stream_one(a, _messages(prompts, i), sampling, rid=rid)
                except Exception as error:  # noqa: BLE001
                    with lock:
                        errors.append(repr(error)[:200])
                    continue
                with lock:
                    results.append(r)

        threads = [threading.Thread(target=stream, args=(k,)) for k in range(c)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        ttft = sorted(r[0] for r in results)
        tps = sorted(r[1] for r in results)
        toks = [r[2] for r in results]
        if not results:
            print(f"BENCH tool C={c}: no results, errors={errors[:3]}")
            continue
        p90 = lambda v: v[min(len(v) - 1, int(0.9 * len(v)))]  # noqa: E731
        ttfa = sorted(r[3] for r in results)
        label = f" [{a.rid_prefix or 'default'}]" if a.rid_prefix else ""
        print(f"BENCH tool{label} C={c}: n={len(results)} errors={len(errors)} ttft_p50_ms={1000 * statistics.median(ttft):.1f} "
              f"ttft_p90_ms={1000 * p90(ttft):.1f} first_args_p50_ms={1000 * statistics.median(ttfa):.1f} "
              f"tps_p50={statistics.median(tps):.1f} tps_p10={tps[len(tps) // 10]:.1f} "
              f"tokens_p50={statistics.median(toks):.0f} agg_tps={sum(toks) / wall:.1f}")
        if errors:
            print(f"BENCH errors: {errors[:3]}")


def trace(a, prompts, sampling):
    """1 stream, one request at a time: a forced tool call, the same with rid noearly- (the parser's own timing), and
    plain chat on the same prompt; the client's rows go to --trace-out for scripts/tft_trace_summary.py."""
    rows = []
    for i in range(a.trace_requests):
        msgs = _messages(prompts, 2000 + i)
        for tag, kind in (("tool", "tool"), ("noearly", "tool"), ("chat", "chat")):
            rid = (f"noearly-tft-tool-{i}" if tag == "noearly" else f"tft-{tag}-{i}") + f"-{time.time_ns()}"
            body = _body(a.model, msgs, kind, a.trace_tokens, True, sampling, rid=rid)
            ev, _ = _stream(a.url, body, rows)
            t0 = ev[0][1]
            ms = lambda kinds: (lambda t: f"{(t - t0) / 1e6:.1f}" if t else "-")(_first(ev, kinds))  # noqa: E731
            print(f"TRACE {tag} {i}: role {ms(('role',))} ms, first delta {ms(('name', 'args', 'content'))} ms, "
                  f"first args {ms(('args',))} ms")
            time.sleep(0.3)
    with open(a.trace_out, "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"TRACE client rows: {a.trace_out} ({len(rows)})")


def gate(a, prompts, sampling):
    """The streamed tool call (name and arguments) with the early name equals the parser's own (rid noearly-) on the
    same requests, greedy and seeded topk_topp, and the greedy one equals the non-streamed answer."""
    bad = 0
    for i in range(a.check_requests):
        msgs = _messages(prompts, 3000 + i)
        for label, samp in (("greedy", {"temperature": 0}),
                            ("topk_topp", {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 1234 + i})):
            got = {}
            for side in ("early", "noearly"):
                rid = f"{'noearly-' if side == 'noearly' else ''}gate-{label}-{i}-{time.time_ns()}"
                _, ans = _stream(a.url, _body(a.model, msgs, "strict", a.check_tokens, True, samp, rid=rid))
                got[side] = (ans["name"], ans["arguments"])
            same = got["early"] == got["noearly"]
            line = f"GATE tool-stream {label} {i}: {'same' if same else 'DIFFER'} ({len(got['early'][1])} chars"
            if label == "greedy":
                resp = _post(a.url, _body(a.model, msgs, "strict", a.check_tokens, False, samp))
                msg = json.loads(resp.read())["choices"][0]["message"]
                calls = msg.get("tool_calls") or [{}]
                ns = (calls[0].get("function", {}).get("name"), calls[0].get("function", {}).get("arguments"))
                line += f"; non-streamed {'same' if ns == got['early'] else 'DIFFER'}"
                same = same and ns == got["early"]
            bad += 0 if same else 1
            print(line + ")")
    print(f"GATE tool-stream: {'PASS' if not bad else f'FAIL ({bad})'}")


def _flush(url):
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    conn.request("POST", "/flush_cache")
    resp = conn.getresponse()
    resp.read()
    return resp.status


def _diff(x, y):
    i = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), None)
    if i is None:
        return "same" if len(x) == len(y) else f"prefix (lengths {len(x)} / {len(y)})"
    return f"differ at char {i}: {x[max(0, i - 40):i + 40]!r} vs {y[max(0, i - 40):i + 40]!r}"


def gate_flush(a, prompts, sampling):
    """Greedy strict forced tool calls: flag-off twice with no cache flush, then with POST /flush_cache before every
    request flag-off, flag-off, flag-on and non-streamed; each compared with the first flushed flag-off."""
    bad = 0
    for i in range(a.check_requests):
        msgs = _messages(prompts, 3000 + i)
        greedy = {"temperature": 0}

        def streamed(side, flush):
            if flush:
                _flush(a.url)
            rid = f"{'noearly-' if side == 'off' else ''}gatef-{i}-{time.time_ns()}"
            _, ans = _stream(a.url, _body(a.model, msgs, "strict", a.check_tokens, True, greedy, rid=rid))
            return f"{ans['name']}|{ans['arguments']}"

        n1, n2 = streamed("off", False), streamed("off", False)
        f1, f2, on = streamed("off", True), streamed("off", True), streamed("on", True)
        _flush(a.url)
        msg = json.loads(_post(a.url, _body(a.model, msgs, "strict", a.check_tokens, False, greedy)).read())
        call = ((msg["choices"][0]["message"].get("tool_calls") or [{}])[0]).get("function", {})
        ns = f"{call.get('name')}|{call.get('arguments')}"
        print(f"GATEF {i} no flush off/off: {_diff(n1, n2)}")
        print(f"GATEF {i} flushed off/off: {_diff(f1, f2)}")
        print(f"GATEF {i} flushed on/off: {_diff(on, f1)}")
        print(f"GATEF {i} flushed non-streamed/off: {_diff(ns, f1)}")
        bad += 0 if on == f1 and ns == f1 else 1
    print(f"GATEF tool-stream with flushes: {'PASS' if not bad else f'FAIL ({bad})'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "bench", "trace", "gate", "gate-flush"])
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--chat-in", type=int, default=1200)
    p.add_argument("--check-requests", type=int, default=4)
    p.add_argument("--check-tokens", type=int, default=800)
    p.add_argument("--bench-tokens", type=int, default=400)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 6, 13])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--stagger", action="store_true")
    p.add_argument("--sampling", default="greedy", choices=["greedy", "topk_topp"])
    p.add_argument("--dump")
    p.add_argument("--rid-prefix", default="", help="bench: rid prefix (noearly- keeps the parser's name timing)")
    p.add_argument("--prompt-base", type=int, default=1000, help="bench: first prompt index (distinct per run)")
    p.add_argument("--trace-requests", type=int, default=5)
    p.add_argument("--trace-tokens", type=int, default=64)
    p.add_argument("--trace-out", default="/tmp/tft_trace/client.tsv")
    a = p.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    prompts = make_prompts(tok, a.chat_in, 1024, "g")
    sampling = ({"temperature": 0} if a.sampling == "greedy"
                else {"temperature": 0.7, "top_p": 0.8, "top_k": 20})
    {"check": check, "bench": bench, "trace": trace, "gate": gate, "gate-flush": gate_flush}[a.mode](a, prompts, sampling)


if __name__ == "__main__":
    main()
