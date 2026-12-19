"""Customer-traffic benchmark for an OpenAI-compatible server (SGLang): streaming chat completions at fixed prompt and
output lengths, at several concurrency levels, closed loop (each stream sends its next request when the last ends).

Two request kinds, measured separately at each concurrency:
- chat: --chat-in prompt tokens, --chat-out output tokens (ignore_eos, so every request decodes the full length);
- moderation: --mod-in prompt tokens, --mod-out output tokens; end-to-end time per request.

Every prompt starts with a unique id line, so the server's prefix cache cannot serve one request's prompt from
another's. Per request: TTFT (send -> first content token), decode tok/s ((tokens - 1) / (last - first token)),
end-to-end. Per level: medians and p90, and how many requests meet the targets (--ttft-max, --tps-min).

Uses only the standard library plus the model's tokenizer (transformers) to size the prompts.

Example:
  python3 sglang_traffic_bench.py --url http://127.0.0.1:30000 --model M --tokenizer /path --concurrency 1 6 13
"""
import argparse
import http.client
import json
import statistics
import threading
import time
import urllib.parse

FILLER = ("The quarterly operations review covered supply logistics, regional demand, staffing plans, vendor "
          "contracts, safety incidents, and customer feedback across every site. ")


def make_prompts(tokenizer, n_tokens, count, tag):
    """count distinct chat messages whose templated prompt is about n_tokens tokens."""
    base = tokenizer(FILLER * (n_tokens // 20 + 50))["input_ids"]
    out = []
    for i in range(count):
        head = f"Request {tag}-{i:05d}. Summarize the report below.\n"
        msgs = [{"role": "user", "content": head}]
        overhead = len(tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))
        body = tokenizer.decode(base[: max(1, n_tokens - overhead)])
        msgs = [{"role": "user", "content": head + body}]
        out.append(msgs)
    return out


def one_request(url, model, messages, max_tokens):
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                       "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}})
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
    first = last = None
    n_chunks, usage = 0, None
    buf = b""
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
        ev = json.loads(data)
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                n_chunks += 1
    t_end = time.perf_counter()
    conn.close()
    toks = (usage or {}).get("completion_tokens") or n_chunks
    prompt = (usage or {}).get("prompt_tokens")
    ttft = (first - t0) if first else None
    tps = (toks - 1) / (last - first) if first and last and last > first and toks > 1 else None
    return {"ttft": ttft, "tps": tps, "e2e": t_end - t0, "tokens": toks, "prompt_tokens": prompt}


def run_level(url, model, prompts, max_tokens, conc, rounds, gap_s=0.0):
    """conc closed-loop streams, each sending rounds requests; stream i starts i * gap_s after the first (gap_s 0:
    all at once, so every round's prefills arrive together)."""
    results, errors, lock = [], [], threading.Lock()
    it = iter(prompts)

    def worker(i):
        time.sleep(i * gap_s)
        for _ in range(rounds):
            with lock:
                msgs = next(it)
            try:
                r = one_request(url, model, msgs, max_tokens)
                with lock:
                    results.append(r)
            except Exception as e:  # noqa: BLE001
                with lock:
                    errors.append(repr(e)[:200])

    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(conc)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return results, errors, time.perf_counter() - t0


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 6, 13])
    ap.add_argument("--chat-in", type=int, default=1200)
    ap.add_argument("--chat-out", type=int, default=400)
    ap.add_argument("--mod-in", type=int, default=500)
    ap.add_argument("--mod-out", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3, help="requests per stream at each level")
    ap.add_argument("--ttft-max", type=float, default=0.100)
    ap.add_argument("--tps-min", type=float, default=285.0)
    ap.add_argument("--label", default="sglang")
    ap.add_argument("--stagger", action="store_true",
                    help="spread the streams' starts evenly over one request's duration (measured at 1 stream before "
                         "the levels), so requests arrive spread out as in steady traffic instead of all at once")
    ap.add_argument("--mixed", action="store_true",
                    help="after each level c > 1, also run c - 1 chat streams with one moderation call after another "
                         "alongside, and report moderation end to end as one request among c in flight")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    n = sum(a.concurrency) * a.rounds + 4
    chat_prompts = make_prompts(tok, a.chat_in, 2 * n if a.mixed else n, "chat")
    mod_prompts = make_prompts(tok, a.mod_in, n + (80 * len(a.concurrency) if a.mixed else 0), "mod")

    # one request of each kind first, outside the measurement
    one_request(a.url, a.model, chat_prompts.pop(), 8)
    one_request(a.url, a.model, mod_prompts.pop(), 8)
    chat_s = mod_s = 0.0
    if a.stagger:
        chat_s = one_request(a.url, a.model, chat_prompts.pop(), a.chat_out)["e2e"]
        mod_s = one_request(a.url, a.model, mod_prompts.pop(), a.mod_out)["e2e"]
        print(f"TRAFFIC {a.label} stagger: one chat request {chat_s:.3f} s, one moderation {mod_s:.3f} s at 1 stream", flush=True)

    for c in a.concurrency:
        res, err, wall = run_level(a.url, a.model, chat_prompts, a.chat_out, c, a.rounds, chat_s / c)
        ttft = [r["ttft"] for r in res]
        tps = [r["tps"] for r in res]
        meet = sum(1 for r in res if r["ttft"] is not None and r["tps"] is not None
                   and r["ttft"] <= a.ttft_max and r["tps"] >= a.tps_min)
        agg = sum(r["tokens"] for r in res) / wall if wall else 0
        print(f"TRAFFIC {a.label} chat conc={c} n={len(res)} err={len(err)} prompt_tokens={pct([r['prompt_tokens'] for r in res], 50)} "
              f"out_tokens={pct([r['tokens'] for r in res], 50)} ttft_p50={pct(ttft, 50):.3f} ttft_p90={pct(ttft, 90):.3f} "
              f"decode_tps_p50={pct(tps, 50):.1f} decode_tps_p10={pct(tps, 10):.1f} aggregate_tps={agg:.1f} "
              f"meet(ttft<={a.ttft_max}s & tps>={a.tps_min})={meet}/{len(res)}", flush=True)
        for e in err[:3]:
            print(f"TRAFFIC {a.label} chat conc={c} error: {e}", flush=True)
        res, err, wall = run_level(a.url, a.model, mod_prompts, a.mod_out, c, a.rounds, mod_s / c)
        print(f"TRAFFIC {a.label} moderation conc={c} n={len(res)} err={len(err)} prompt_tokens={pct([r['prompt_tokens'] for r in res], 50)} "
              f"out_tokens={pct([r['tokens'] for r in res], 50)} e2e_p50={pct([r['e2e'] for r in res], 50):.3f} "
              f"e2e_p90={pct([r['e2e'] for r in res], 90):.3f} ttft_p50={pct([r['ttft'] for r in res], 50):.3f}", flush=True)
        for e in err[:3]:
            print(f"TRAFFIC {a.label} moderation conc={c} error: {e}", flush=True)
        if a.mixed and c > 1:
            mixed_level(a, chat_prompts, mod_prompts, c, chat_s)


def mixed_level(a, chat_prompts, mod_prompts, c, chat_s):
    """The customer's real mix: c - 1 chat streams decoding while one moderation call after another is sent, so each
    moderation call is measured as one request among c in flight (not c moderation calls arriving together)."""
    box = {}
    gap = chat_s / c if chat_s else 0.0

    def chat():
        box["chat"] = run_level(a.url, a.model, chat_prompts, a.chat_out, c - 1, a.rounds, gap)

    th = threading.Thread(target=chat)
    th.start()
    time.sleep(gap * (c - 1) + 0.5)  # every chat stream started and past its prefill
    mod, err = [], []
    while th.is_alive():
        try:
            mod.append(one_request(a.url, a.model, mod_prompts.pop(), a.mod_out))
        except Exception as e:  # noqa: BLE001
            err.append(repr(e)[:200])
        time.sleep(0.05)
    th.join()
    res, cerr, _ = box["chat"]
    print(f"TRAFFIC {a.label} mixed conc={c} (chat {c - 1} + moderation 1) moderation n={len(mod)} err={len(err)} "
          f"e2e_p50={pct([r['e2e'] for r in mod], 50):.3f} e2e_p90={pct([r['e2e'] for r in mod], 90):.3f} "
          f"ttft_p50={pct([r['ttft'] for r in mod], 50):.3f} decode_tps_p50={pct([r['tps'] for r in mod], 50):.1f}; "
          f"chat n={len(res)} err={len(cerr)} decode_tps_p50={pct([r['tps'] for r in res], 50):.1f} "
          f"ttft_p50={pct([r['ttft'] for r in res], 50):.3f}", flush=True)


if __name__ == "__main__":
    main()
