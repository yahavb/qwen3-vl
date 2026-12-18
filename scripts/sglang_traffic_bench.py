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
import os
import statistics
import threading
import time
import urllib.parse

FILLER = ("The quarterly operations review covered supply logistics, regional demand, staffing plans, vendor "
          "contracts, safety incidents, and customer feedback across every site. ")


_NONCE = f"{os.getpid()}-{time.time_ns() % 10**9}"

# --prompts topics: each request's body is a different shuffle of sentences from many unrelated subjects, so concurrent
# requests route to different experts as real traffic does (the filler prompts all route alike: 21.5 distinct experts
# per layer at batch 8 against 44.8 for different topics, which flatters any change that depends on routing)
TOPIC_SENTENCES = [
    "A heat pump moves heat from cold outdoor air into a house by compressing a refrigerant.",
    "The lighthouse keeper logged every passing ship by lamplight during the winter storms.",
    "Bread dough rises because yeast ferments sugars and releases carbon dioxide gas.",
    "The French Revolution began amid debt, food shortages, and anger at noble privilege.",
    "A train covering 120 kilometres in one and a half hours averages 80 kilometres an hour.",
    "To merge two sorted lists, walk both with two indices and always take the smaller head.",
    "Hamlet hesitates to avenge his father, and the delay brings ruin to the Danish court.",
    "Vaccines show the immune system a harmless piece of a pathogen so it can respond faster later.",
    "TCP retransmits lost packets in order, while UDP lets a video player skip late frames.",
    "Canberra was chosen as Australia's capital as a compromise between Sydney and Melbourne.",
    "Plants turn sunlight, water, and carbon dioxide into sugar and release oxygen.",
    "Marathon runners taper their training in the last weeks to arrive rested on race day.",
    "The sky looks blue because air scatters short blue wavelengths more than red ones.",
    "Bonds pay fixed interest, while stocks give a share of a company's profits and risk.",
    "Glaciers carve U-shaped valleys as they grind slowly over bedrock for thousands of years.",
    "In chess, controlling the centre early gives the pieces more room to move.",
    "A mortgage spreads the cost of a house over decades, with interest charged on the balance.",
    "Octopuses can change skin colour in a fraction of a second using pigment cells.",
    "The printing press made books cheaper and helped spread new ideas across Europe.",
    "Compound interest grows savings faster because interest is earned on past interest.",
    "Volcanoes form where molten rock rises through cracks in the Earth's crust.",
    "A good cover letter names the role, shows one concrete result, and stays under a page.",
    "Jazz musicians improvise over chord changes, trading solos around the band.",
    "Electric cars use regenerative braking to recover energy when slowing down.",
    "The Roman aqueducts carried water over long distances using a gentle downhill slope.",
    "Sourdough relies on wild yeast and lactic bacteria for its sour flavour.",
    "A binary search halves the range each step, so it needs about log two of n comparisons.",
    "Coral reefs bleach when warm water makes corals expel the algae that feed them.",
    "Shakespeare's sonnets follow fourteen lines with a closing rhyming couplet.",
    "Inflation erodes the buying power of cash held for a long time.",
    "Bees communicate the direction of flowers with a waggle dance inside the hive.",
    "The Silk Road linked China and the Mediterranean through a web of trading routes.",
]


def make_topic_prompts(tokenizer, n_tokens, count, tag, seed=0):
    """count chat messages of about n_tokens tokens, each a different shuffle of TOPIC_SENTENCES."""
    import random

    rng = random.Random(seed)
    out = []
    for i in range(count):
        head = f"Request {tag}-{_NONCE}-{i:05d}. Summarize the notes below and answer any question in them.\n"
        msgs = [{"role": "user", "content": head}]
        overhead = len(tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))
        sents = []
        while len(tokenizer(" ".join(sents))["input_ids"]) < n_tokens - overhead:
            sents.append(rng.choice(TOPIC_SENTENCES))
        body = tokenizer.decode(tokenizer(" ".join(sents))["input_ids"][: max(1, n_tokens - overhead)])
        out.append([{"role": "user", "content": head + body}])
    return out


def make_prompts(tokenizer, n_tokens, count, tag):
    """count distinct chat messages whose templated prompt is about n_tokens tokens."""
    base = tokenizer(FILLER * (n_tokens // 20 + 50))["input_ids"]
    out = []
    for i in range(count):
        # a per-process nonce: a prompt that repeats an earlier run's would hit the server's prefix cache
        head = f"Request {tag}-{_NONCE}-{i:05d}. Summarize the report below.\n"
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


def run_level(url, model, prompts, max_tokens, conc, rounds):
    results, errors, lock = [], [], threading.Lock()
    it = iter(prompts)

    def worker():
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
    ths = [threading.Thread(target=worker) for _ in range(conc)]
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
    ap.add_argument("--prompts", choices=["filler", "topics"], default="filler",
                    help="filler: one repeated report (routes alike); topics: shuffled sentences from many subjects")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    n = sum(a.concurrency) * a.rounds + 2
    mk = make_topic_prompts if a.prompts == "topics" else make_prompts
    chat_prompts = mk(tok, a.chat_in, n, "chat")
    mod_prompts = mk(tok, a.mod_in, n, "mod")

    # one request of each kind first, outside the measurement
    one_request(a.url, a.model, chat_prompts.pop(), 8)
    one_request(a.url, a.model, mod_prompts.pop(), 8)

    for c in a.concurrency:
        res, err, wall = run_level(a.url, a.model, chat_prompts, a.chat_out, c, a.rounds)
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
        res, err, wall = run_level(a.url, a.model, mod_prompts, a.mod_out, c, a.rounds)
        print(f"TRAFFIC {a.label} moderation conc={c} n={len(res)} err={len(err)} prompt_tokens={pct([r['prompt_tokens'] for r in res], 50)} "
              f"out_tokens={pct([r['tokens'] for r in res], 50)} e2e_p50={pct([r['e2e'] for r in res], 50):.3f} "
              f"e2e_p90={pct([r['e2e'] for r in res], 90):.3f} ttft_p50={pct([r['ttft'] for r in res], 50):.3f}", flush=True)
        for e in err[:3]:
            print(f"TRAFFIC {a.label} moderation conc={c} error: {e}", flush=True)


if __name__ == "__main__":
    main()
