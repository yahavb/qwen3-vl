"""Image input against a running OpenAI-compatible server: the answer gate and the latency / throughput sweep.

  gate : the fixed image + prompt (vision_prompt.py), greedy, --runs times; prints the answer and its token count,
         checks the runs are identical, and with --reference compares the answer with the CPU reference's
         (qwen3_vl_hf_reference.py) word for word: MATCH, or the first differing word.
  compare: a gate's --dump against --reference, offline (the reference runs on the host after the server stops).
  bench: --concurrency C streams, each sending --requests requests one after another with the image + prompt,
         ignore_eos for a fixed --max-tokens; per request TTFT and decode tok/s, per sweep the medians and the
         aggregate output tok/s (all output tokens / wall time). --text-only sends the same text without the image.

    python scripts/sglang_vision_client.py gate --url http://127.0.0.1:30000 --model Qwen3-VL-30B-A3B --runs 3
    python scripts/sglang_vision_client.py bench --concurrency 1 6 13 --requests 3 --max-tokens 256
"""
import argparse
import concurrent.futures
import itertools
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision_prompt  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["gate", "gate-batch", "bench", "compare"])
p.add_argument("--url", default="http://127.0.0.1:30000")
p.add_argument("--model", default="Qwen3-VL-30B-A3B")
p.add_argument("--max-tokens", type=int, default=None)
p.add_argument("--runs", type=int, default=3)
p.add_argument("--reference", default="")
p.add_argument("--dump", default="")
p.add_argument("--concurrency", type=int, nargs="+", default=[1])
p.add_argument("--requests", type=int, default=3)
p.add_argument("--text-only", action="store_true")
p.add_argument("--warm", action="store_true", help="bench: repeat the same prompt (prefix-cache hits); default cold")
p.add_argument("--pad-words", type=int, default=0, help="bench --text-only: words added to match an image prompt")
p.add_argument("--label", default="sglang")
args = p.parse_args()


_NONCE = itertools.count()
_VIDEO_NONCE = itertools.count()


def messages(with_image=True, cold=False, pad_words=0):
    """cold: a unique system line first, so the server's prefix cache shares nothing with an earlier request (the
    template puts the image right after the user turn's start). pad_words: extra text words (a text-only request
    padded to an image request's token count)."""
    text = vision_prompt.text() if not pad_words else ("word " * pad_words) + vision_prompt.text()
    content = [{"type": "text", "text": text}]
    if with_image and vision_prompt.VIDEO:
        # VISION_VIDEO: the clip as a video_url (cold: a re-encoded variant with other pixels)
        url = vision_prompt.video_variant_data_url(next(_VIDEO_NONCE)) if cold else vision_prompt.video_data_url()
        content.insert(0, {"type": "video_url", "video_url": {"url": url}})
    elif with_image:
        url = vision_prompt.variant_data_url(next(_NONCE)) if cold else vision_prompt.image_data_url()
        content.insert(0, {"type": "image_url", "image_url": {"url": url}})
    out = [{"role": "user", "content": content}]
    if cold:
        out.insert(0, {"role": "system", "content": f"Request {os.getpid()}-{next(_NONCE)}-{time.time_ns()}."})
    return out


def ask(max_tokens, with_image=True, ignore_eos=False, cold=False, pad_words=0):
    body = {"model": args.model, "temperature": 0.0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "messages": messages(with_image, cold, pad_words)}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(f"{args.url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, first, content, usage = time.time(), None, [], {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            if not d.get("choices"):
                continue
            c = d["choices"][0].get("delta", {}).get("content")
            if c:
                first = first or time.time()
                content.append(c)
    t1 = time.time()
    n = int(usage.get("completion_tokens") or 0)
    ttft = (first or t1) - t0
    tps = (n - 1) / (t1 - first) if first and n > 1 and t1 > first else 0.0
    return {"answer": "".join(content), "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": n,
            "ttft_s": ttft, "decode_tok_s": tps, "e2e_s": t1 - t0, "t0": t0, "t1": t1}


def first_difference(a: str, b: str):
    wa, wb = a.split(), b.split()
    for i, (x, y) in enumerate(zip(wa, wb)):
        if x != y:
            return i, x, y
    return (None if len(wa) == len(wb) else min(len(wa), len(wb))), None, None


def flush_cache():
    """SGLang's /flush_cache (the radix tree and the vision cache's keys go with it): the next request prefills its
    whole prompt, as the first one did."""
    with urllib.request.urlopen(urllib.request.Request(f"{args.url}/flush_cache", data=b"", method="POST"),
                                timeout=60) as r:
        r.read()


def gate():
    """--runs cold runs, the prefix cache flushed before each, so each run is the same computation: identical answers
    are the determinism check. Then one run on the cached prefix, a different computation (its last tokens prefill in
    a smaller chunk), whose agreement with the cold answer is reported and not gated: it may differ at a near-tie."""
    if vision_prompt.VIDEO:
        print(f"VIDEO {vision_prompt.VIDEO} sha256={vision_prompt.video_sha256()}")
    else:
        print(f"IMAGE {vision_prompt.IMAGE} sha256={vision_prompt.image_sha256()}")
    runs = []
    for i in range(args.runs):
        flush_cache()
        r = ask(args.max_tokens or 128)
        runs.append(r)
        print(f"TIMING {args.label} gate{i + 1} (cold): prompt_tokens={r['prompt_tokens']} completion_tokens="
              f"{r['completion_tokens']} ttft_s={r['ttft_s']:.3f} decode_tok_s={r['decode_tok_s']:.2f}")
    print(f"   answer: {runs[0]['answer']!r}")
    same = len({r["answer"] for r in runs}) == 1
    print(f"GATE greedy repeat over {len(runs)} cold runs: {'PASS (identical)' if same else 'FAIL (answers differ)'}")
    cached = ask(args.max_tokens or 128)
    print(f"TIMING {args.label} gate cached prefix: ttft_s={cached['ttft_s']:.3f}")
    idx, x, y = first_difference(runs[0]["answer"], cached["answer"])
    print("GATE INFO cached prefix vs cold: " + ("identical" if idx is None else
                                                 f"differ at word {idx}: cold {x!r}, cached {y!r}"))
    ok = same
    if args.reference:
        ref = json.load(open(args.reference))
        idx, x, y = first_difference(ref["answer"], runs[0]["answer"])
        n_ref = len(ref["answer"].split())
        if idx is None:
            print(f"GATE vs CPU reference ({ref.get('dtype')}): MATCH ({n_ref} words)")
        else:
            ok = False
            print(f"GATE vs CPU reference ({ref.get('dtype')}): DIFFER at word {idx} of {n_ref}: reference {x!r}, "
                  f"server {y!r}")
            print(f"   reference: {ref['answer']!r}")
    if args.dump:
        json.dump(runs, open(args.dump, "w"), indent=1)
    print(f"GATE {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def gate_batch():
    """The gate prompt alone (prefix cache flushed), then --concurrency[0] identical greedy requests at once (decode
    batches of that size), each answer compared with the alone one. Not gating: a near-tie may flip under batching."""
    n = args.concurrency[0]
    flush_cache()
    alone = ask(args.max_tokens or 128)
    flush_cache()
    with concurrent.futures.ThreadPoolExecutor(n) as ex:
        batch = list(ex.map(lambda _: ask(args.max_tokens or 128), range(n)))
    same = 0
    for i, r in enumerate(batch):
        idx, x, y = first_difference(alone["answer"], r["answer"])
        same += idx is None
        print(f"GATEBATCH {args.label} request {i}: " + ("identical" if idx is None else
                                                          f"differ at word {idx}: alone {x!r}, batched {y!r}"))
    print(f"   alone answer: {alone['answer']!r}")
    print(f"GATEBATCH {args.label} C={n}: {same}/{n} identical to the 1-stream answer, "
          f"{len({r['answer'] for r in batch})} distinct batched answers")
    if args.dump:
        json.dump({"alone": alone, "batch": batch}, open(args.dump, "w"), indent=1)
    return 0


def bench():
    max_tokens = args.max_tokens or 256
    with_image = not args.text_only
    cold = not args.warm
    kind = (("video" if vision_prompt.VIDEO else "image") if with_image else "text-only") + (
        "" if cold else " (prefix-cached)")
    if with_image and cold and vision_prompt.VIDEO:
        for k in range(sum(args.concurrency) * args.requests + 2):
            vision_prompt.video_variant_data_url(k)  # the re-encodes before the clock starts
    ask(16, with_image, cold=cold, pad_words=args.pad_words)  # warm the path once
    for c in args.concurrency:
        results, lock = [], threading.Lock()

        def stream():
            for _ in range(args.requests):
                r = ask(max_tokens, with_image, ignore_eos=True, cold=cold, pad_words=args.pad_words)
                with lock:
                    results.append(r)

        threads = [threading.Thread(target=stream) for _ in range(c)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.time() - t0
        out = sum(r["completion_tokens"] for r in results)
        ttft = statistics.median(r["ttft_s"] for r in results)
        tps = statistics.median(r["decode_tok_s"] for r in results)
        print(f"BENCH {args.label} {kind} C={c}: requests={len(results)} prompt_tokens={results[0]['prompt_tokens']} "
              f"max_tokens={max_tokens} ttft_median_s={ttft:.3f} ttft_max_s={max(r['ttft_s'] for r in results):.3f} "
              f"per_stream_decode_tok_s={tps:.2f} aggregate_output_tok_s={out / wall:.2f} wall_s={wall:.1f}")
    return 0


def compare():
    """--dump (a gate's saved runs) against --reference, offline: the reference runs after the server stops."""
    runs, ref = json.load(open(args.dump)), json.load(open(args.reference))
    idx, x, y = first_difference(ref["answer"], runs[0]["answer"])
    n_ref = len(ref["answer"].split())
    print(f"   server   : {runs[0]['answer']!r}")
    print(f"   reference: {ref['answer']!r}")
    if idx is None:
        print(f"GATE vs CPU reference ({ref.get('dtype')}): MATCH ({n_ref} words; prompt_tokens server "
              f"{runs[0]['prompt_tokens']} reference {ref.get('prompt_tokens')})")
        return 0
    print(f"GATE vs CPU reference ({ref.get('dtype')}): DIFFER at word {idx} of {n_ref}: reference {x!r}, server {y!r} "
          f"(prompt_tokens server {runs[0]['prompt_tokens']} reference {ref.get('prompt_tokens')})")
    return 1


sys.exit({"gate": gate, "gate-batch": gate_batch, "bench": bench, "compare": compare}[args.mode]())
