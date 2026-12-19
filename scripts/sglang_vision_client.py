"""Image input against a running OpenAI-compatible server: the answer gate and the latency / throughput sweep.

  gate : the fixed image + prompt (vision_prompt.py), greedy, --runs times; prints the answer and its token count,
         checks the runs are identical, and with --reference compares the answer with the CPU reference's
         (qwen3_vl_hf_reference.py) word for word: MATCH, or the first differing word.
  compare: a gate's --dump against --reference, offline (the reference runs on the host after the server stops).
  teacher: the CPU reference's answer (--reference, from qwen3_vl_hf_reference.py --prompt <name>) teacher-forced
         through the server: at each answer token, does the server's greedy pick equal the reference token, and the
         reference token's log-probability under the server. Every config is scored on the SAME tokens, so its
         cross-entropy compares like for like. The plugin refuses prompt (input-token) logprobs, so the answer is
         forced in segments: /generate on the prompt + the reference's first j tokens, greedy, return_logprob, for the
         rest of the answer; the server's own decode follows the reference until the first token where it picks
         another one (a disagreement, its pick's logprob recorded), and the next segment restarts after that token.
         Requests = disagreements + 1. The device sampler returns no logprob for a token it did not pick, so at a
         disagreement the reference token's logprob is known only when --top-logprobs (at most the launch's
         SGLANG_NEURON_MAX_TOP_LOGPROBS) lists it; otherwise -logprob(pick) stands in, a lower bound, and ce_bound
         counts those tokens. Prints TEACHER <label> prompt=<name> tokens=N agree=a/N ce=x; --dump writes every token.
  bench: --concurrency C streams, each sending --requests requests one after another with the image + prompt,
         ignore_eos for a fixed --max-tokens; per request TTFT and decode tok/s, per sweep the medians and the
         aggregate output tok/s (all output tokens / wall time). --text-only sends the same text without the image.

    python scripts/sglang_vision_client.py gate --url http://127.0.0.1:30000 --model Qwen3-VL-30B-A3B --runs 3
    python scripts/sglang_vision_client.py bench --concurrency 1 6 13 --requests 3 --max-tokens 256
    python scripts/sglang_vision_client.py teacher --reference /cache/reference/text_tool_call_fp32.json \
        --tokenizer $MODEL_DIR --dump /tmp/teacher_text_tool_call.json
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
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_prompts  # noqa: E402
import vision_prompt  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["gate", "gate-batch", "bench", "compare", "teacher"])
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
p.add_argument("--tokenizer", default="", help="teacher, image prompt: the model dir, to write the answer prefix as text")
p.add_argument("--top-logprobs", type=int, default=0, help="teacher: top logprobs a token (<= the server's cap)")
p.add_argument("--no-flush", action="store_true", help="teacher: keep the prefix cache between segments")
args = p.parse_args()


_NONCE = itertools.count()


def messages(with_image=True, cold=False, pad_words=0):
    """cold: a unique system line first, so the server's prefix cache shares nothing with an earlier request (the
    template puts the image right after the user turn's start). pad_words: extra text words (a text-only request
    padded to an image request's token count)."""
    text = vision_prompt.text() if not pad_words else ("word " * pad_words) + vision_prompt.text()
    content = [{"type": "text", "text": text}]
    if with_image:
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
    kind = ("image" if with_image else "text-only") + ("" if cold else " (prefix-cached)")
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


def _entry(e):
    """(logprob, token_id) of one SGLang logprob entry: [logprob, id, text-or-None]."""
    return float(e[0]), int(e[1])


def teacher_force(ref_ids, run_segment):
    """Teacher-force ref_ids through a greedy server in segments. run_segment(j) sends the prompt + ref_ids[:j] and
    returns the server's continuation as (logprob, token_id, top) per token, top a list of (logprob, token_id) (may be
    empty). Returns one row per reference position and the number of segments sent."""
    rows, j, segments = [], 0, 0
    while j < len(ref_ids):
        out = run_segment(j)
        segments += 1
        if not out:
            raise RuntimeError(f"the server returned no token for the segment at position {j}")
        for lp, tid, top in out:
            pos = len(rows)
            ref = ref_ids[pos]
            row = {"index": pos, "ref": ref, "server": tid, "server_logprob": lp, "agree": tid == ref}
            if tid == ref:
                row["ref_logprob"] = lp
            else:
                row["ref_logprob"] = next((t_lp for t_lp, t_id in top if t_id == ref), None)
            rows.append(row)
            if tid != ref or len(rows) == len(ref_ids):
                break
        j = len(rows)
    return rows, segments


def teacher_summary(rows):
    n = len(rows)
    agree = sum(r["agree"] for r in rows)
    # unknown reference logprob (a disagreement not in the top list): -logprob(server pick) <= -logprob(reference)
    nll = [-(r["ref_logprob"] if r["ref_logprob"] is not None else r["server_logprob"]) for r in rows]
    bound = sum(r["ref_logprob"] is None for r in rows)
    return {"tokens": n, "agree": agree, "ce": sum(nll) / max(1, n), "ce_bound_tokens": bound}


def generate(body):
    req = urllib.request.Request(f"{args.url}/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"/generate HTTP {e.code}: {e.read()[:500]!r}") from None
    return out[0] if isinstance(out, list) else out


def teacher():
    ref = json.load(open(args.reference))
    name = ref.get("prompt") or gate_prompts.image_name()
    if ref.get("prompt_digest") and ref["prompt_digest"] != gate_prompts.digest(name):
        print(f"TEACHER {args.label} prompt={name}: FAIL the reference was written for other content "
              f"(digest {ref['prompt_digest']} vs {gate_prompts.digest(name)}); regenerate it")
        return 1
    ref_ids, n_prompt = ref["token_ids"], int(ref["prompt_tokens"])
    image = bool(ref.get("image", True))
    tok = None
    if image:
        if ref.get("image_sha256") and ref["image_sha256"] != vision_prompt.image_sha256():
            print(f"TEACHER {args.label} prompt={name}: FAIL reference image {ref['image_sha256'][:12]} is not "
                  f"{vision_prompt.IMAGE} ({vision_prompt.image_sha256()[:12]})")
            return 1
        if not args.tokenizer:
            print(f"TEACHER {args.label} prompt={name}: FAIL an image prompt needs --tokenizer (the model dir)")
            return 1
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        n_text = len(tok(ref["prompt_text"], add_special_tokens=False)["input_ids"])
    sampling = {"temperature": 0.0, "skip_special_tokens": False}
    checks = []

    def run_segment(j):
        sp = dict(sampling, max_new_tokens=len(ref_ids) - j)
        body = {"sampling_params": sp, "return_logprob": True, "top_logprobs_num": args.top_logprobs}
        if image:
            # the server expands the one <|image_pad|> to the image's grid, as the chat path does
            prefix = tok.decode(ref_ids[:j], skip_special_tokens=False) if j else ""
            ids = tok(ref["prompt_text"] + prefix, add_special_tokens=False)["input_ids"]
            if len(ids) != n_text + j or (j and ids[-j:] != ref_ids[:j]):
                checks.append(f"position {j}: the answer prefix does not re-tokenize to the reference's tokens")
            body.update(text=ref["prompt_text"] + prefix, image_data=vision_prompt.image_data_url())
        else:
            body["input_ids"] = ref["prompt_ids"] + ref_ids[:j]
        if not args.no_flush:
            flush_cache()
        out = generate(body)
        meta = out.get("meta_info", {})
        if meta.get("prompt_tokens") is not None and int(meta["prompt_tokens"]) != n_prompt + j:
            checks.append(f"position {j}: server prompt_tokens {meta['prompt_tokens']}, expected {n_prompt + j}")
        lps = meta.get("output_token_logprobs") or []
        tops = meta.get("output_top_logprobs") or [None] * len(lps)
        return [(*_entry(e), [_entry(t) for t in (top or [])]) for e, top in zip(lps, tops)]

    t0 = time.time()
    rows, segments = teacher_force(ref_ids, run_segment)
    summ = teacher_summary(rows)
    n, ref_lp = summ["tokens"], ref.get("token_logprobs")
    ref_ce = f" ref_ce={-sum(ref_lp) / max(1, len(ref_lp)):.4f}" if ref_lp else ""
    print(f"TEACHER {args.label} prompt={name} tokens={n} agree={summ['agree']}/{n} ce={summ['ce']:.4f} "
          f"ce_bound={summ['ce_bound_tokens']}{ref_ce} segments={segments} wall_s={time.time() - t0:.1f}")
    tokname = (lambda i: repr(tok.decode([i]))) if tok else str
    for r in rows:
        if not r["agree"]:
            print(f"TEACHER   token {r['index']}: reference {tokname(r['ref'])}, server {tokname(r['server'])} "
                  f"(server logprob {r['server_logprob']:.3f}, reference "
                  f"{'%.3f' % r['ref_logprob'] if r['ref_logprob'] is not None else 'not returned'})")
    for c in checks:
        print(f"TEACHER   WARNING {c}")
    if args.dump:
        json.dump({"prompt": name, "label": args.label, "reference": args.reference, "reference_dtype": ref.get("dtype"),
                   **summ, "segments": segments, "checks": checks, "rows": rows}, open(args.dump, "w"), indent=1)
    return 1 if checks else 0


if __name__ == "__main__":
    sys.exit({"teacher": teacher, "gate": gate, "gate-batch": gate_batch, "bench": bench, "compare": compare}[args.mode]())
