"""Few-shot GSM8K over the OpenAI completions API, for any server (SGLang or vLLM): the same prompts, stops, answer
rule and scores as SGLang's `python3 -m sglang.test.few_shot_gsm8k` (5-shot from the first test questions, greedy,
512 new tokens, stop on "Question" / "Assistant:" / "<|separator|>", last integer of the answer), sent to
/v1/completions so both servers run the identical requests.

    python scripts/gsm8k_openai.py --url http://127.0.0.1:8000 --model Qwen3-VL-30B-A3B --num-questions 100
"""
import argparse
import ast
import concurrent.futures as cf
import json
import os
import re
import time
import urllib.request

INVALID = -9999999
URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:30000")
p.add_argument("--model", default="Qwen3-VL-30B-A3B")
p.add_argument("--num-questions", type=int, default=100)
p.add_argument("--num-shots", type=int, default=5)
p.add_argument("--max-new-tokens", type=int, default=512)
p.add_argument("--parallel", type=int, default=8)
p.add_argument("--data", default="/tmp/gsm8k_test.jsonl")
p.add_argument("--label", default="")
p.add_argument("--margins", action="store_true",
               help="send to SGLang's native /generate with output logprobs (server needs SGLANG_NEURON_MAX_TOP_LOGPROBS"
                    ">=2 on Neuron) and print MARGINS lines: per question the output token ids, the runner-up ids and "
                    "top-1 minus top-2 logprob per position, gzip+base64, for scripts/gsm8k_margins.py")
args = p.parse_args()

if not os.path.exists(args.data):
    urllib.request.urlretrieve(URL, args.data)
lines = [json.loads(x) for x in open(args.data)]


def example(i, answer):
    s = "Question: " + lines[i]["question"] + "\nAnswer:"
    return s + " " + lines[i]["answer"] if answer else s


def value(text):
    nums = re.findall(r"\d+", text.replace(",", ""))
    if not nums:
        return INVALID
    try:
        return ast.literal_eval(nums[-1])
    except SyntaxError:
        return INVALID


shots = "".join(example(i, True) + "\n\n" for i in range(args.num_shots))
labels = [value(lines[i]["answer"]) for i in range(args.num_questions)]


def ask_generate(i):
    body = {"text": shots + example(i, False), "return_logprob": True, "top_logprobs_num": 2,
            "sampling_params": {"max_new_tokens": args.max_new_tokens, "temperature": 0.0,
                                "stop": ["Question", "Assistant:", "<|separator|>"]}}
    req = urllib.request.Request(f"{args.url}/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    m = d["meta_info"]
    ids = [t[1] for t in m["output_token_logprobs"]]
    tops = m["output_top_logprobs"]
    alt = [t[1][1] if len(t) > 1 else -1 for t in tops]
    gap = [round(t[0][0] - t[1][0], 4) if len(t) > 1 else None for t in tops]
    margins[i] = {"ids": ids, "alt": alt, "gap": gap}
    return d["text"], int(m.get("completion_tokens", 0)), int(m.get("prompt_tokens", 0))


margins = {}


def ask(i):
    if args.margins:
        return ask_generate(i)
    body = {"model": args.model, "prompt": shots + example(i, False), "max_tokens": args.max_new_tokens,
            "temperature": 0.0, "stop": ["Question", "Assistant:", "<|separator|>"]}
    req = urllib.request.Request(f"{args.url}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    return d["choices"][0]["text"], int(d.get("usage", {}).get("completion_tokens", 0)), \
        int(d.get("usage", {}).get("prompt_tokens", 0))


t0 = time.perf_counter()
with cf.ThreadPoolExecutor(args.parallel) as ex:
    out = list(ex.map(ask, range(args.num_questions)))
latency = time.perf_counter() - t0
preds = [value(text) for text, _, _ in out]
acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
invalid = sum(p == INVALID for p in preds) / len(preds)
tokens = sum(n for _, n, _ in out)
print(f"GSM8K {args.label}: questions={len(labels)} prompt_tokens_max={max(n for _, _, n in out)}")
print(f"Accuracy: {acc:.3f}")
print(f"Invalid: {invalid:.3f}")
print(f"Latency: {latency:.3f} s")
print(f"Output throughput: {tokens / latency:.3f} token/s")
print("GSM8K_PREDS", json.dumps(preds))
if args.margins:
    import base64
    import gzip

    blob = base64.b64encode(gzip.compress(json.dumps([margins[i] for i in range(len(labels))]).encode())).decode()
    for k in range(0, len(blob), 8000):
        print(f"MARGINS {k // 8000} {blob[k:k + 8000]}")
    print(f"MARGINS END {-(-len(blob) // 8000)}")
