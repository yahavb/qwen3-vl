"""Offline n-gram (prompt lookup) speculative acceptance on saved greedy outputs.

For each output, at each verify step the draft is the k tokens that followed the most recent earlier occurrence of
the longest suffix (up to --max-n tokens, at least 1) of prompt + output so far; the accepted length is the longest
draft prefix equal to the real next tokens, and the step emits accepted + 1 tokens. Prints the mean tokens a verify
step and the mean accepted draft tokens for each k, per kind.
Inputs: --grammar (sglang_grammar_bench.py check --dump; tool/strict/json kinds, prompts rebuilt with make_prompts,
in order i = 0, 1, ...), --chat (a vision gate bench json with "alone"/"batch" answers to vision_prompt.text()).
Usage: ngram_accept.py --tokenizer DIR --grammar g.json --chat c.json"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sglang_grammar_bench import ASK, REPORT_SCHEMA, TOOLS  # noqa: E402
from sglang_traffic_bench import make_prompts  # noqa: E402


def walk_simple(ctx, out, k, max_n):
    """Plain O(L * max_n) prompt lookup: search backwards for the suffix's most recent earlier occurrence."""
    seq = ids(ctx)
    t, steps, acc = 0, 0, 0
    while t < len(out):
        draft = []
        L = len(seq)
        for n in range(min(max_n, L - 1), 0, -1):
            suf = seq[L - n:]
            for j in range(L - n - 1, -1, -1):
                if seq[j:j + n] == suf:
                    draft = seq[j + n:j + n + k]
                    break
            if draft:
                break
        a = 0
        while a < len(draft) and t + a < len(out) and draft[a] == out[t + a]:
            a += 1
        emit = min(a + 1, len(out) - t)
        seq.extend(out[t:t + emit])
        t += emit
        steps += 1
        acc += a
    return steps, acc


def ids(x):
    """apply_chat_template's token ids: a list, or the input_ids of the BatchEncoding newer transformers return."""
    x = x["input_ids"] if hasattr(x, "keys") else x
    return list(x[0] if x and isinstance(x[0], list) else x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--grammar")
    p.add_argument("--chat")
    p.add_argument("--max-n", type=int, default=4)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    samples = []
    if a.grammar:
        prompts = make_prompts(tok, 1200, 1024, "g")
        idx = {}
        for o in json.load(open(a.grammar)):
            kind, text = o.get("kind"), o.get("text") or ""
            if kind not in ("tool", "strict", "json"):
                continue
            i = o.get("i", idx.get(kind, 0))
            idx[kind] = i + 1
            if len(text) < 50:
                continue
            msgs = [dict(m) for m in prompts[i % len(prompts)]]
            msgs[-1]["content"] += ASK
            if kind == "json":
                ctx = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
                out_text = text
            else:
                ctx = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=True, add_generation_prompt=True)
                out_text = '<tool_call>\n{"name": "submit_report", "arguments": ' + text + "}\n</tool_call>"
            samples.append(("tool" if kind in ("tool", "strict") else "json", ids(ctx),
                            tok(out_text, add_special_tokens=False)["input_ids"]))
    if a.chat:
        import vision_prompt
        d = json.load(open(a.chat))
        ctx = tok.apply_chat_template([{"role": "user", "content": vision_prompt.text()}], tokenize=True,
                                      add_generation_prompt=True)
        for key in ("alone", "batch"):
            v = d.get(key)
            for o in (v if isinstance(v, list) else [v]):
                if isinstance(o, dict) and o.get("answer"):
                    samples.append(("chat", ids(ctx), tok(o["answer"], add_special_tokens=False)["input_ids"]))
    for kind in ("tool", "json", "chat"):
        S = [s for s in samples if s[0] == kind]
        if not S:
            continue
        print(f"NGRAM {kind}: {len(S)} outputs, output tokens median {statistics.median(len(s[2]) for s in S)}, "
              f"prompt tokens median {statistics.median(len(s[1]) for s in S)}", flush=True)
        for k in (2, 4, 8):
            st = ac = n = 0
            for _, ctx, out in S:
                s_, a_ = walk_simple(ctx, out, k, a.max_n)
                st += s_
                ac += a_
                n += len(out)
            print(f"NGRAM {kind} k={k}: {n / st:.3f} tokens a verify step, {ac / st:.3f} accepted draft tokens a step "
                  f"({ac / (st * k):.1%} of the draft)", flush=True)


if __name__ == "__main__":
    main()
