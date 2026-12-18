"""Correctness check of the plugin's segmented prefill attention (sglang_neuron/ops/attention/attention_segmented_cte.py,
nkilib attention_segmented_cte) at query rows other than the prior-KV segment tile, against its own CPU reference
(_torch_segmented_attention, fp32), at one Qwen3-VL-30B-A3B TP16 rank's shapes: 2 query heads, 1 KV head, head_dim
128, page 128, a 32-page block table (context 4096).

Cases are (query rows T, prior segment tile). (2048, 2048) is the served bucket, the control; (1536, 512) is a
1536-row bucket over a power-of-two prior tile. Each case is one compiled graph; the prior length is a runtime input,
swept over whole pages. Prints per (case, prior) the max abs error and the error relative to the reference's RMS.
"""
import os
import time

import torch

import torch_neuronx  # noqa: F401
from sglang_neuron.backend import stack
from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS, _NO_EAGER_FALLBACK
from sglang_neuron.ops.attention import attention_segmented_cte as seg

NQ, NKV, D, PAGE, BLOCKS, PAGES = 2, 1, 128, 128, 32, 40
CASES = [tuple(int(v) for v in c.split("x")) for c in os.environ.get("SEG_CASES", "2048x2048,1536x512").split(",")]
PRIORS = [int(p) for p in os.environ.get("SEG_PRIORS", "0,128,512,640,1024,1408,2048").split(",")]
dev = torch.device("neuron", 0)
scale = D ** -0.5


def run_case(T, tile):
    def attn(q, k, v, bt, prior):
        return seg.segmented_attention(q, k_cache=k, v_cache=v, block_tables=bt, prior_tokens=prior, block_size=PAGE,
                                       kv_segment_size=tile, scale=scale, sliding_window=None, sink=None)

    fn = torch.compile(attn, backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                       options=dict(_NO_EAGER_FALLBACK))
    g = torch.Generator().manual_seed(T + tile)
    q = (torch.randn(NQ, T, D, generator=g)).to(torch.bfloat16)
    k = (torch.randn(PAGES, NKV, PAGE, D, generator=g)).to(torch.bfloat16)
    v = (torch.randn(PAGES, NKV, PAGE, D, generator=g)).to(torch.bfloat16)
    # a shuffled page order, as a real block table
    order = torch.randperm(PAGES, generator=g)[:BLOCKS].to(torch.int32).reshape(1, BLOCKS)
    qd, kd, vd, btd = (t.to(dev) for t in (q, k, v, order))
    for prior in PRIORS:
        if prior + T > BLOCKS * PAGE:
            continue
        pt = torch.tensor([[prior]], dtype=torch.int32)
        t0 = time.time()
        with stack.compile_scope(COMPILER_ARGS):
            out = fn(qd, kd, vd, btd, pt.to(dev)).cpu().float()
        ref = seg._torch_segmented_attention(q.float(), k.float(), v.float(), order, pt, PAGE, scale, None, None)
        err = (out - ref).abs()
        rel = (err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        print(f"SEGCHECK T={T} tile={tile} prior={prior}: max_abs={err.max().item():.4f} rel_rms={rel:.5f} "
              f"({time.time() - t0:.1f}s)", flush=True)


for T, tile in CASES:
    try:
        run_case(T, tile)
    except Exception as e:  # report and go on to the next case
        print(f"SEGCHECK T={T} tile={tile}: FAILED {type(e).__name__}: {str(e)[:800]}", flush=True)
print("SEGCHECK DONE", flush=True)
