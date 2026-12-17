"""Kill test for a whole-model decode: the Qwen3.5 giga kernel's self-contained decode attention
(sglang_neuron/models/qwen35/kernels/giga/attn_decode.py attn_decode_tkg) at one Qwen3-VL-30B-A3B TP16 rank's decode
shapes (2 query heads, 1 KV head, head_dim 128, 1.4k tokens of history), on one logical NeuronCore.

LAYERS calls run chained inside ONE graph (each layer's output feeds the next layer's input, each with its own
weights and cache), so the per-layer time excludes the graph launch, the same way the served decode's profile counts
it. A 1-layer graph is timed as well; (T_L - T_1) / (L - 1) is the per-layer cost.
The served decode attention measured inside the decode graph's profile: attention_tkg + attention_block_tkg + qkv_tkg
+ output_projection_tkg = 36 us per layer (f39c9ab, the serve-window profile). Kill: >= 25 us per layer here.

The kernel computes Qwen3.5's gated, partial-RoPE attention (an output gate, 64 rotary dims, zero-centred norms), a
little more work than Qwen3-VL's; this times the structure, not Qwen3-VL's numerics.
"""
import json
import os
import statistics
import time

import torch

H, NQ, D, S, POS = 2048, 2, 128, 2048, 1400
LAYERS = int(os.environ.get("ATTN_LAYERS", "8"))
WINDOW, WINDOWS = 10, 7

import torch_neuronx  # noqa: F401
from sglang_neuron.backend import stack
from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS, _NO_EAGER_FALLBACK
from sglang_neuron.models.qwen35.kernels.giga.attn_decode import ROT, attn_decode_tkg

dev = torch.device("neuron", 0)
KERNEL = wrap_nki(attn_decode_tkg)


def layer_weights(g):
    w_qkv = (torch.randn(H, (NQ + 2) * D, generator=g) * 0.02).to(torch.bfloat16)
    q_norm = torch.zeros(1, D)
    k_norm = torch.zeros(1, D)
    w_gate = (torch.randn(128, H // 128, NQ * D, generator=g) * 0.02).to(torch.bfloat16)
    k_t = (torch.randn(1, D, S, generator=g) * 0.5).to(torch.bfloat16)
    v = (torch.randn(1, S, D, generator=g) * 0.5).to(torch.bfloat16)
    w_o = (torch.randn(NQ * D, H, generator=g) * 0.02).to(torch.bfloat16)
    return [w_qkv, q_norm, k_norm, w_gate, k_t, v, w_o]


def make(n):
    def run(x, cos, sin, pos, *ws):
        h = x
        for i in range(n):
            w_qkv, qn, kn, wg, kt, v, wo = ws[7 * i:7 * i + 7]
            out, _, _ = KERNEL(h, w_qkv, qn, kn, wg, cos, sin, kt, v, pos, wo)
            h = out.to(torch.bfloat16)
        return h
    return run


g = torch.Generator().manual_seed(0)
x = (torch.randn(1, H, generator=g) * 0.5).to(torch.bfloat16)
inv = 1.0 / (10000 ** (torch.arange(0, ROT, 2).float() / ROT))
cos, sin = torch.cos(POS * inv)[None], torch.sin(POS * inv)[None]
pos = torch.full((1, 1), POS, dtype=torch.int32)
weights = [t for _ in range(LAYERS) for t in layer_weights(g)]
res = {}
for n in (1, LAYERS):
    fn = torch.compile(make(n), backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                       options=dict(_NO_EAGER_FALLBACK))
    args = [t.to(dev) for t in [x, cos, sin, pos] + weights[:7 * n]]
    t0 = time.time()
    try:
        with stack.compile_scope(COMPILER_ARGS):
            fn(*args).cpu()
    except Exception as err:
        import traceback
        print(f"ATTNBENCH layers={n}: FAILED {type(err).__name__}: {str(err)[:1500]}", flush=True)
        traceback.print_exc(limit=-8)
        raise SystemExit(1)
    built = time.time() - t0
    times = []
    for _ in range(WINDOWS):
        t = time.perf_counter()
        for _ in range(WINDOW):
            out = fn(*args)
        out.cpu()
        times.append((time.perf_counter() - t) / WINDOW * 1e6)
    res[n] = statistics.median(times)
    print("ATTNBENCH " + json.dumps(dict(layers=n, built_s=round(built, 1), us=round(res[n], 1),
                                         spread_us=round(max(times) - min(times), 1))), flush=True)
per = (res[LAYERS] - res[1]) / (LAYERS - 1)
print(f"ATTNBENCH per-layer {per:.1f} us (served 36 us; kill >= 25)", flush=True)
