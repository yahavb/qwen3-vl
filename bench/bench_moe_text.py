"""Single-core benchmark of the text decode experts kernel (nkilib moe_tkg, selective) at the 16-core text shapes.

One process on one LNC2 core (= one text rank), no collectives, so the device profile works. A compiled graph calls the
kernel once per layer for L layers with each layer's own weights, as a decode step does. The kernel swaps of the serving
plugins apply through the same env (QWEN3_VL_MOE_FUSED_GATE_UP / QWEN3_VL_MOE_DOWN_NOSWAP), from this directory's copy
of the SGLang plugin's kernels (SDK 2.33 nkilib, as the SGLang image). Adapted from the video branch's
video/bench_moe_tkg.py.

    python3 bench/bench_moe_text.py [--layers 48] [--iters 50] [--inter 48]
"""

import argparse
import contextlib
import os
import sys
import time

import torch
import torch_neuronx  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("--layers", type=int, default=48)
p.add_argument("--iters", type=int, default=50)
p.add_argument("--experts", type=int, default=128)
p.add_argument("--hidden", type=int, default=2048)
p.add_argument("--inter", type=int, default=48, help="per-rank expert intermediate (768 / TP)")
p.add_argument("--top-k", type=int, default=8)
p.add_argument("--hbm-tbs", type=float, default=1.225, help="assumed HBM TB/s per LNC2 core, for the floor")
args = p.parse_args()


def _moe_tkg_selective(hidden, gate_up, down, affinities, index):
    import kmm
    from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

    if kmm.fused_enabled():
        patch = kmm.fused_gate_up()
    elif kmm.enabled():
        patch = kmm.column_tiled_gate_up()
    else:
        patch = contextlib.nullcontext()
    with patch:
        return moe_tkg(hidden, gate_up, down, affinities, index, is_all_expert=False, activation_fn=ActFnType.SiLU,
                       expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)


import nki  # noqa: E402
from torch_neuronx.nki_hop import wrap_nki  # noqa: E402

kernel = wrap_nki(nki.jit(_moe_tkg_selective))[int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))]

dev = torch.device("neuron")
E, H, I, K, L = args.experts, args.hidden, args.inter, args.top_k, args.layers
torch.manual_seed(0)
gate_up = [(torch.randn(E, H, 2, I) * H ** -0.5).to(torch.bfloat16).to(dev) for _ in range(L)]
down = [(torch.randn(E, I, H) * I ** -0.5).to(torch.bfloat16).to(dev) for _ in range(L)]
x = (torch.randn(1, H) * 0.5).to(torch.bfloat16).to(dev)
idx = torch.randperm(E)[:K].view(1, K)
w = torch.softmax(torch.randn(1, K), -1)
aff = torch.zeros(1, E).scatter(1, idx, w).to(dev)
idx = idx.to(torch.int32).to(dev)


def chain(x):
    h = x
    for i in range(L):
        out = kernel(h, gate_up[i], down[i], aff, idx)
        h = (out[0] if isinstance(out, (tuple, list)) else out).to(h.dtype)
    return h


f = torch.compile(chain, backend="neuron", fullgraph=True, dynamic=False)
t0 = time.time()
ref = f(x)
torch.neuron.synchronize()
print(f"BENCH compile+first {time.time() - t0:.1f}s")
for _ in range(3):
    f(x)
torch.neuron.synchronize()
t0 = time.time()
for _ in range(args.iters):
    f(x)
torch.neuron.synchronize()
per_call_us = (time.time() - t0) / args.iters / L * 1e6
gu_bytes = K * H * 2 * I * 2
dn_bytes = K * I * H * 2
floor_us = (gu_bytes + dn_bytes) / (args.hbm_tbs * 1e12) * 1e6
env = ",".join(k for k in ("QWEN3_VL_MOE_DOWN_NOSWAP", "QWEN3_VL_MOE_GATE_UP_COLTILE", "QWEN3_VL_MOE_FUSED_GATE_UP", "QWEN3_VL_MOE_PREFETCH_EXPERTS")
               if os.environ.get(k) == "1") or "stock"
print(f"BENCH moe_tkg selective [{env}] E={E} H={H} I={I} K={K}: {per_call_us:.2f} us/call over {L} layers x "
      f"{args.iters} iters; reads {(gu_bytes + dn_bytes) / 1e6:.2f} MB (gate/up {gu_bytes / 1e6:.2f}) -> "
      f"{(gu_bytes + dn_bytes) / per_call_us / 1e6:.3f} TB/s; floor {floor_us:.2f} us at {args.hbm_tbs} TB/s "
      f"({per_call_us / floor_us:.1f}x); out checksum {ref.float().abs().sum().item():.4f}")
