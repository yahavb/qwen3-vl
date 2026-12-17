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
p.add_argument("--router", type=int, default=1, help="route each layer from its input in the graph (as serving does), "
               "so the kernel's weight loads can't start before the previous layer is done")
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


router = [(torch.randn(H, E) * H ** -0.5).to(torch.bfloat16).to(dev) for _ in range(L)]


def route(h, i):
    p = torch.softmax((h @ router[i]).float(), -1)
    v, ix = torch.topk(p, K, dim=-1)
    a = torch.zeros_like(p).scatter(1, ix, v / v.sum(-1, keepdim=True))
    return a, ix.to(torch.int32)


def chain(x):
    h = x
    for i in range(L):
        a, ix = route(h, i) if args.router else (aff, idx)
        out = kernel(h, gate_up[i], down[i], a, ix)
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
env = ",".join(k for k in ("QWEN3_VL_MOE_DOWN_NOSWAP", "QWEN3_VL_MOE_GATE_UP_COLTILE", "QWEN3_VL_MOE_FUSED_GATE_UP", "QWEN3_VL_MOE_PREFETCH_EXPERTS",
                                "QWEN3_VL_MOE_BATCHED_EXPERTS")
               if os.environ.get(k) == "1") or "stock"
print(f"BENCH moe_tkg selective router={args.router} [{env}] E={E} H={H} I={I} K={K}: {per_call_us:.2f} us/call over {L} layers x "
      f"{args.iters} iters; reads {(gu_bytes + dn_bytes) / 1e6:.2f} MB (gate/up {gu_bytes / 1e6:.2f}) -> "
      f"{(gu_bytes + dn_bytes) / per_call_us / 1e6:.3f} TB/s; floor {floor_us:.2f} us at {args.hbm_tbs} TB/s "
      f"({per_call_us / floor_us:.1f}x); out checksum {ref.float().abs().sum().item():.4f}")

# correctness of one layer against a CPU reference (the chain's checksum underflows, so it says nothing)
one = torch.compile(lambda h: kernel(h, gate_up[0], down[0], aff, idx), backend="neuron", fullgraph=True, dynamic=False)
got = one(x)
got = (got[0] if isinstance(got, (tuple, list)) else got).float().cpu().view(-1)
xc, gu0, dn0, ic, wc = x.float().cpu(), gate_up[0].float().cpu(), down[0].float().cpu(), idx.cpu().long().view(-1), w.view(-1)
want = torch.zeros(H)
for k in range(K):
    e = ic[k]
    a = torch.nn.functional.silu(xc @ gu0[e, :, 0, :]) * (xc @ gu0[e, :, 1, :])
    want += wc[k] * (a @ dn0[e]).view(-1)
err = (got - want).abs().max().item()
print(f"BENCH check layer 0: max abs err {err:.5f} vs max |ref| {want.abs().max().item():.5f} "
      f"(rel {err / want.abs().max().item():.4f})")
