"""Single-core benchmark of the decode experts kernel (nkilib moe_tkg, selective), at this branch's TP2 shapes.

One process, one NeuronCore, no collectives: so the runtime device profile works (the full model leaves no HBM for it).
A compiled graph calls the kernel once per layer for L layers, each with its own weights (as the decode step does), and
the time per call is compared with the bytes it must read: K routed experts x (gate_up + down) slices.

    python3 video/bench_moe_tkg.py [--layers 24] [--iters 50]
    QWEN3_VL_MOE_DOWN_NOSWAP=1 python3 video/bench_moe_tkg.py   # the in-trace swaps apply as in the model
"""

import argparse
import os
import sys
import time

import torch
import torch_neuronx  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen3_vl_video as qv  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--layers", type=int, default=24)
p.add_argument("--iters", type=int, default=50)
p.add_argument("--experts", type=int, default=128)
p.add_argument("--hidden", type=int, default=2048)
p.add_argument("--inter", type=int, default=384, help="per-rank expert intermediate (768 / TP)")
p.add_argument("--top-k", type=int, default=8)
p.add_argument("--hbm-tbs", type=float, default=1.225, help="assumed HBM TB/s per LNC2 core, for the floor")
args = p.parse_args()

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
kernel = qv._selective_kernel()


def chain(x):
    h = x
    for i in range(L):
        out = kernel(h, gate_up[i], down[i], aff, idx)
        h = (out[0] if isinstance(out, (tuple, list)) else out).to(h.dtype)
    return h


f = torch.compile(chain, backend="neuron", fullgraph=True, dynamic=False)
t0 = time.time()
f(x)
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
bytes_call = K * (H * 2 * I + I * H) * 2
floor_us = bytes_call / (args.hbm_tbs * 1e12) * 1e6
env = ",".join(k for k in ("QWEN3_VL_MOE_DOWN_NOSWAP", "QWEN3_VL_MOE_GATE_UP_COLTILE", "QWEN3_VL_MOE_FUSED_GATE_UP",
                           "QWEN3_VL_MOE_BATCHED_EXPERTS", "QV_BX_DIRECT_STORE", "QV_BX_LANES")
               if os.environ.get(k) == "1") or "stock"
print(f"BENCH moe_tkg selective [{env}] E={E} H={H} I={I} K={K}: {per_call_us:.1f} us/call over {L} layers x "
      f"{args.iters} iters; reads {bytes_call / 1e6:.1f} MB -> {bytes_call / per_call_us / 1e6:.3f} TB/s; "
      f"floor {floor_us:.1f} us at {args.hbm_tbs} TB/s ({per_call_us / floor_us:.1f}x)")

# correctness: one call vs the same math in fp32 on the host, over the K routed experts
out = kernel(x, gate_up[0], down[0], aff, idx)
out = (out[0] if isinstance(out, (tuple, list)) else out).float().cpu()
sel = idx.cpu().long()[0]
gu = gate_up[0][sel.to(dev)].float().cpu()  # [K, H, 2, I]
dn = down[0][sel.to(dev)].float().cpu()  # [K, I, H]
xf = x.float().cpu()[0]
ref = torch.zeros(H)
for j in range(K):
    g, u = xf @ gu[j, :, 0], xf @ gu[j, :, 1]
    ref += w[0, j] * ((torch.nn.functional.silu(g) * u) @ dn[j])
cos = torch.nn.functional.cosine_similarity(out.flatten(), ref, dim=0).item()
print(f"BENCH CHECK [{env}] vs fp32 host: max_abs_diff={(out.flatten() - ref).abs().max().item():.3e} "
      f"(|ref| max {ref.abs().max().item():.3e}) cosine={cos:.6f}")
