"""Single-process check + timing of video/lm_head_tkg.py at the TP2 shard shape (H 2048, V 75968), LNC2.

    python3 scripts/bench_lm_head.py [--iters 50]
Prints BENCH CHECK (every logit vs torch on the same bf16 weights: max |diff|, where it is, and per 1024-column group
the worst) and BENCH lm_head (us a call, against the HBM floor of the shard's bytes)."""

import argparse
import os
import sys
import time

import torch
import torch_neuronx  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "video"))
import qwen3_vl_video as qv  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--hidden", type=int, default=2048)
p.add_argument("--vocab", type=int, default=75968)
p.add_argument("--iters", type=int, default=50)
p.add_argument("--hbm-tbs", type=float, default=1.225)
args = p.parse_args()
dev = torch.device("neuron")
H, V = args.hidden, args.vocab
torch.manual_seed(0)
w_t = (torch.randn(H, V) * H ** -0.5).to(torch.bfloat16)
x = (torch.randn(1, H) * 2.0).to(torch.bfloat16)
ref = (x.float() @ w_t.float())[0]  # fp32 host
w_d, x_d = w_t.to(dev), x.to(dev)
k = qv._lm_head_kernel()


def call(xx):
    o = k(xx, w_d)
    return o[0] if isinstance(o, (tuple, list)) else o


out = call(x_d).float().cpu()[0]
d = (out - ref).abs()
i = int(d.argmax())
G = 1024
worst = sorted(((float(d[g:g + G].max()), g) for g in range(0, V, G)), reverse=True)[:6]
print(f"BENCH CHECK lm_head: max|d| {float(d.max()):.4f} at col {i} (ref {float(ref[i]):.4f} out {float(out[i]):.4f}); "
      f"|ref| max {float(ref.abs().max()):.3f}; cols with |d| > 0.1: {int((d > 0.1).sum())}; worst groups {worst}; "
      f"top1 out {int(out.argmax())} ref {int(ref.argmax())}", flush=True)

# the stock path's math, compiled: F.linear(x, w [V, H]) in bf16 on the device (what lm_head does on the shard)
w_vh = w_t.t().contiguous().to(dev)
stock = torch.compile(lambda xx: torch.nn.functional.linear(xx, w_vh), backend="neuron", fullgraph=True,
                      dynamic=False)
so = stock(x_d).float().cpu()[0]
ds = (so - ref).abs()
j = int(ds.argmax())
print(f"BENCH CHECK stock compiled F.linear: max|d| {float(ds.max()):.4f} at col {j} (ref {float(ref[j]):.4f} out "
      f"{float(so[j]):.4f}); cols with |d| > 0.1: {int((ds > 0.1).sum())}; top1 {int(so.argmax())}; "
      f"kernel vs stock max|d| {float((out - so).abs().max()):.4f}", flush=True)
del w_vh

f = torch.compile(call, backend="neuron", fullgraph=True, dynamic=False)
f(x_d)
torch.neuron.synchronize()
for _ in range(3):
    f(x_d)
torch.neuron.synchronize()
t0 = time.time()
for _ in range(args.iters):
    f(x_d)
torch.neuron.synchronize()
us = (time.time() - t0) / args.iters * 1e6
floor = H * V * 2 / (args.hbm_tbs * 1e12) * 1e6
print(f"BENCH lm_head H={H} V={V}: {us:.1f} us/call (one call per graph, launch included); floor {floor:.1f} us "
      f"at {args.hbm_tbs} TB/s", flush=True)
