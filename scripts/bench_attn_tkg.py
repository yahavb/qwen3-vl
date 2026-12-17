"""Single-core benchmark of decode attention at this branch's TP2 shapes (one rank's slice of a layer).

One process, one NeuronCore, no collectives, so the device profile works. A compiled graph runs L layers' attention,
each with its own weights and K/V cache, for one decode token at cache position --pos. Two paths:

  torch : what the model runs now (HF input RMSNorm + Qwen3VLMoeTextAttention math): input norm, q/k/v proj, q/k RMSNorm, RoPE, StaticCache
          index_copy, SDPA over the whole cache with a mask, o_proj.
  nki   : nkilib attention_block_tkg, one fused kernel (input RMSNorm, QKV, q/k RMSNorm, RoPE, attention, in-kernel K/V cache
          write, O proj), flat KV [1, kv_heads, S_max, d] = the StaticCache layout, in-kernel prior mask from pos_ids.

    python3 scripts/bench_attn_tkg.py --path nki [--layers 24] [--iters 50]
"""

import argparse
import math
import os
import time

import torch
import torch.nn.functional as F
import torch_neuronx  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--path", choices=["torch", "nki"], default="nki")
p.add_argument("--layers", type=int, default=24)
p.add_argument("--iters", type=int, default=50)
p.add_argument("--hidden", type=int, default=2048)
p.add_argument("--q-heads", type=int, default=16, help="per rank (32 / TP)")
p.add_argument("--kv-heads", type=int, default=2, help="per rank (4 / TP)")
p.add_argument("--head-dim", type=int, default=128)
p.add_argument("--max-len", type=int, default=1024,
               help="StaticCache length: 764 prompt + 256 new, padded to a multiple of 256 (the kernel splits the cache "
                    "over the 2 cores of LNC2 in 128-row tiles)")
p.add_argument("--pos", type=int, default=890, help="cache position of the decode token")
p.add_argument("--hbm-tbs", type=float, default=1.225, help="assumed HBM TB/s per LNC2 core, for the floor")
args = p.parse_args()

dev = torch.device("neuron")
H, QH, KH, D, S, L, POS = args.hidden, args.q_heads, args.kv_heads, args.head_dim, args.max_len, args.layers, args.pos
NQKV = D * (QH + 2 * KH)
EPS = 1e-6
SCALE = D ** -0.5
torch.manual_seed(0)
bf = torch.bfloat16
w_qkv = [(torch.randn(H, NQKV) * H ** -0.5).to(bf) for _ in range(L)]
w_out = [(torch.randn(QH * D, H) * (QH * D) ** -0.5).to(bf) for _ in range(L)]
g_x = [(1 + 0.1 * torch.randn(1, H)).to(bf) for _ in range(L)]
g_q = [(1 + 0.1 * torch.randn(1, D)).to(bf) for _ in range(L)]
g_k = [(1 + 0.1 * torch.randn(1, D)).to(bf) for _ in range(L)]
k_host = [torch.randn(1, KH, S, D).to(bf) for _ in range(L)]
v_host = [torch.randn(1, KH, S, D).to(bf) for _ in range(L)]
x_host = (torch.randn(1, 1, H)).to(bf)
inv = 1.0 / (5_000_000 ** (torch.arange(0, D, 2).float() / D))
ang = (POS + 37) * inv  # an M-RoPE text position (= cache position + rope delta) differs from the cache position
cos_host, sin_host = ang.cos(), ang.sin()  # [D/2]

W_qkv = [w.to(dev) for w in w_qkv]
W_out = [w.to(dev) for w in w_out]
G_x = [g.to(dev) for g in g_x]
G_q = [g.to(dev) for g in g_q]
G_k = [g.to(dev) for g in g_k]
Kc = [k.clone().to(dev) for k in k_host]
Vc = [v.clone().to(dev) for v in v_host]
x = x_host.to(dev)


def rms(t, g):
    tf = t.float()
    return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + EPS)).to(t.dtype) * g


def rope(t, cos, sin):  # t [..., D], cos/sin [D] (HF: cat(freqs, freqs), rotate_half)
    t1, t2 = t[..., : D // 2], t[..., D // 2:]
    return t * cos + torch.cat((-t2, t1), -1) * sin


if args.path == "torch":
    cos_d = torch.cat([cos_host, cos_host]).to(bf).to(dev)
    sin_d = torch.cat([sin_host, sin_host]).to(bf).to(dev)
    cpos = torch.tensor([POS], device=dev)
    mask = (torch.arange(S) <= POS).view(1, 1, 1, S).to(dev)

    def attn(i, h):
        qkv = rms(h, G_x[i][0]) @ W_qkv[i]
        q = rms(qkv[..., : QH * D].view(1, 1, QH, D), G_q[i][0]).transpose(1, 2)
        k = rms(qkv[..., QH * D:(QH + KH) * D].view(1, 1, KH, D), G_k[i][0]).transpose(1, 2)
        v = qkv[..., (QH + KH) * D:].view(1, 1, KH, D).transpose(1, 2)
        q, k = rope(q, cos_d, sin_d), rope(k, cos_d, sin_d)
        Kc[i].index_copy_(2, cpos, k)
        Vc[i].index_copy_(2, cpos, v)
        o = F.scaled_dot_product_attention(q, Kc[i], Vc[i], attn_mask=mask, scale=SCALE, enable_gqa=True)
        return o.transpose(1, 2).reshape(1, 1, QH * D) @ W_out[i]
else:
    import nki
    from torch_neuronx.nki_hop import wrap_nki

    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "video"))
    import attn_hwdge  # noqa: E402  QV_ATTN_HWDGE=1: the weight loads on hardware DMA queues

    def _kernel(X, g_x, W_qkv, g_q, g_k, cos, sin, K_cache, V_cache, mask, pos_ids, idx, W_out):
        with attn_hwdge.maybe():
            return _kernel_call(X, g_x, W_qkv, g_q, g_k, cos, sin, K_cache, V_cache, mask, pos_ids, idx, W_out)

    def _kernel_call(X, g_x, W_qkv, g_q, g_k, cos, sin, K_cache, V_cache, mask, pos_ids, idx, W_out):
        from nkilib.core.utils.common_types import QuantizationType
        from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg

        return attention_block_tkg(
            X=X, X_hidden_dim_actual=None, rmsnorm_X_enabled=True, rmsnorm_X_eps=EPS, rmsnorm_X_gamma=g_x,
            W_qkv=W_qkv, bias_qkv=None, quantization_type_qkv=QuantizationType.NONE, weight_dequant_scale_qkv=None,
            input_dequant_scale_qkv=None, rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=EPS,
            rmsnorm_QK_pre_rope_W_Q=g_q, rmsnorm_QK_pre_rope_W_K=g_k, cos=cos, sin=sin, rope_contiguous_layout=True,
            rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=EPS, rmsnorm_QK_post_rope_W_Q=None,
            rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False, active_blocks_table=None, K_cache=K_cache,
            V_cache=V_cache, attention_mask=mask, sink=None, update_cache=True, kv_cache_update_idx=idx,
            W_out=W_out, bias_out=None, quantization_type_out=QuantizationType.NONE, weight_dequant_scale_out=None,
            input_dequant_scale_out=None, transposed_out=False, out_in_sb=False, softmax_scale=SCALE,
            pos_ids=pos_ids, S_ctx=S)

    kern = wrap_nki(nki.jit(_kernel))[int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))]
    cos_k = cos_host.view(D // 2, 1, 1).to(bf).to(dev)
    sin_k = sin_host.view(D // 2, 1, 1).to(bf).to(dev)
    amask = torch.ones(1, 1, QH, 1, device=dev)  # active-only part [S_tkg, B, q_heads, S_tkg]
    pos_ids = torch.tensor([[float(POS)]], device=dev)
    idx = torch.tensor([[POS]], dtype=torch.int32).to(torch.uint32).to(dev) if hasattr(torch, "uint32") else None

    def attn(i, h):
        out = kern(h, G_x[i], W_qkv[i], G_q[i], G_k[i], cos_k, sin_k, Kc[i], Vc[i], amask, pos_ids, idx, W_out[i])
        return out[0] if isinstance(out, (tuple, list)) else out


def chain(h):
    # each layer reads the previous one's output (residual add, as in the decoder): a dependent chain, as in the
    # model. Independent calls let the compiler overlap the kernels and hide their latency.
    for i in range(L):
        h = h + attn(i, h).view(1, 1, H).to(h.dtype)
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
per_us = (time.time() - t0) / args.iters / L * 1e6
w_bytes = (H * NQKV + QH * D * H) * 2
kv_bytes = 2 * KH * (POS + 1) * D * 2
floor_us = (w_bytes + kv_bytes) / (args.hbm_tbs * 1e12) * 1e6
tag = ",".join([args.path] + [k for k in ("QV_ATTN_HWDGE", "QV_ATTN_QKV_ICOL", "QV_ATTN_QKV_ISPLIT", "QV_ATTN_BATCH_SHARD", "QV_ATTN_QKV_ISPLIT_GROUP", "QV_ATTN_ACT_TRIM") if os.environ.get(k) == "1"] + [f"QV_ATTN_ACT_TRIM={os.environ['QV_ATTN_ACT_TRIM']}" for _ in [0] if os.environ.get("QV_ATTN_ACT_TRIM") in ("norm", "qk")])
print(f"BENCH attn_tkg [{tag}] H={H} qh={QH} kvh={KH} d={D} S={S} pos={POS}: {per_us:.1f} us/layer over {L} "
      f"layers x {args.iters} iters; reads {(w_bytes + kv_bytes) / 1e6:.1f} MB -> "
      f"{(w_bytes + kv_bytes) / per_us / 1e6:.3f} TB/s; floor {floor_us:.1f} us at {args.hbm_tbs} TB/s "
      f"({per_us / floor_us:.1f}x)")

# correctness, layer 0: output vs fp32 host math, and the K/V cache row written at POS
o_dev = attn(0, x).float().cpu().view(H)
k_dev, v_dev = Kc[0][0, :, POS].float().cpu(), Vc[0][0, :, POS].float().cpu()
xf = x_host.float().view(H)
qkv = rms(xf, g_x[0][0].float()) @ w_qkv[0].float()
q = rms(qkv[: QH * D].view(QH, D), g_q[0][0].float())
k = rms(qkv[QH * D:(QH + KH) * D].view(KH, D), g_k[0][0].float())
v = qkv[(QH + KH) * D:].view(KH, D)
c, s = torch.cat([cos_host, cos_host]), torch.cat([sin_host, sin_host])
q, k = rope(q, c, s), rope(k, c, s)
K = k_host[0][0].float().clone()
V = v_host[0][0].float().clone()
K[:, POS], V[:, POS] = k, v
grp = QH // KH
sc = torch.einsum("hd,hsd->hs", q, K.repeat_interleave(grp, 0)[:, : POS + 1]) * SCALE
o = torch.einsum("hs,hsd->hd", sc.softmax(-1), V.repeat_interleave(grp, 0)[:, : POS + 1]).reshape(-1)
o_ref = o @ w_out[0].float()
cosv = lambda a, b: F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()  # noqa: E731
print(f"BENCH CHECK [{args.path}] out cosine {cosv(o_dev, o_ref):.6f} max|d| {(o_dev - o_ref).abs().max().item():.4f}; "
      f"K row cosine {cosv(k_dev, k):.6f}; V row cosine {cosv(v_dev, v):.6f}; per KV head K/V "
      + " ".join(f"{cosv(k_dev[h], k[h]):.6f}/{cosv(v_dev[h], v[h]):.6f}" for h in range(KH)))
