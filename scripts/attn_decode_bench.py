"""Decode attention of one Qwen3-VL-30B-A3B TP16 rank (H 2048, 2 query heads, 1 KV head, head_dim 128, page 128) on
one logical NeuronCore (LNC2): the served kernel (attention_decode_paged: nkilib attention_block_tkg with the fused
input norm, QKV, q/k norm, RoPE, attention over the row's pages, the K/V write and the O projection), under the env
switches of this process (read at trace time, so run one process per variant).

LAYERS calls are chained inside ONE graph (x <- x + attn_i(x), each layer with its own weights and caches), so the
per-layer time (T_L - T_1) / (L - 1) excludes the graph launch. Each row's history is ATTNDEC_POS tokens on shuffled
pages of a graph context of ATTNDEC_CTX tokens (the served decode at 1.2k-1.6k tokens runs the 2048 graph).

The 1-layer output is saved to ATTNDEC_OUT (a .pt) for comparing variants; it is also checked against the module's
torch path (fp32 softmax over the same bf16 inputs).

  ATTNDEC_TOKENS=1,13 ATTNDEC_LAYERS=8 ATTNDEC_OUT=/tmp/ctl.pt python3 scripts/attn_decode_bench.py
  python3 scripts/attn_decode_bench.py compare /tmp/ctl.pt /tmp/new.pt
"""
import json
import os
import statistics
import sys
import time

import torch

if len(sys.argv) > 2 and sys.argv[1] == "compare":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    for k in a:
        if k in b:
            d = (a[k].float() - b[k].float()).abs()
            print(f"ATTNDEC compare {k}: max abs {float(d.max()):.3e} mean abs {float(d.mean()):.3e} "
                  f"(max |ref| {float(a[k].float().abs().max()):.3e})", flush=True)
    raise SystemExit(0)

H, NQ, D, PAGE, EPS = 2048, 2, 128, 128, 1e-6
LAYER_SET = [int(x) for x in os.environ.get("ATTNDEC_LAYERS", "8").split(",")]
LAYERS = max(LAYER_SET)
TOKENS = [int(t) for t in os.environ.get("ATTNDEC_TOKENS", "1").split(",")]
CTX = int(os.environ.get("ATTNDEC_CTX", "2048"))
POS = int(os.environ.get("ATTNDEC_POS", "1400"))
POOL_PAGES = int(os.environ.get("ATTNDEC_POOL_PAGES", "257"))
WINDOW, WINDOWS = int(os.environ.get("ATTNDEC_WINDOW", "20")), int(os.environ.get("ATTNDEC_WINDOWS", "9"))

import torch_neuronx  # noqa: F401

torch._dynamo.config.cache_size_limit = 64
torch._dynamo.config.recompile_limit = 64
from sglang_neuron.backend import stack
from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS, _NO_EAGER_FALLBACK
from sglang_neuron.ops.attention.attention_decode_paged import attention_decode_paged, paged_decode_inputs

dev = torch.device("neuron", 0)
# ATTNDEC_HEADSPLIT=1 (QWEN3_VL_MOE_ATTN_HEADSPLIT, 1 row): each layer also carries the per-core QKV columns and
# output rows (query head c, K, V / rows of head c) the serving model loads, and the device call is the headsplit one
HS = os.environ.get("ATTNDEC_HEADSPLIT", "0") == "1"
NW = 11 if HS else 7  # tensors a layer


def layer_weights(g):
    gamma = (1.0 + 0.1 * torch.randn(1, H, generator=g)).to(torch.bfloat16)
    w_qkv = (torch.randn(H, (NQ + 2) * D, generator=g) * 0.02).to(torch.bfloat16)
    q_norm = (1.0 + 0.1 * torch.randn(1, D, generator=g)).to(torch.bfloat16)
    k_norm = (1.0 + 0.1 * torch.randn(1, D, generator=g)).to(torch.bfloat16)
    w_out = (torch.randn(NQ * D, H, generator=g) * 0.02).to(torch.bfloat16)
    k_cache = torch.randn(POOL_PAGES, 1, PAGE, D, generator=g).to(torch.bfloat16)
    v_cache = torch.randn(POOL_PAGES, 1, PAGE, D, generator=g).to(torch.bfloat16)
    ws = [gamma, w_qkv, q_norm, k_norm, w_out, k_cache, v_cache]
    if HS:
        ws += [torch.cat([w_qkv[:, c * D:(c + 1) * D], w_qkv[:, NQ * D:]], dim=1).contiguous() for c in range(2)]
        ws += [w_out[c * D:(c + 1) * D].contiguous() for c in range(2)]
    return ws


def make(n, B, torch_path=False):
    def run(x, cos, sin, table, update_idx, pos_ids, active_mask, max_context, *ws):
        from sglang_neuron.ops.attention.attention_decode_paged import PagedDecodeInputs

        # QWEN3_VL_MOE_ATTN_BLKPRE=1: paged_decode_inputs' block index tables ride after the head tensors
        blk_pre = ws[0] if len(ws) % NW else None
        ws = ws[1:] if blk_pre is not None else ws
        inputs = PagedDecodeInputs(table, update_idx, pos_ids, active_mask, max_context, blk_pre=blk_pre)
        h = x
        out = None
        # ATTNDEC_INDEP=1 (measurement only): every layer reads the graph input x instead of the previous layer's
        # output, so no layer waits for the one before (the outputs are summed); the gap to the chained slope bounds
        # what starting a layer's input-independent work (KV gathers, weight loads) under the previous layer can save
        indep = os.environ.get("ATTNDEC_INDEP", "0") == "1"
        acc = None
        # ATTNDEC_RESID=1 (QWEN3_VL_MOE_ATTN_RESID): from the second layer on, the kernel takes the previous layer's
        # input and output and does the residual add itself (the graph add's bf16 round); the same chain
        fused = os.environ.get("ATTNDEC_RESID", "0") == "1"
        prev = None
        for i in range(n):
            gamma, w_qkv, qn, kn, wo, kc, vc = ws[NW * i:NW * i + 7]
            if HS and x.device.type != "cpu":
                import dataclasses

                q0, q1, o0, o1 = ws[NW * i + 7:NW * (i + 1)]
                one = dataclasses.replace(inputs, active_mask=inputs.active_mask[:, :, :1].contiguous(), blk_pre=None)
                part = attention_decode_paged(
                    h.unsqueeze(1), w_qkv=q0, w_qkv_b=q1, w_out=o0, w_out_b=o1, bias_qkv=None, q_norm=qn, k_norm=kn,
                    norm_eps=EPS, cos=cos, sin=sin, k_cache=kc, v_cache=vc, inputs=one, softmax_scale=D ** -0.5,
                    rms_gamma=gamma, rms_eps=EPS)
                out = (part[0:1].float() + part[1:2].float()).to(torch.bfloat16)
                h = (h.float() + out.float()).to(torch.bfloat16)
                continue
            kw = dict(w_qkv=w_qkv, bias_qkv=None, q_norm=qn, k_norm=kn, norm_eps=EPS, cos=cos, sin=sin, k_cache=kc,
                      v_cache=vc, inputs=inputs, softmax_scale=D ** -0.5, w_out=wo, rms_gamma=gamma, rms_eps=EPS)
            if fused and prev is not None:
                out, h = attention_decode_paged(h.unsqueeze(1), resid=prev, **kw)
                prev = out
                continue
            out = attention_decode_paged((x if indep else h).unsqueeze(1), **kw)
            if fused:
                prev = out
                continue
            if indep:
                acc = out.float() if acc is None else acc + out.float()
            else:
                h = (h.float() + out.float()).to(torch.bfloat16)
        return acc.to(out.dtype) if indep else out
    return run


def rope_tables(B):
    inv = 1.0 / (5e6 ** (torch.arange(0, D, 2).float() / D))
    pos = torch.full((B,), float(POS))
    ang = pos[:, None] * inv[None]
    # [B, d / 2] -> the kernel's [d / 2, B, 1]
    return (ang.cos().to(torch.bfloat16).t().unsqueeze(-1).contiguous(),
            ang.sin().to(torch.bfloat16).t().unsqueeze(-1).contiguous())


g = torch.Generator().manual_seed(0)
weights = [t for _ in range(LAYERS) for t in layer_weights(g)]
dev_w = [t.to(dev) for t in weights]
saved, summary = {}, {}
for B in TOKENS:
    x = (torch.randn(B, H, generator=g) * 0.5).to(torch.bfloat16)
    blocks = CTX // PAGE
    perm = torch.randperm(POOL_PAGES - 1, generator=g)[:B * blocks] + 1  # page 0 is SGLang's reserved page
    block_table = perm.reshape(B, blocks).to(torch.int32)
    positions = torch.full((B,), POS, dtype=torch.int64) - torch.arange(B) * 37  # rows of different lengths
    slots = block_table[torch.arange(B), positions // PAGE].long() * PAGE + positions % PAGE
    inp = paged_decode_inputs(block_table, slots, positions, kv_heads=1, q_heads=NQ, page=PAGE)
    cos, sin = rope_tables(B)
    head = [x, cos, sin, inp.table, inp.update_idx, inp.pos_ids, inp.active_mask, inp.max_context]
    if getattr(inp, "blk_pre", None) is not None:
        head.append(inp.blk_pre)
    # torch reference of one layer, on CPU copies of the caches (the call writes them)
    ref_w = [t.clone() for t in weights[:NW]]
    ref = make(1, B)(*head, *ref_w).float()
    res = {}
    for n in [1] + LAYER_SET:
        args = [t.to(dev) for t in head] + dev_w[:NW * n]
        fn = torch.compile(make(n, B), backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                           options=dict(_NO_EAGER_FALLBACK))
        t0 = time.time()
        try:
            with stack.compile_scope(COMPILER_ARGS):
                out = fn(*args).cpu()
        except Exception as err:
            import traceback
            print(f"ATTNDEC B={B} layers={n}: FAILED {type(err).__name__}: {str(err)[:3000]}", flush=True)
            c = err
            while c.__cause__ is not None or c.__context__ is not None:
                c = c.__cause__ or c.__context__
            print(f"ATTNDEC root cause {type(c).__name__}: {str(c)[-2000:]}", flush=True)
            traceback.print_exc(limit=-12)
            raise SystemExit(1)
        built = time.time() - t0
        import hashlib
        print(f"ATTNDEC sha256 B={B} layers={n} "
              f"{hashlib.sha256(out.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]}", flush=True)
        if n == 1:
            saved[f"B{B}"] = out.float()
            d = (out.float() - ref).abs()
            print(f"ATTNDEC B={B} vs torch: max abs {float(d.max()):.3e} (max |ref| {float(ref.abs().max()):.3e})",
                  flush=True)
        if os.environ.get("ATTNDEC_PROFILE_DIR") and n == int(os.environ.get("ATTNDEC_PROFILE_LAYERS", "1")):
            from sglang_neuron.model_executor.profiling import device_profile

            with device_profile(os.path.join(os.environ["ATTNDEC_PROFILE_DIR"], f"B{B}_L{n}")):
                for _ in range(3):
                    o = fn(*args)
                o.cpu()
        times = []
        for _ in range(WINDOWS):
            t = time.perf_counter()
            for _ in range(WINDOW):
                o = fn(*args)
            o.cpu()
            times.append((time.perf_counter() - t) / WINDOW * 1e6)
        res[n] = statistics.median(times)
        print("ATTNDEC " + json.dumps(dict(B=B, layers=n, built_s=round(built, 1), us=round(res[n], 1),
                                           spread_us=round(max(times) - min(times), 1))), flush=True)
    per = (res[LAYERS] - res[1]) / (LAYERS - 1)
    for n in LAYER_SET:
        print(f"ATTNDEC B={B} slope 1->{n} layers {(res[n] - res[1]) / (n - 1):.2f} us a layer", flush=True)
    summary[B] = round(per, 2)
    print(f"ATTNDEC B={B} per-layer {per:.2f} us", flush=True)
print("ATTNDEC summary " + json.dumps(dict(variant=os.environ.get("ATTNDEC_VARIANT", ""), per_layer_us=summary)),
      flush=True)
if os.environ.get("ATTNDEC_OUT"):
    torch.save(saved, os.environ["ATTNDEC_OUT"])
