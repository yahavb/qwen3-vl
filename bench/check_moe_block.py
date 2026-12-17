"""One decode layer of moe_block_tkg (rmsnorm, softmax router, top-k renormalized, selective experts) on one LNC2
core against a CPU reference, with the kernel swaps of the serving plugins selected by env (kmm.py). Prints the max
error, and the routing the kernel would need (top-k indices / weights) for a quick look.

    python3 bench/check_moe_block.py [--inter 48]
"""
import argparse, os, sys
import torch
import torch_neuronx  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--experts", type=int, default=128)
p.add_argument("--hidden", type=int, default=2048)
p.add_argument("--inter", type=int, default=48)
p.add_argument("--top-k", type=int, default=8)
args, _ = p.parse_known_args()

import nki  # noqa: E402
import nki.language as nl  # noqa: E402
from torch_neuronx.nki_hop import wrap_nki  # noqa: E402


@nki.jit
def _block(inp, gamma, router_weights, gate_up, down, eps, top_k):
    import contextlib
    import kmm
    from nkilib.core.moe_block.moe_block_tkg import moe_block_tkg
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode, RouterActFnType

    patch = kmm.fused_gate_up() if kmm.fused_enabled() else contextlib.nullcontext()
    with patch:
        return moe_block_tkg(
            inp=inp, gamma=gamma, router_weights=router_weights, expert_gate_up_weights=gate_up,
            expert_down_weights=down, eps=eps, top_k=top_k, router_act_fn=RouterActFnType.SOFTMAX,
            router_pre_norm=True, norm_topk_prob=True, expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            hidden_act_fn=ActFnType.SiLU, router_mm_dtype=nl.bfloat16, is_all_expert=False,
        )


E, H, I, K = args.experts, args.hidden, args.inter, args.top_k
eps = 1e-6
torch.manual_seed(0)
x = (torch.randn(1, H) * 0.5).to(torch.bfloat16)
gamma = (1 + 0.1 * torch.randn(H)).float()
wr = (torch.randn(H, E) * H ** -0.5 * 4).to(torch.bfloat16)
gu = (torch.randn(E, H, 2, I) * H ** -0.5).to(torch.bfloat16)
dn = (torch.randn(E, I, H) * I ** -0.5).to(torch.bfloat16)

dev = torch.device("neuron")
k = wrap_nki(_block)[int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))]
f = torch.compile(lambda a: k(inp=a.unsqueeze(0), gamma=gamma.reshape(1, -1).to(dev), router_weights=wr.to(dev),
                              gate_up=gu.to(dev), down=dn.to(dev), eps=eps, top_k=K), backend="neuron", fullgraph=True,
                  dynamic=False)
out = f(x.to(dev))
got = (out[0] if isinstance(out, (tuple, list)) else out).float().cpu().reshape(-1)

xf = x.float()
nx = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * gamma).to(torch.bfloat16).float()
probs = torch.softmax(nx @ wr.float(), -1)
w, idx = torch.topk(probs, K, -1)
w = w / w.sum(-1, keepdim=True)
want = torch.zeros(H)
for j in range(K):
    e = idx[0, j]
    a = torch.nn.functional.silu(nx @ gu[e, :, 0, :].float()) * (nx @ gu[e, :, 1, :].float())
    want += w[0, j] * (a @ dn[e].float()).view(-1)
err = (got - want).abs().max().item()
env = ",".join(k for k in sorted(os.environ) if k.startswith("QWEN3_VL_MOE_") and os.environ[k] == "1") or "stock"
print(f"CHECK moe_block [{env}]: max abs err {err:.5f} vs max |ref| {want.abs().max().item():.5f} "
      f"(rel {err / want.abs().max().item():.4f}); ref top-k {idx.tolist()} w {[round(v, 4) for v in w[0].tolist()]}")
