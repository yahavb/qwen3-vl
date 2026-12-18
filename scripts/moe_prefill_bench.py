"""One rank's Qwen3-VL-30B-A3B prefill MoE (sglang_neuron.ops.moe.moe_cte_bf16.moe_experts_blockwise) at the serving
shapes, on one logical NeuronCore, against expert layouts that split the 128 experts over the 16 ranks differently.

The served layout (TP16, EP1) gives every rank all 128 experts with a 48-column slice of each expert's 768-wide
intermediate; EP16 gives a rank 8 whole experts; EP4 x TP4 32 experts of 192 columns. The router is the same in all
of them: random logits, top-8 of 128, renormalized; a layout keeps its rank's experts' columns. A case's time is the
median over windows of WINDOW back-to-back calls, synchronized once per window. x 48 layers is the MoE's share of a
prefill step.

  python3 scripts/moe_prefill_bench.py [--cases cur2048,ep16_2048,...]
"""

import argparse
import json
import statistics
import time

import torch

H, EXPERTS, TOP_K, INTER, LAYERS = 2048, 128, 8, 768, 48
WINDOW, WINDOWS = 10, 7
# name: (local experts, intermediate columns per expert, tokens in the chunk, real tokens); a "hyb_" case runs the
# kernel library's shard-on-I hybrid loop with no static blocks: a hardware loop over the blocks the routing filled
# (conditions), 256-token blocks, and is checked against the served kernel's output on the same inputs
CASES = {
    "hyb_cur2048_1401": (128, 48, 2048, 1401),
    "hyb_cur512_1": (128, 48, 512, 1),
    "hyb_ep4tp4_2048_1401": (32, 192, 2048, 1401),
    "hyb_ep4tp4_512_87": (32, 192, 512, 87),
    "hyb_ep16_2048_1401": (8, 768, 2048, 1401),
    "ep4tp4_512_87": (32, 192, 512, 87),
    "hyb_ep16_512_87": (8, 768, 512, 87),
    "hyb_ep16_512_1": (8, 768, 512, 1),
    "hyb_ep16_1024_900": (8, 768, 1024, 900),
    "cur512_one": (128, 48, 512, 1),
    "cur512_87": (128, 48, 512, 87),
    "cur2048_1401": (128, 48, 2048, 1401),
    "cur2048_one": (128, 48, 2048, 1),
    "ep4tp4_2048_1401": (32, 192, 2048, 1401),
    "ep16_2048_1401": (8, 768, 2048, 1401),
    "ep16_512_87": (8, 768, 512, 87),
}

p = argparse.ArgumentParser()
p.add_argument("--cases", default=",".join(CASES))
a = p.parse_args()

import torch_neuronx  # noqa: F401  (the neuron device type)
from sglang_neuron.backend import stack
from sglang_neuron.model_executor.graph_runner import COMPILER_ARGS, _NO_EAGER_FALLBACK
from sglang_neuron.ops.moe.moe_cte_bf16 import moe_experts_blockwise
from sglang_neuron.ops.moe.moe_blockwise import _num_blocks

dev = torch.device("neuron", 0)
print("COMPILER_ARGS", COMPILER_ARGS)


def moe(x, gate_up, down, affinities, real):
    return moe_experts_blockwise(x, gate_up=gate_up, down=down, affinities=affinities, top_k=TOP_K, padding_mask=real)


import os

# the hybrid kernel's block (a multiple of 256)
HYB_BLOCK = int(os.environ.get("HYB_BLOCK", "256"))


def _hybrid_kernel():
    import nki
    from nkilib.core.moe.moe_cte.bwmm_shard_on_I import blockwise_mm_baseline_shard_intermediate_hybrid
    from nkilib.core.moe.moe_cte.moe_cte import ExpertAffinityScaleMode, SkipMode

    @nki.jit(mode="trace")
    def kernel(conditions, hidden_states, affinities, gate_up, down, token_position_to_id, block_to_expert):
        # SGLANG_NEURON_MOE_HYBRID_HWDGE=1: the plugin's weight loads on hardware DGE (a no-op context otherwise)
        from sglang_neuron.ops.moe.moe_cte_bf16 import hybrid_weight_hwdge

        with hybrid_weight_hwdge():
            return _call(conditions, hidden_states, affinities, gate_up, down, token_position_to_id, block_to_expert)

    def _call(conditions, hidden_states, affinities, gate_up, down, token_position_to_id, block_to_expert):
        return blockwise_mm_baseline_shard_intermediate_hybrid(
            conditions, hidden_states, affinities, gate_up, down, block_size=HYB_BLOCK,
            token_position_to_id=token_position_to_id, block_to_expert=block_to_expert, num_static_block=0,
            skip_dma=SkipMode(skip_token=True, skip_weight=False), is_tensor_update_accumulating=True,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)

    return kernel


# defined outside the traced function: dynamo refuses to trace the kernel's creation
from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.ops.moe.moe_blockwise import build_blockwise_mapping

HYBRID = _hybrid_kernel()


def moe_hybrid(x, gate_up, down, affinities, real):
    tpid, b2e, conditions = build_blockwise_mapping(affinities, num_local_experts=gate_up.shape[0],
                                                    num_experts_per_token=TOP_K, block_size=HYB_BLOCK, moe_group=None,
                                                    tp_degree=1, padding_mask=real)
    # [N + 1]: the loop runs to the count of filled blocks, which the mapping puts first; the last entry is 0
    conditions = torch.cat([conditions, conditions.new_zeros(1)])
    return wrap_nki(HYBRID)[2](conditions, x, affinities.to(x.dtype).reshape(-1, 1), gate_up, down,
                                         tpid, b2e.reshape(-1, 1))


for name in a.cases.split(","):
    local, cols, tokens, n_real = CASES[name]
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(tokens, H, generator=g) * 0.5).to(torch.bfloat16)
    gate_up = (torch.randn(local, H, 2, cols, generator=g) * 0.02).to(torch.bfloat16)
    down = (torch.randn(local, cols, H, generator=g) * 0.02).to(torch.bfloat16)
    probs = torch.softmax(torch.randn(tokens, EXPERTS, generator=g), dim=-1)
    w, e = torch.topk(probs, TOP_K, dim=-1)
    aff = torch.zeros(tokens, EXPERTS).scatter(1, e, w / w.sum(-1, keepdim=True))[:, :local].contiguous()
    real = torch.zeros(tokens, dtype=torch.bool)
    real[:n_real] = True
    args = [t.to(dev) for t in (x, gate_up, down, aff, real)]
    hybrid = name.startswith("hyb_")
    fn = torch.compile(moe_hybrid if hybrid else moe, backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                       options=dict(_NO_EAGER_FALLBACK))
    t0 = time.time()
    try:
        with stack.compile_scope(COMPILER_ARGS):
            fn(*args).cpu()
    except Exception as err:  # one case's failure must not cost the others
        import traceback
        print(f"MOEBENCH {name}: FAILED {type(err).__name__}: {str(err)[:1200]}")
        traceback.print_exc(limit=-6)
        continue
    built = time.time() - t0
    check = {}
    if hybrid:
        ref = torch.compile(moe, backend=stack.compile_backend_name(), fullgraph=True, dynamic=False,
                            options=dict(_NO_EAGER_FALLBACK))
        with stack.compile_scope(COMPILER_ARGS):
            want = ref(*args).float().cpu()[:n_real]
        got = fn(*args).float().cpu()
        got = (got[:, 0] if got.dim() == 3 else got)[:n_real]
        check = dict(max_abs_err=float((got - want).abs().max()), ref_max_abs=float(want.abs().max()),
                     rel_rms=float((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt().clamp_min(1e-30)))
    times = []
    for _ in range(WINDOWS):
        t = time.perf_counter()
        for _ in range(WINDOW):
            out = fn(*args)
        out.cpu()
        times.append((time.perf_counter() - t) / WINDOW * 1e3)
    med = statistics.median(times)
    if os.environ.get("MOE_PROFILE_DIR"):
        # the plugin's device-profile window (torch-neuronx's runtime and device profile) over three calls
        from sglang_neuron.model_executor.profiling import device_profile

        with device_profile(os.path.join(os.environ["MOE_PROFILE_DIR"], name)):
            for _ in range(3):
                out = fn(*args)
            out.cpu()
        print(f"MOEBENCH {name}: profiled into {os.environ['MOE_PROFILE_DIR']}/{name}", flush=True)
    blocks = _num_blocks(tokens, TOP_K, local, HYB_BLOCK if hybrid else 128)
    print("MOEBENCH " + json.dumps(dict(case=name, block=HYB_BLOCK if hybrid else 128, local_experts=local, cols=cols, tokens=tokens, real=n_real,
                                        static_blocks=blocks, built_s=round(built, 1), ms=round(med, 3),
                                        us_per_block=round(med * 1e3 / blocks, 2),
                                        x48_layers_ms=round(med * LAYERS, 1),
                                        spread_ms=round(max(times) - min(times), 3), **check)), flush=True)
