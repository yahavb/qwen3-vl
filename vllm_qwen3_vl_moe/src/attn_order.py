"""Opt-in QWEN3_VL_MOE_ALLREDUCE_BEFORE_KV=1: in the decode attention, issue the TP all-reduce of the attention output
before the new K/V are written to the paged cache.

Measured on trn3 at 16 cores (vLLM, selective MoE decode): every layer stalls ~25 us after the attention kernel. The
kernel hands the new K back through HBM with 2-byte DMA elements, and the next instructions on the GpSimd queue are the
torch index_put_ of K and V into the cache, which wait for that write; the all-reduce trigger sits behind them on the same
in-order queue, so the MoE block (which needs the reduced output) waits too. The cache write does not feed this layer's
output, so the all-reduce can go first. The method source of qwen3_moe_neuron's Qwen3MoeAttention.forward_decode is
rewritten once per process: its trailing all-reduce block moves to just after the attention kernel call."""

import inspect
import os
import sys
import textwrap

ENV = "QWEN3_VL_MOE_ALLREDUCE_BEFORE_KV"
# QWEN3_VL_MOE_KERNEL_KV_UPDATE=1: at one KV head a rank the attention kernel writes the new K/V into the paged cache
# itself (update_cache=True with the uint32 slots, as vllm-neuron's arcee decoder does) instead of returning them
# through HBM for a torch index_put_ after the kernel.
KV_ENV = "QWEN3_VL_MOE_KERNEL_KV_UPDATE"

_KV_EDITS = [
    ("        output, K_new, V_new = NF.attention_decode(\n", "        _attn_result = NF.attention_decode(\n"),
    (
        "            K_cache=k_cache,\n            V_cache=v_cache,\n",
        "            K_cache=self.k_cache if nkh == 1 else k_cache,\n"
        "            V_cache=self.v_cache if nkh == 1 else v_cache,\n",
    ),
    (
        "            update_cache=False,\n",
        "            update_cache=(nkh == 1),\n"
        "            kv_cache_update_idx=(slot_mapping.view(B, S_decode).to(torch.uint32) if nkh == 1 else None),\n",
    ),
    (
        "            kv_needs_a2a=False,\n        )\n",
        "            kv_needs_a2a=False,\n        )\n"
        "        if nkh == 1:\n            output = _attn_result\n        else:\n            output, K_new, V_new = _attn_result\n",
    ),
    ("        else:\n            # Write the new K/V to the paged cache.", "        elif False:\n            # Write the new K/V to the paged cache."),
]

_REDUCE = """        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
"""
_AFTER_KERNEL = """            kv_needs_a2a=False,
        )
"""


def install() -> None:
    reorder = os.environ.get(ENV, "0") == "1"
    kv_in_kernel = os.environ.get(KV_ENV, "0") == "1"
    if not (reorder or kv_in_kernel):
        return
    from qwen3_moe_neuron import model as model_mod

    cls = model_mod.Qwen3MoeAttention
    if getattr(cls.forward_decode, "_allreduce_first", False):
        return
    src = inspect.getsource(cls.forward_decode)
    if kv_in_kernel:
        for a, b in _KV_EDITS:
            if src.count(a) != 1:
                raise RuntimeError(f"{KV_ENV}=1: Qwen3MoeAttention.forward_decode does not have the expected layout")
            src = src.replace(a, b)
        print(f"{KV_ENV}: decode attention writes the new K/V into the cache in the kernel", file=sys.stderr, flush=True)
    if reorder:
        if src.count(_REDUCE) != 1 or src.count(_AFTER_KERNEL) != 1:
            raise RuntimeError(f"{ENV}=1: Qwen3MoeAttention.forward_decode does not have the expected layout")
        src = src.replace(_REDUCE, "").replace(_AFTER_KERNEL, _AFTER_KERNEL + "\n" + _REDUCE)
    ns = {}
    exec(compile(textwrap.dedent(src), inspect.getsourcefile(cls), "exec"), model_mod.__dict__, ns)
    fn = ns["forward_decode"]
    fn._allreduce_first = True
    cls.forward_decode = fn
    if reorder:
        print(f"{ENV}: decode all-reduce moved before the KV cache write", file=sys.stderr, flush=True)
