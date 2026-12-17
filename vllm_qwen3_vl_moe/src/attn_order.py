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

_REDUCE = """        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
"""
_AFTER_KERNEL = """            kv_needs_a2a=False,
        )
"""


def install() -> None:
    if os.environ.get(ENV, "0") != "1":
        return
    from qwen3_moe_neuron import model as model_mod

    cls = model_mod.Qwen3MoeAttention
    if getattr(cls.forward_decode, "_allreduce_first", False):
        return
    src = inspect.getsource(cls.forward_decode)
    if src.count(_REDUCE) != 1 or src.count(_AFTER_KERNEL) != 1:
        raise RuntimeError(f"{ENV}=1: Qwen3MoeAttention.forward_decode does not have the expected layout")
    src = src.replace(_REDUCE, "").replace(_AFTER_KERNEL, _AFTER_KERNEL + "\n" + _REDUCE)
    ns = {}
    exec(compile(textwrap.dedent(src), inspect.getsourcefile(cls), "exec"), model_mod.__dict__, ns)
    fn = ns["forward_decode"]
    fn._allreduce_first = True
    cls.forward_decode = fn
    print(f"{ENV}: decode all-reduce moved before the KV cache write", file=sys.stderr, flush=True)
