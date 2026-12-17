"""Opt-in decode MoE kernels for the selective (is_all_expert=False) path, the same two as the SGLang plugin's.

QWEN3_VL_MOE_FUSED_GATE_UP=1: each selected expert's gate and up as one lhs/rhs-swap projection, one
LDWEIGHTS+MATMUL per 128-row H tile into a [2I, T] PSUM (needs 2I <= 128, i.e. 16 cores: I = 48 a rank).
QWEN3_VL_MOE_DOWN_NOSWAP=1: the down projection with the activation stationary and the weight rows moving, 512 H a
matmul, the K experts summed in PSUM (any I).

vllm_neuron's NF.moe_block_tkg traces nkilib's moe_block_tkg when the graph is compiled, not when forward runs, so
the swap is installed for the whole process: moe_tkg._selective_expert_moe_tkg is replaced by the vendored copy
(selective_expert_fused.py, nkilib of the vLLM DLC, sdk 2.34). Only the selective path calls that function."""

import os
import sys

FUSED_ENV = "QWEN3_VL_MOE_FUSED_GATE_UP"
NOSWAP_ENV = "QWEN3_VL_MOE_DOWN_NOSWAP"


def enabled() -> bool:
    return os.environ.get(FUSED_ENV, "0") == "1" or os.environ.get(NOSWAP_ENV, "0") == "1"


def install() -> None:
    from nkilib.core.moe.moe_tkg import moe_tkg as moe_tkg_mod

    from qwen3_vl_moe_text_neuron import selective_expert_fused

    if getattr(moe_tkg_mod._selective_expert_moe_tkg, "_kmm", False):
        return
    real = moe_tkg_mod._selective_expert_moe_tkg

    def traced(*args, **kwargs):
        print(
            f"KMM selective loop traced: {FUSED_ENV}={os.environ.get(FUSED_ENV, '0')} "
            f"{NOSWAP_ENV}={os.environ.get(NOSWAP_ENV, '0')}",
            file=sys.stderr,
            flush=True,
        )
        try:
            return selective_expert_fused._selective_expert_moe_tkg(*args, **kwargs)
        except BaseException:
            import traceback

            print("KMM selective loop trace failed:\n" + traceback.format_exc(), file=sys.stderr, flush=True)
            raise

    traced._kmm = True
    traced.__wrapped__ = real
    moe_tkg_mod._selective_expert_moe_tkg = traced
    print("KMM selective loop installed", file=sys.stderr, flush=True)
    if os.environ.get(EAGER_ENV, "0") == "1":
        _install_eager()


# QWEN3_VL_MOE_EAGER_AFFINITIES=1 (with the batched experts): the router hands the experts kernel its top-k values
EAGER_ENV = "QWEN3_VL_MOE_EAGER_AFFINITIES"
# set only while the experts call that received the router's top-k values is traced
EAGER_LIVE_ENV = "_QWEN3_VL_MOE_EAGER_LIVE"


def _install_eager() -> None:
    """moe_block_tkg's router call returns the [1, k] top-k values (return_eager_affi) and skips the dense [1, E]
    one-hot scatter loop (skip_store_expert_affinities); its experts call gets them as expert_affinities_eager."""
    from nkilib.core.moe_block import moe_block_tkg as block_mod

    real_router, real_experts = block_mod._router_topk, block_mod._moe_tkg
    held = {}

    def router(*a, **kw):
        if kw.get("expert_index") is not None and kw["expert_index"].shape[0] == 1 and not kw.get("return_eager_affi"):
            kw.update(return_eager_affi=True, skip_store_expert_affinities=True)
            out = real_router(*a, **kw)
            held["eager"] = out[3]
            print("KMM router: eager top-k affinities, no dense scatter", file=sys.stderr, flush=True)
            return out
        return real_router(*a, **kw)

    def experts(*a, **kw):
        # moe_block_tkg always passes an expert_affinities_eager buffer in selective mode, filled only for MX
        # weights: replace it with the router's top-k values, and tell the expert loop (selective_expert_fused.py,
        # trace time) that they are live
        e = held.pop("eager", None)
        if e is None:
            return real_experts(*a, **kw)
        kw["expert_affinities_eager"] = e
        os.environ[EAGER_LIVE_ENV] = "1"
        try:
            return real_experts(*a, **kw)
        finally:
            os.environ.pop(EAGER_LIVE_ENV, None)

    block_mod._router_topk, block_mod._moe_tkg = router, experts
    print("KMM eager affinities installed", file=sys.stderr, flush=True)
