"""Opt-in QWEN3_VL_MOE_NORM_DMA_LOAD=1: nkilib's fused-kernel input norms (the decode attention block's and the
selective MoE block's rmsnorm, both via norm_tkg_utils.load_input_to_sbuf) load x [T, H] into their [128, T, H1] SBUF
layout with one permuted strided DMA instead of a contiguous load plus nc_transposes on the PE array. nkilib takes the
transpose path for H <= _CONTIGUOUS_LOAD_H_THRESHOLD (2048, exactly this model's H); at T = 1 that is ~32 PE
instructions a kernel. SGLang TP16: 215.25 -> 225.30 tok/s, GSM8K 0.97, layer 91.6 -> 86.3 us.

vllm_neuron traces the kernels when the graph is compiled, so the threshold is lowered once per process; the loader is
wrapped so each traced call that takes the DMA path prints a marker."""

import os
import sys

ENV = "QWEN3_VL_MOE_NORM_DMA_LOAD"


def install() -> None:
    if os.environ.get(ENV, "0") != "1":
        return
    import importlib

    mod = importlib.import_module("nkilib.core.subkernels.norm_tkg_utils")
    if getattr(mod.load_input_to_sbuf, "_norm_dma", False):
        return
    old = mod._CONTIGUOUS_LOAD_H_THRESHOLD
    mod._CONTIGUOUS_LOAD_H_THRESHOLD = 0
    orig = mod.load_input_to_sbuf

    def load_input_to_sbuf(input_hbm, input_sb, num_H_shards, *args, **kwargs):
        print(f"{ENV} traced: norm input {tuple(input_hbm.shape)} -> {tuple(input_sb.shape)} by strided DMA "
              f"(threshold {mod._CONTIGUOUS_LOAD_H_THRESHOLD})", file=sys.stderr, flush=True)
        return orig(input_hbm, input_sb, num_H_shards, *args, **kwargs)

    load_input_to_sbuf._norm_dma = True
    mod.load_input_to_sbuf = load_input_to_sbuf
    # modules that bound the loader by name at import
    for name in ("nkilib.core.subkernels.rmsnorm_tkg", "nkilib.core.subkernels.layernorm_tkg"):
        m = importlib.import_module(name)
        if getattr(m, "load_input_to_sbuf", None) is orig:
            m.load_input_to_sbuf = load_input_to_sbuf
    print(f"{ENV}=1: norm_tkg_utils contiguous-load threshold {old} -> 0", file=sys.stderr, flush=True)
