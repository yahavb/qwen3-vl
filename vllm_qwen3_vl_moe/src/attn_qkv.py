"""Opt-in QWEN3_VL_MOE_ATTN_QKV_ICOL=1: decode attention's QKV projection (nkilib attention_block_tkg -> qkv_tkg) on
nkilib's I-column-tiled path, which upstream enables only for H == 3072. The default H-tiled path packs H chunks side by
side in the PE array and then adds the partial sums with single-partition vector adds from PSUM, about 2.7 us a layer
on the critical path at TP16; the I-tiled path packs output column tiles instead, with no reduction. Measured in SGLang
TP16: 209.55 -> 212.77 tok/s, GSM8K 0.97. From the video track (qwen3-vl e074e27).

vllm_neuron traces the kernel when the graph is compiled, so the config hook is installed once per process and prints
a marker each time it rewrites a config."""

import os
import sys

ENV = "QWEN3_VL_MOE_ATTN_QKV_ICOL"


def install() -> None:
    if os.environ.get(ENV, "0") != "1":
        return
    import importlib

    qkv_mod = importlib.import_module("nkilib.core.qkv.qkv_tkg")
    orig = qkv_mod._validate_and_create_config
    if getattr(orig, "_qkv_icol", False):
        return

    def patched(*args, **kwargs):
        cfg = orig(*args, **kwargs)
        if not cfg.use_I_column_tiling:
            f = cfg.array_tiling_factor
            cfg.use_I_column_tiling = True
            # the same i_tile rule as upstream's I-tiled branch
            cfg.i_tile_size = cfg.I // f if cfg.I <= qkv_mod.F_MAX * f else qkv_mod.F_MAX
            cfg.i_block_size = qkv_mod.NUM_PSUM_BANKS * cfg.i_tile_size
            print(f"{ENV} traced: qkv_tkg on the I-column path (H, I, array factor, i_tile) "
                  f"{(cfg.H, cfg.I, f, cfg.i_tile_size)}", file=sys.stderr, flush=True)
        return cfg

    patched._qkv_icol = True
    qkv_mod._validate_and_create_config = patched
    print(f"{ENV}=1: qkv_tkg config hook installed", file=sys.stderr, flush=True)
