"""In-trace swaps for nkilib attention_block_tkg.

QV_ATTN_QKV_ICOL=1: the QKV projection on nkilib's I-column-tiled path (enabled upstream only for H == 3072). The
default H-tiled path packs 4 H chunks side by side in the PE array (32-column tiles) and must then add the 4 partial
sums: 4 x 5 single-partition vector adds of 512 columns, ~0.6 us each, read from PSUM, on the critical path (the
chained single-core profile: vector TENSOR_TENSOR the top engine op, ~15 us a layer). The I-tiled path packs 4 output
column tiles instead: same input, different outputs, no reduction.

QV_ATTN_HWDGE=1: its QKV and O-projection weight loads on the
hardware DMA queues instead of the software (GpSimd-driven) ones.

Why: the single-core profile of the fused kernel at the TP2 shapes (H=2048, 16 q / 2 kv heads) shows 466 of 479 MB
read per graph going through software DGE (143k packets, ~3.2 KB each), the GpSimd engine 60% busy driving it, and
hardware DGE ~1%. nkilib's qkv_tkg / output_projection_tkg call nisa.dma_copy without a dge_mode. The experts kernel
got its loads near the HBM floor once they were on hwdge (video/batched_experts_tp2.py).

How: while the kernel traces, the `nisa` name inside those two modules points at a proxy whose dma_copy defaults
dge_mode to hwdge (an explicit dge_mode is kept). Everything else in the kernel (K/V cache reads and the in-kernel
cache write, attention) is unchanged.
"""

import contextlib
import os


def enabled() -> bool:
    return os.environ.get("QV_ATTN_HWDGE", "0") == "1"


class _NisaHwdge:
    def __init__(self, nisa, tag):
        self._nisa, self._tag, self.calls = nisa, tag, 0

    def __getattr__(self, name):
        return getattr(self._nisa, name)

    def dma_copy(self, *args, **kwargs):
        if kwargs.get("dge_mode") is None:
            kwargs["dge_mode"] = self._nisa.dge_mode.hwdge
            self.calls += 1
        return self._nisa.dma_copy(*args, **kwargs)


@contextlib.contextmanager
def hwdge_weight_loads():
    import importlib

    import nki.isa as nisa

    # by module path: the packages also export functions of the same names
    qkv_mod = importlib.import_module("nkilib.core.qkv.qkv_tkg")
    op_mod = importlib.import_module("nkilib.core.output_projection.output_projection_tkg")

    proxies = {m: _NisaHwdge(nisa, m.__name__.rsplit(".", 1)[-1]) for m in (qkv_mod, op_mod)}
    for m, p in proxies.items():
        m.nisa = p
    try:
        yield
    finally:
        for m in proxies:
            m.nisa = nisa
        print("ATTN HWDGE traced: " + ", ".join(f"{p._tag} {p.calls} dma_copy -> hwdge" for p in proxies.values()),
              flush=True)


def icol_enabled() -> bool:
    return os.environ.get("QV_ATTN_QKV_ICOL", "0") == "1"


@contextlib.contextmanager
def qkv_i_column_tiling():
    import importlib

    qkv_mod = importlib.import_module("nkilib.core.qkv.qkv_tkg")
    orig = qkv_mod._validate_and_create_config
    seen = []

    def patched(*args, **kwargs):
        cfg = orig(*args, **kwargs)
        if not cfg.use_I_column_tiling:
            f = cfg.array_tiling_factor
            cfg.use_I_column_tiling = True
            # the same i_tile rule as upstream's I-tiled branch
            cfg.i_tile_size = cfg.I // f if cfg.I <= qkv_mod.F_MAX * f else qkv_mod.F_MAX
            cfg.i_block_size = qkv_mod.NUM_PSUM_BANKS * cfg.i_tile_size
        seen.append((cfg.H, cfg.I, cfg.array_tiling_factor, cfg.i_tile_size))
        return cfg

    qkv_mod._validate_and_create_config = patched
    try:
        yield
    finally:
        qkv_mod._validate_and_create_config = orig
        print(f"ATTN QKV ICOL traced: {len(seen)} config(s) (H, I, array factor, i_tile) {sorted(set(seen))}", flush=True)


def maybe():
    import qkv_isplit  # QV_ATTN_QKV_ISPLIT=1: the QKV work split across the 2 cores by column

    stack = contextlib.ExitStack()
    if qkv_isplit.enabled():
        stack.enter_context(qkv_isplit.qkv_i_split())
    if icol_enabled():
        stack.enter_context(qkv_i_column_tiling())
    if enabled():
        stack.enter_context(hwdge_weight_loads())
    return stack
