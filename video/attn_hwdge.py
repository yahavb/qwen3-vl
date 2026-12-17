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


def batch_shard_enabled() -> bool:
    return os.environ.get("QV_ATTN_BATCH_SHARD", "0") == "1"


@contextlib.contextmanager
def attention_batch_sharded():
    """QV_ATTN_BATCH_SHARD=1: the attention core (attention_tkg) splits the 2 cores by (batch x kv head) instead of
    by context. With GQA it folds kv_heads into the batch (B_folded = 2 at TP2), so each core takes one KV head and
    its 8 query heads over the whole cache: no cross-core softmax merge. Upstream picks batch sharding only when
    B*q*S fills the 128 partitions or the context is <= 256; at 1 token, 8 heads and 1024 context it splits the
    context, and the per-layer profile shows a ~6 us GpSimd exchange between the cores plus waits."""
    import importlib

    utils = importlib.import_module("nkilib.core.attention.attention_tkg_utils")
    core = importlib.import_module("nkilib.core.attention.attention_tkg")
    block = importlib.import_module("nkilib.experimental.transformer.attention_block_tkg")
    orig = utils.is_batch_sharded
    calls = []

    def patched(bs, q_head, s_active, curr_sprior, p_max, fuse_rope=False):
        r = orig(bs, q_head, s_active, curr_sprior, p_max, fuse_rope) or (bs % 2 == 0 and not fuse_rope)
        calls.append((bs, q_head, s_active, curr_sprior, r))
        return r

    mods = [m for m in (utils, core, block) if getattr(m, "is_batch_sharded", None) is orig]
    for m in mods:
        m.is_batch_sharded = patched
    try:
        yield
    finally:
        for m in mods:
            m.is_batch_sharded = orig
        print(f"ATTN BATCH SHARD traced: {len(calls)} decision(s) (bs, q_head, s_active, s_prior, sharded) "
              f"{sorted(set(calls))}", flush=True)


def act_trim_enabled() -> bool:
    """QV_ATTN_ACT_TRIM=1: the kernel's RMSNorms (the in-kernel input norm via nkilib rmsnorm_tkg, the Q/K norm in
    attention_block_tkg) compute square and rsqrt without the Scalar engine's activation table.

    Why: every switch of the Scalar activation function loads a table, ~1.3 us each; the chained single-core attention
    profile shows 2 loads a call (rsqrt for the norms, exp for softmax) on the critical path. With the norms off the
    table only exp is left. Same approach as the text track (sglang-neuron q3vl-acttrim 609a2ca).

    How: while the kernel traces, `nisa` in those two modules is a proxy whose activation() keeps every function but
    square and rsqrt. square -> a Vector multiply x*x; rsqrt(data*scale + bias) -> one Vector tensor_scalar
    (multiply, add) and one GpSimd rsqrt (the ALU rsqrt is GpSimd-only, SBUF-only)."""
    return os.environ.get("QV_ATTN_ACT_TRIM", "0") in ("1", "norm", "qk")


class _NisaActTrim:
    def __init__(self, nisa, nl, tag):
        self._nisa, self._nl, self._tag, self.calls = nisa, nl, tag, {"square": 0, "rsqrt": 0}

    def __getattr__(self, name):
        return getattr(self._nisa, name)

    def activation(self, *args, **kwargs):
        nisa, nl = self._nisa, self._nl
        names = ("dst", "op", "data", "bias", "scale")
        b = dict(zip(names, args))
        b.update(kwargs)
        op, dst, data = b.get("op"), b.get("dst"), b.get("data")
        scale, bias = b.get("scale", 1.0), b.get("bias")
        if set(b) - set(names) or dst is None or data is None:
            return nisa.activation(*args, **kwargs)
        if op is nl.square and bias is None and scale in (None, 1.0):
            self.calls["square"] += 1
            return nisa.tensor_tensor(dst, data, data, nl.multiply)
        if op is nl.rsqrt and isinstance(scale, (int, float)) and getattr(dst, "buffer", None) == nl.sbuf:
            self.calls["rsqrt"] += 1
            if bias is None:
                nisa.tensor_scalar(dst=dst, data=data, op0=nl.multiply, operand0=float(scale),
                                   engine=nisa.engine.vector)
            else:
                nisa.tensor_scalar(dst=dst, data=data, op0=nl.multiply, operand0=float(scale), op1=nl.add,
                                   operand1=bias, engine=nisa.engine.vector)
            return nisa.tensor_scalar(dst=dst, data=dst, op0=nl.rsqrt, operand0=None, engine=nisa.engine.gpsimd)
        return nisa.activation(*args, **kwargs)


@contextlib.contextmanager
def act_table_trim():
    import importlib

    import nki.isa as nisa
    import nki.language as nl

    # QV_ATTN_ACT_TRIM=norm: only the input norm (rmsnorm_tkg); =qk: only the Q/K norm (attention_block_tkg)
    which = os.environ.get("QV_ATTN_ACT_TRIM", "1")
    names = {"norm": ("nkilib.core.subkernels.rmsnorm_tkg",),
             "qk": ("nkilib.experimental.transformer.attention_block_tkg",)}.get(
        which, ("nkilib.core.subkernels.rmsnorm_tkg", "nkilib.experimental.transformer.attention_block_tkg"))
    mods = [importlib.import_module(m) for m in names]
    saved = {m: m.nisa for m in mods}
    proxies = {m: _NisaActTrim(nisa, nl, m.__name__.rsplit(".", 1)[-1]) for m in mods}
    for m, p in proxies.items():
        m.nisa = p
    try:
        yield
    finally:
        for m, n in saved.items():
            m.nisa = n
        print("ATTN ACT TRIM traced: " + ", ".join(
            f"{p._tag} square->vector {p.calls['square']}x rsqrt->vector+gpsimd {p.calls['rsqrt']}x"
            for p in proxies.values()), flush=True)


def maybe():
    import qkv_isplit  # QV_ATTN_QKV_ISPLIT=1: the QKV work split across the 2 cores by column

    stack = contextlib.ExitStack()
    if batch_shard_enabled():
        stack.enter_context(attention_batch_sharded())
    if qkv_isplit.enabled():
        stack.enter_context(qkv_isplit.qkv_i_split())
    if icol_enabled():
        stack.enter_context(qkv_i_column_tiling())
    if enabled():
        stack.enter_context(hwdge_weight_loads())
    if act_trim_enabled():
        stack.enter_context(act_table_trim())
    return stack
