"""In-trace swap for nkilib attention_block_tkg's QKV projection (QV_ATTN_QKV_ISPLIT=1): split the work across the two
cores of LNC2 by output column instead of by hidden size.

Upstream (qkv_tkg, LNC2): each core multiplies its half of H by all I = d*(q+2kv) = 2560 columns, then the cores
swap their partial sums (sendrecv of 2560 values) and add them on one partition (a single-lane vector add). In the
single-core profile of the fused kernel at the TP2 shapes, that exchange + add is ~4 us on the critical path of every
layer, between the QKV matmuls and the Q/K processing.

Here: each core already holds the whole normed hidden state (qkv_tkg runs the RMSNorm on all of H on both cores and
then slices its half), so each core multiplies ALL of H by HALF of the columns (1280), with the 4 column tiles side by
side in the PE array (the I-column-tiled scheme, no reduction), evicts its half, and the cores swap halves straight
into the other half of the output: no add. The same weight bytes per core (H x I/2 = H/2 x I).

How: while the kernel traces,
  - qkv.qkv_tkg is wrapped to capture the full [H, I] weight tensor;
  - qkv_tkg._fused_norm_and_load returns the full normed hidden [H0, BxS, H1] (not the core's H slice);
  - qkv_tkg._qkv_projection_sbuf_output (the SBUF-output path attention_block_tkg uses for B*S <= 128) is replaced.
Only for LNC2, no quantization, no bias; anything else falls through to upstream.
"""

import contextlib
import os


def enabled() -> bool:
    return os.environ.get("QV_ATTN_QKV_ISPLIT", "0") == "1"


@contextlib.contextmanager
def qkv_i_split():
    import importlib

    import nki.isa as nisa
    import nki.language as nl

    tkg = importlib.import_module("nkilib.core.qkv.qkv_tkg")
    disp = importlib.import_module("nkilib.core.qkv.qkv")
    from nkilib.core.utils.common_types import QuantizationType

    orig_entry = disp.qkv_tkg
    orig_load = tkg._fused_norm_and_load
    orig_proj = tkg._qkv_projection_sbuf_output
    weights, traced = [], []

    # one decision per qkv_tkg call, shared by the load and the projection (they must agree on the hidden's shape)
    def eligible(kwargs):
        return (not args_positional[0] and kwargs.get("output_in_sbuf") and kwargs.get("qkv_bias") is None
                and kwargs.get("quantization_type", QuantizationType.NONE) == QuantizationType.NONE
                and not kwargs.get("fused_add") and not kwargs.get("transposed_in"))

    args_positional = [False]

    def entry(*args, **kwargs):
        args_positional[0] = len(args) > 0
        weights.append(kwargs.get("qkv_w") if eligible(kwargs) else None)
        try:
            return orig_entry(*args, **kwargs)
        finally:
            weights.pop()

    def applies(cfg, quantization_type, qkv_bias):
        return bool(weights) and weights[-1] is not None and cfg.num_shards == 2 and cfg.I % 2 == 0 \
            and cfg.H1 % 2 == 0

    def load(*args, **kwargs):
        cfg = kwargs.get("cfg")
        if args or cfg is None or not applies(cfg, None, None):
            return orig_load(*args, **kwargs)
        sid, h1s = cfg.shard_id, cfg.H1_shard
        cfg.shard_id, cfg.H1_shard = 0, cfg.H1  # the slice after the norm becomes the whole of H
        try:
            return orig_load(*args, **kwargs)
        finally:
            cfg.shard_id, cfg.H1_shard = sid, h1s

    def proj(hidden_sb, qkv_w, qkv_bias, cfg, sbm, io_dtype, quantization_type=QuantizationType.NONE,
             quant_config=None):
        if not applies(cfg, quantization_type, qkv_bias):
            return orig_proj(hidden_sb, qkv_w, qkv_bias, cfg, sbm, io_dtype, quantization_type, quant_config)
        W = weights[-1]  # [H, I] @ HBM
        ns, sid, H0, H1s, BxS, I = cfg.num_shards, cfg.shard_id, cfg.H0, cfg.H1 // 2, cfg.BxS, cfg.I
        Ih = I // ns
        i0, i1 = sid * Ih, (1 - sid) * Ih
        f, cd = cfg.array_tiling_factor, cfg.array_tiling_dim
        it = Ih // f if (Ih <= tkg.F_MAX * f and Ih % f == 0) else tkg.F_MAX
        traced.append((cfg.H, I, Ih, f, it))

        out = sbm.alloc_heap((BxS, I), dtype=io_dtype, buffer=nl.sbuf)
        sbm.open_scope(name="qkv_isplit")
        # this core's column half of every H row, in the hidden's column order: h = s*H0*H1s + h0*H1s + h1 sits at
        # hidden_sb[h0, :, s*H1s + h1]
        w_sb = sbm.alloc_stack((H0, ns, H1s, Ih), dtype=W.dtype, buffer=nl.sbuf, name="qkv_isplit_w")
        for s in range(ns):
            src = W.reshape_dim(dim=0, shape=(ns, H0, H1s)).select(dim=0, index=s).slice(dim=2, start=i0,
                                                                                            end=i0 + Ih)
            nisa.dma_copy(dst=w_sb.select(dim=1, index=s), src=src, dge_mode=nisa.dge_mode.hwdge)
        n_groups = -(-Ih // (it * f))
        psums = [nl.ndarray((min(128, cd * f), it), dtype=nl.float32, buffer=nl.psum, name=f"qkv_isplit_ps{g}")
                 for g in range(n_groups)]
        for s in range(ns):
            for h1 in range(H1s):
                x_tile = hidden_sb.select(dim=2, index=s * H1s + h1)  # [H0, BxS]
                w_row = w_sb.select(dim=1, index=s).select(dim=1, index=h1)  # [H0, Ih]
                for g in range(n_groups):
                    for c in range(f):
                        off = (g * f + c) * it
                        if off >= Ih:
                            break
                        sz = min(it, Ih - off)
                        nisa.nc_matmul(psums[g][nl.ds(cd * c, BxS), 0:sz], x_tile, w_row.slice(dim=1, start=off,
                                                                                               end=off + sz),
                                       tile_position=(0, cd * c), tile_size=(H0, cd))
        for g in range(n_groups):
            for c in range(f):
                off = (g * f + c) * it
                if off >= Ih:
                    break
                sz = min(it, Ih - off)
                eng = nisa.engine.vector if c % 2 == 0 else nisa.engine.scalar
                nisa.tensor_copy(out[0:BxS, nl.ds(i0 + off, sz)], psums[g][nl.ds(cd * c, BxS), 0:sz], engine=eng)
        # swap halves with the other core: mine goes to its [i0, i0+Ih), its half lands in my [i1, i1+Ih)
        other = 1 - sid
        nisa.sendrecv(src=out[0:BxS, nl.ds(i0, Ih)], dst=out[0:BxS, nl.ds(i1, Ih)], send_to_rank=other,
                      recv_from_rank=other, pipe_id=0)
        sbm.close_scope()
        return out

    disp.qkv_tkg = entry
    tkg._fused_norm_and_load = load
    tkg._qkv_projection_sbuf_output = proj
    try:
        yield
    finally:
        disp.qkv_tkg = orig_entry
        tkg._fused_norm_and_load = orig_load
        tkg._qkv_projection_sbuf_output = orig_proj
        print(f"ATTN QKV ISPLIT traced: {len(traced)} projection(s) (H, I, I per core, array factor, i_tile) "
              f"{sorted(set(traced))}", flush=True)
