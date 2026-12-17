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


def group_enabled() -> bool:
    """QV_ATTN_QKV_ISPLIT_GROUP=1 (with QV_ATTN_BATCH_SHARD=1, attention split by KV head): each core computes only
    its own KV group's Q/K/V columns and skips the swap. Valid only if each core's attention, K/V cache write and
    downstream read only its own group's columns; the bench checks the output and both heads' cache rows."""
    return os.environ.get("QV_ATTN_QKV_ISPLIT_GROUP", "0") == "1"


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
        d, nq, nkv = cfg.d_head, cfg.n_q_heads, cfg.n_kv_heads
        # group mode: this core's columns are its KV group's (q heads of group sid, K head sid, V head sid), the ones
        # its half of a KV-head-sharded attention reads; no swap. Half mode: the column half, then swap.
        group = (group_enabled() and d and nq and nkv == ns and nq % ns == 0 and (nq + 2 * nkv) * d == I)
        if group:
            qg = nq // ns
            segs = [(sid * qg * d, qg * d), (nq * d + sid * d, d), ((nq + nkv) * d + sid * d, d)]
            # Beyond its group, each core needs: every head's K on the last core (it writes the K cache rows from its
            # SBUF), and every head's V on every core: _QKV_processing copies all V heads from each core into one
            # shared-HBM buffer (v_attention_hbm), so a core missing a head would race the other with zeros.
            for o in range(nkv):
                if o == sid:
                    continue
                if sid == ns - 1:
                    segs.append((nq * d + o * d, d))
                segs.append(((nq + nkv) * d + o * d, d))
        else:
            segs = [(sid * Ih, Ih)]
        Ih = sum(n for _, n in segs)  # local columns computed on this core
        f, cd = cfg.array_tiling_factor, cfg.array_tiling_dim
        it = Ih // f if (Ih <= tkg.F_MAX * f and Ih % f == 0) else tkg.F_MAX
        traced.append((cfg.H, I, Ih, f, it, "group" if group else "half"))

        out = sbm.alloc_heap((BxS, I), dtype=io_dtype, buffer=nl.sbuf)
        sbm.open_scope(name="qkv_isplit")
        if group:  # the columns this core does not compute are never read here; keep them finite. Only those
            # columns: a full-tile fill overlapping the evictions raced with them (one head's V row zero in the bench)
            cut, lo = sorted(segs), 0
            for g0, n in cut + [(I, 0)]:
                if g0 > lo:
                    nisa.memset(out[0:BxS, lo:g0], value=0)
                lo = max(lo, g0 + n)
        # this core's columns of every H row, in the hidden's column order: h = s*H0*H1s + h0*H1s + h1 sits at
        # hidden_sb[h0, :, s*H1s + h1]; local column l of w_sb is global column segs[k][0] + (l - local start of k)
        w_sb = sbm.alloc_stack((H0, ns, H1s, Ih), dtype=W.dtype, buffer=nl.sbuf, name="qkv_isplit_w")
        for s in range(ns):
            Ws = W.reshape_dim(dim=0, shape=(ns, H0, H1s)).select(dim=0, index=s)
            lo = 0
            for g0, n in segs:
                nisa.dma_copy(dst=w_sb.select(dim=1, index=s).slice(dim=2, start=lo, end=lo + n),
                              src=Ws.slice(dim=2, start=g0, end=g0 + n), dge_mode=nisa.dge_mode.hwdge)
                lo += n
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
        # evict: each local tile, cut at the segment boundaries, to its global columns
        bounds, lo = [], 0
        for g0, n in segs:
            bounds.append((lo, lo + n, g0))
            lo += n
        k = 0
        for g in range(n_groups):
            for c in range(f):
                off = (g * f + c) * it
                if off >= Ih:
                    break
                sz = min(it, Ih - off)
                for (a, b, g0) in bounds:
                    p0, p1 = max(a, off), min(b, off + sz)
                    if p0 >= p1:
                        continue
                    eng = nisa.engine.vector if k % 2 == 0 else nisa.engine.scalar
                    k += 1
                    nisa.tensor_copy(out[0:BxS, nl.ds(g0 + p0 - a, p1 - p0)],
                                     psums[g][nl.ds(cd * c, BxS), (p0 - off):(p1 - off)], engine=eng)
        if not group:
            # swap halves with the other core: mine goes to its [i0, i0+Ih), its half lands in my [i1, i1+Ih)
            i0, i1, other = sid * Ih, (1 - sid) * Ih, 1 - sid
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
        print(f"ATTN QKV ISPLIT traced: {len(traced)} projection(s) (H, I, I per core, array factor, i_tile, mode) "
              f"{sorted(set(traced))}", flush=True)
