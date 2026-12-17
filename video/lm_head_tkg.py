"""Decode lm_head on one rank's vocab shard: logits [1, V] = x [1, H] @ w_t [H, V], one token (QV_LOGITS_NKI=1).

Why: the compiled stock GEMV keeps the token stationary and streams the 311 MB shard through the PE array one
128-row stream at a time (~0.36 TB/s: ~0.8 ms a step, the no_logits ablation). Here:
- the vocab is split across the LNC's 2 cores (each core reads half the shard);
- per group of 4 x C vocab columns, the 16 H tiles of the token are stationary in 4 PE column quadrants
  (tile_position 0/32/64/96, as nkilib qkv_tkg's I-column tiling): 4 weight streams at once, each quadrant
  accumulating its own C output columns in its PSUM row (no cross-quadrant reduction);
- weights load on hwdge, one DMA a group ([128 h, 16 H tiles, 4C] of the pre-transposed [H, V] shard: 2 KB runs);
- each group's PSUM bank is copied to SBUF in one 128-lane copy and its 4 rows DMA'd to the output.
"""

import os

import nki.isa as nisa
import nki.language as nl


def lm_head_tkg(x, w_t):
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    _, n_prgs, prg_id = get_verified_program_sharding_info("lm_head_tkg", (0, 1), 2)
    H, V = w_t.shape
    P, QW, QD, C = 128, 32, 4, 256
    nH = H // P
    G = QD * C
    # bf16 logits, as the stock lm_head's output (its near-ties break the same way; a cast outside the kernel was
    # folded away by the compiler)
    out = nl.ndarray((1, V), dtype=w_t.dtype, buffer=nl.shared_hbm, name="qv_lm_logits")
    Vc = -(-V // n_prgs)
    v_lo, v_hi = prg_id * Vc, min(V, (prg_id + 1) * Vc)

    # the token on partitions: x_sb[p, t] = x[0, t * 128 + p]
    x_sb = nl.ndarray((P, nH), dtype=x.dtype, buffer=nl.sbuf, name="qv_lm_x")
    nisa.dma_copy(dst=x_sb, src=x.ap(pattern=[[1, P], [P, nH]], offset=0))

    for g0 in range(v_lo, v_hi, G):
        gw = min(G, v_hi - g0)
        w_sb = nl.ndarray((P, nH, G), dtype=w_t.dtype, buffer=nl.sbuf, name=f"qv_lm_w{g0}")
        nisa.dma_copy(dst=w_sb[0:P, 0:nH, 0:gw], src=w_t.ap(pattern=[[V, P], [P * V, nH], [1, gw]], offset=g0),
                      dge_mode=nisa.dge_mode.hwdge)
        ps = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.psum, name=f"qv_lm_ps{g0}")
        nq = -(-gw // C)
        for t in range(nH):
            for q in range(nq):
                cw = min(C, gw - q * C)
                nisa.nc_matmul(ps[nl.ds(QW * q, 1), 0:cw], x_sb[0:P, t:t + 1], w_sb[0:P, t, q * C:q * C + cw],
                               tile_position=(0, QW * q), tile_size=(P, QW), accumulate=(t > 0))
        st = nl.ndarray((P, C), dtype=w_t.dtype, buffer=nl.sbuf, name=f"qv_lm_st{g0}")
        nisa.tensor_copy(dst=st, src=ps)
        for q in range(nq):
            cw = min(C, gw - q * C)
            nisa.dma_copy(dst=out[0:1, g0 + q * C:g0 + q * C + cw], src=st[QW * q:QW * q + 1, 0:cw])
    if os.environ.get("QV_LM_BARRIER", "0") == "1" and n_prgs > 1:
        # each core writes half of the shared output: without a core barrier the reader can run before the other
        # core's half lands (the same race nkilib's tail megakernel notes for shared_hbm at LNC=2)
        nisa.core_barrier(out, (0, 1))
    return out
