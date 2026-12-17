"""All K routed experts of one decode token in one pass, for a per-rank intermediate I > 64 (TP2: I = 384).

Generalizes the text track's batched_experts_t1 (sglang-neuron q3vl-batched 3619c34, which needs 2I <= 128):
- loads (per group of G experts, double-buffered): one hwdge DMA per expert for its gate/up, [H0, H1_shard, 2, I] (h = h0 * H1_shard + h1), so each partition
  reads H1_shard consecutive H rows of [H, 2, I] in one contiguous run (8 x 2I x 2 B = 12 KB here, against the
  768-byte packets of nkilib's per-tile loads); down rows in 128-row I tiles [128, H_per_shard]; all issued first
- gate/up: the token's H tile stationary (one LDWEIGHTS per H tile reused by every expert of a group), each expert's
  [128 H, 2I] row moving in <= 512-column pieces that never cross a PSUM bank; result [1, G * 2I] in banks 0..
- per group of G experts: one LNC exchange, one silu, one multiply, one routing-weight scale over [1, G, I]
- down: per expert and 128-row I tile, the activation column stationary, the weight rows moving 512 H columns per
  matmul, every expert and tile summed in acc (the non-swap down's PSUM banks, the top ones)
PSUM: gate/up 3 banks (G = 2 at I = 384), transpose bank 3, acc the top banks."""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.moe.moe_tkg.mlp_tkg_gate_up_projection import _clamp_lower_upper_limit
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil, get_nl_act_fn_from_type


def batched_experts_tp2(hidden, expert_idx, token_idx, gate_up_all, down_all, affinity, acc, params, dims, sbm):
    import os as _os

    H0, I, H1s, K, Hs, n = dims.H0, dims.I, dims.H1_shard, dims.K, dims.H_per_shard, dims._psum_fmax
    P0 = dims._pmax
    W = 2 * I
    nI = div_ceil(I, P0)
    kernel_assert(not params.quant_params.is_quant(), "batched experts is bf16 only")
    kernel_assert(params.bias_params.gate_proj_bias_tensor is None, "batched experts has no bias support")
    kernel_assert(H0 * H1s == Hs, "batched experts expects H_per_shard = H0 * H1_shard")
    n_acc = len(acc)
    G = max(1, ((dims._psum_bmax - n_acc - 1) * n) // W)  # experts a group: gate/up banks + 1 transpose bank fit
    G = min(G, K, int(_os.environ.get("QV_BX_G", str(G))))  # experts a group (QV_BX_G caps it)
    n_gu_banks = div_ceil(G * W, n)
    kernel_assert(n_gu_banks + 1 + n_acc <= dims._psum_bmax, f"PSUM: {n_gu_banks} + 1 + {n_acc} banks")
    prefix = sbm.get_name_prefix()
    auto = sbm.is_auto_alloc()

    def psum(shape, bank, name):
        return nl.ndarray(shape, dtype=nl.float32, buffer=nl.psum, name=f"{prefix}{name}",
                          address=None if auto else (0, bank * n * 4))

    # weights load per group of G experts into one of n_buf buffer sets (all K at once overflows SBUF: 8 x 18 KB a
    # partition); with 2 sets the next group's loads overlap this group's compute
    n_buf = int(_os.environ.get("QV_BX_BUFS", "2"))
    off = dims.H1_offset * H0
    bufs = []
    for s_i in range(n_buf):
        sets = []
        for e in range(G):
            g_sb = sbm.alloc_stack((H0, H1s, 2, I), dtype=gate_up_all.dtype, name=f"bx_gu_{s_i}_{e}", buffer=nl.sbuf)
            d_tiles = [sbm.alloc_stack((min(P0, I - t * P0), Hs), dtype=down_all.dtype, name=f"bx_dn_{s_i}_{e}_{t}",
                                       buffer=nl.sbuf) for t in range(nI)]
            sets.append((g_sb, d_tiles))
        bufs.append(sets)
    gu_w, dn_w = [None] * K, [None] * K

    # QV_BX_LOAD: interleaved = per expert gate/up then down on one queue (a group's last gate/up waits behind the
    # earlier experts' downs); gu_first = the group's gate/ups, then its downs; two_queues = gate/up on the sync
    # engine's queue, down on the scalar engine's queue
    mode = _os.environ.get("QV_BX_LOAD", "interleaved")
    gu_q = {"engine": nisa.engine.sync} if mode == "two_queues" else {}
    dn_q = {"engine": nisa.engine.scalar} if mode == "two_queues" else {}

    def load(k0):
        sets = bufs[(k0 // G) % n_buf]
        ks = list(range(k0, min(K, k0 + G)))
        offs = {k: expert_idx.ap(pattern=[[K, 1], [1, 1]], offset=token_idx * K + k) for k in ks}

        def gu_load(k):
            g_sb = sets[k - k0][0]
            g_view = gate_up_all.select(dim=0, index=offs[k]).slice(dim=0, start=off, end=off + Hs).reshape_dim(
                dim=0, shape=(H0, H1s))
            nisa.dma_copy(dst=g_sb, src=g_view, dge_mode=nisa.dge_mode.hwdge, **gu_q)
            gu_w[k] = g_sb.flatten_dims(2, 3)  # [H0, H1s, 2I]

        def dn_load(k):
            d_tiles = sets[k - k0][1]
            for t, d_sb in enumerate(d_tiles):
                rows = min(P0, I - t * P0)
                nisa.dma_copy(dst=d_sb, src=down_all.select(dim=0, index=offs[k]).slice(dim=0, start=t * P0, end=t * P0 + rows)
                              .slice(dim=1, start=off, end=off + Hs), dge_mode=nisa.dge_mode.hwdge, **dn_q)
            dn_w[k] = d_tiles

        if mode == "interleaved":
            for k in ks:
                gu_load(k)
                dn_load(k)
        else:
            for k in ks:
                gu_load(k)
            for k in ks:
                dn_load(k)

    for s_i in range(n_buf - 1 if n_buf > 1 else 1):  # the first n_buf - 1 groups before any compute
        if s_i * G < K and (s_i == 0 or _os.environ.get("QV_BX_COMPUTE_ONLY", "0") != "1"):
            load(s_i * G)
    h1_dim = dims.hidden_layout.get_h1_dim()
    first_down = True
    pack = _os.environ.get("QV_BX_PACK", "0") == "1"
    QD, QW = 4, 32  # quadrants, columns a quadrant (T = 1)
    down_seen = set()
    import fused_gate_up as _fgu

    _fgu.ACC_QUADS = QD if pack else 1  # noswap_down_store sums acc rows 0/32/64/96
    pack_reduce = _os.environ.get("QV_BX_PACK_REDUCE", "pe")  # pe | vector
    sel = None
    if pack and pack_reduce == "pe":
        sel = sbm.alloc_stack((P0, 1), dtype=nl.bfloat16, name="bx_sel", buffer=nl.sbuf)
        nisa.memset(sel, value=0.0)
        for q in range(QD):
            nisa.memset(sel[QW * q:QW * q + 1, 0:1], value=1.0)
    if _os.environ.get("QV_BX_LOADS_ONLY", "0") == "1":
        # timing only (wrong output): the same weight loads, no compute; one tiny matmul per group keeps each load
        # consumed and acc written
        for k0 in range(0, K, G):
            if n_buf > 1 and k0 + G < K:
                load(k0 + G)
            for e in range(min(G, K - k0)):
                x = hidden.select(dim=h1_dim, index=0)
                for c in range(n_acc):
                    nisa.nc_matmul(acc[c][0:1, 0:1], x, gu_w[k0 + e].select(dim=1, index=H1s - 1)[0:H0, 0:1],
                                   accumulate=not first_down)
                    nisa.nc_matmul(acc[c][0:1, 0:1], dn_w[k0 + e][-1][0:1, 0:1], dn_w[k0 + e][-1][0:1, 0:1],
                                   accumulate=True)
                first_down = False
            if n_buf == 1 and k0 + G < K:
                load(k0 + G)
        return
    lanes = _os.environ.get("QV_BX_LANES", "0") == "1" and not pack and I % P0 == 0
    aff128 = None
    if lanes:
        # the routing weights on every lane: ones [1, 128] stationary x affinity row [1, K] -> [128, K]
        ones_r = sbm.alloc_stack((1, P0), dtype=nl.float32, name="bx_ones_r", buffer=nl.sbuf)
        nisa.memset(ones_r, value=1.0)
        aff_row = affinity.ap(pattern=[[K, 1], [1, K]], offset=0)
        aff_ps = psum((P0, K), div_ceil(G * W, n), "bx_aff_ps")
        nisa.nc_matmul(aff_ps[0:P0, 0:K], ones_r[0:1, 0:P0], aff_row)
        aff128 = sbm.alloc_stack((P0, K), dtype=nl.float32, name="bx_aff128", buffer=nl.sbuf)
        nisa.tensor_copy(dst=aff128, src=aff_ps[0:P0, 0:K])
        print(f"KMM batched experts lanes: gate/up row on 128 lanes before the exchange and activation", flush=True)
    for k0 in range(0, K, G):
        g = min(G, K - k0)
        compute_only = _os.environ.get("QV_BX_COMPUTE_ONLY", "0") == "1"  # timing: only group 0 is loaded
        if compute_only and k0 > 0:
            for e in range(g):
                gu_w[k0 + e], dn_w[k0 + e] = gu_w[e], dn_w[e]
        elif n_buf > 1 and k0 + G < K and not compute_only:
            # every set ahead: groups k0+G .. k0+(n_buf-1)*G (the first n_buf-1 are loaded before the loop)
            nxt = k0 + (n_buf - 1) * G
            if nxt < K:
                load(nxt)
        gu_ps = [psum((P0, n), b, f"bx_gu_ps{k0}_{b}") for b in range(div_ceil(g * W, n))]
        # gate/up: [1, g * 2I]; expert e's columns [e * W, (e + 1) * W) cut at bank boundaries
        pieces = []
        for e in range(g):
            c = 0
            while c < W:
                col = e * W + c
                b, o = col // n, col % n
                size = min(W - c, n - o)
                pieces.append((e, c, size, b, o))
                c += size
        if pack:
            # QV_BX_PACK: four H tiles side by side in the PE array (32-column quadrants, PSUM rows 0/32/64/96),
            # as nkilib's column tiling; quadrant q accumulates H tiles q, q+4, ...; rows summed after
            for hq in range(0, H1s, QD):
                for e, c, size, b, o in pieces:
                    for q in range(min(QD, H1s - hq)):
                        h1 = hq + q
                        nisa.nc_matmul(gu_ps[b][nl.ds(QW * q, 1), o:o + size], hidden.select(dim=h1_dim, index=h1),
                                       gu_w[k0 + e].select(dim=1, index=h1).slice(dim=1, start=c, end=c + size),
                                       tile_position=(0, QW * q), tile_size=(H0, QW), accumulate=(hq > 0))
        else:
            for h1 in range(H1s):
                x = hidden.select(dim=h1_dim, index=h1)  # [H0, 1]
                for e, c, size, b, o in pieces:
                    nisa.nc_matmul(gu_ps[b][0:1, o:o + size], x,
                                   gu_w[k0 + e].select(dim=1, index=h1).slice(dim=1, start=c, end=c + size),
                                   accumulate=(h1 > 0))
        gu = sbm.alloc_stack((1, g * W), dtype=nl.float32, name=f"bx_gu{k0}", buffer=nl.sbuf, align=4)
        if pack and pack_reduce == "pe":
            # the quadrant rows summed on the PE: all 128 PSUM rows to SBUF bf16 in one 128-lane copy, then one
            # matmul with a 0/1 selector [128, 1] (ones at rows 0/32/64/96) back into row 0 (single-lane vector
            # adds of 3 rows were 55% of the time)
            for b in range(len(gu_ps)):
                lo, hi = b * n, min(g * W, (b + 1) * n)
                q_sb = sbm.alloc_stack((P0, n), dtype=nl.bfloat16, name=f"bx_q{k0}_{b}", buffer=nl.sbuf)
                nisa.tensor_copy(dst=q_sb[0:P0, 0:hi - lo], src=gu_ps[b][0:P0, 0:hi - lo])
                nisa.nc_matmul(gu_ps[b][0:1, 0:hi - lo], sel, q_sb[0:P0, 0:hi - lo], accumulate=False)
                nisa.tensor_copy(dst=gu[0:1, lo:hi], src=gu_ps[b][0:1, 0:hi - lo])
        else:
            for b in range(len(gu_ps)):
                lo, hi = b * n, min(g * W, (b + 1) * n)
                nisa.tensor_copy(dst=gu[0:1, lo:hi], src=gu_ps[b][0:1, 0:hi - lo])
                for q in range(1, min(QD, H1s) if pack else 1):
                    nisa.tensor_tensor(dst=gu[0:1, lo:hi], data1=gu[0:1, lo:hi],
                                       data2=gu_ps[b][nl.ds(QW * q, 1), 0:hi - lo], op=nl.add)
        if lanes:
            # QV_BX_LANES: the gate/up row [1, g * 2I] onto 128 lanes first (one PE transpose per 128 columns: column j
            # of [128, g * 2I / 128] = row columns [128 j, 128 j + 128)), then the core exchange, silu, multiplies on
            # [128, g, 2, nI]: the result is already the down's stationary layout [I rows, g * nI]. On one lane these
            # were ~6.5 us a group (2304-wide add 2.1, silu 1.2, two multiplies 1.1 each; experts bench profile).
            nP = g * W // P0
            tg = psum((P0, nP), len(gu_ps), f"bx_tg{k0}")
            for j in range(nP):
                nisa.nc_transpose(dst=tg[0:P0, j:j + 1], data=gu[0:1, j * P0:(j + 1) * P0])
            gl = sbm.alloc_stack((P0, nP), dtype=nl.float32, name=f"bx_gl{k0}", buffer=nl.sbuf)
            nisa.tensor_copy(dst=gl, src=tg)
            if dims.num_shards > 1:
                recv = sbm.alloc_stack((P0, nP), dtype=nl.float32, name=f"bx_recvl{k0}", buffer=nl.sbuf)
                nisa.sendrecv(src=gl, dst=recv, send_to_rank=(1 - dims.shard_id), recv_from_rank=(1 - dims.shard_id),
                              pipe_id=0)
                nisa.tensor_tensor(dst=gl, data1=gl, data2=recv, op=nl.add)
            g4 = gl.reshape_dim(dim=1, shape=(g, 2, nI))
            gate_v, up_v = g4.select(dim=2, index=0), g4.select(dim=2, index=1)  # [128, g, nI]
            _clamp_lower_upper_limit(gate_v, params.gate_clamp_lower_limit, params.gate_clamp_upper_limit)
            nisa.activation(dst=gate_v, op=get_nl_act_fn_from_type(params.activation_fn), data=gate_v, scale=1.0)
            _clamp_lower_upper_limit(up_v, params.up_clamp_lower_limit, params.up_clamp_upper_limit)
            actl = sbm.alloc_stack((P0, g * nI), dtype=nl.float32, name=f"bx_actl{k0}", buffer=nl.sbuf)
            actl3 = actl.reshape_dim(dim=1, shape=(g, nI))
            nisa.tensor_tensor(dst=actl3, data1=gate_v, data2=up_v, op=nl.multiply)
            aff_l = aff128.ap(pattern=[[K, P0], [1, g], [0, nI]], offset=k0)  # experts k0.., broadcast over I tiles
            nisa.tensor_tensor(dst=actl3, data1=actl3, data2=aff_l, op=nl.multiply)
            act_t = sbm.alloc_stack((P0, g * nI), dtype=down_all.dtype, name=f"bx_act_t{k0}", buffer=nl.sbuf)
            nisa.tensor_copy(dst=act_t, src=actl)
        else:
            if dims.num_shards > 1:
                recv = sbm.alloc_stack((1, g * W), dtype=nl.float32, name=f"bx_recv{k0}", buffer=nl.sbuf, align=4)
                nisa.sendrecv(src=gu, dst=recv, send_to_rank=(1 - dims.shard_id), recv_from_rank=(1 - dims.shard_id),
                              pipe_id=0)
                nisa.tensor_tensor(dst=gu, data1=gu, data2=recv, op=nl.add)

            g4 = gu.reshape_dim(dim=1, shape=(g, 2, I))
            gate_v, up_v = g4.select(dim=2, index=0), g4.select(dim=2, index=1)  # [1, g, I]
            _clamp_lower_upper_limit(gate_v, params.gate_clamp_lower_limit, params.gate_clamp_upper_limit)
            nisa.activation(dst=gate_v, op=get_nl_act_fn_from_type(params.activation_fn), data=gate_v, scale=1.0)
            _clamp_lower_upper_limit(up_v, params.up_clamp_lower_limit, params.up_clamp_upper_limit)
            act = sbm.alloc_stack((1, g * I), dtype=nl.float32, name=f"bx_act{k0}", buffer=nl.sbuf, align=4)
            act3 = act.reshape_dim(dim=1, shape=(g, I))
            nisa.tensor_tensor(dst=act3, data1=gate_v, data2=up_v, op=nl.multiply)
            aff_b = affinity.ap(pattern=[[K, 1], [1, g], [0, I]], offset=k0)  # row 0, experts k0.., broadcast over I
            nisa.tensor_tensor(dst=act3, data1=act3, data2=aff_b, op=nl.multiply)

            # [1, 128] pieces of each expert's activation -> columns of one [128, g * nI] PSUM tile, one cast to bf16
            tp = psum((P0, g * nI), len(gu_ps), f"bx_tp{k0}")
            for e in range(g):
                for t in range(nI):
                    rows = min(P0, I - t * P0)
                    j = e * nI + t
                    nisa.nc_transpose(dst=tp[0:rows, j:j + 1], data=act[0:1, e * I + t * P0:e * I + t * P0 + rows])
            act_t = sbm.alloc_stack((P0, g * nI), dtype=down_all.dtype, name=f"bx_act_t{k0}", buffer=nl.sbuf)
            nisa.tensor_copy(dst=act_t, src=tp)

        if pack:
            # down: each (expert, I tile) contraction piece in quadrant (piece number % 4) of acc's PSUM rows
            pcs = [(e, t) for e in range(g) for t in range(nI)]
            for p0 in range(0, len(pcs), QD):
                for c in range(n_acc):
                    size = min(n, Hs - c * n)
                    for q, (e, t) in enumerate(pcs[p0:p0 + QD]):
                        rows = min(P0, I - t * P0)
                        j = e * nI + t
                        nisa.nc_matmul(acc[c][nl.ds(QW * q, 1), 0:size], act_t[0:rows, j:j + 1],
                                       dn_w[k0 + e][t].slice(dim=1, start=c * n, end=c * n + size),
                                       tile_position=(0, QW * q), tile_size=(rows, QW),
                                       accumulate=(q in down_seen))
                for q in range(min(QD, len(pcs) - p0)):
                    down_seen.add(q)
        else:
            for e in range(g):
                for t in range(nI):
                    rows = min(P0, I - t * P0)
                    j = e * nI + t
                    for c in range(n_acc):
                        size = min(n, Hs - c * n)
                        nisa.nc_matmul(acc[c][0:1, 0:size], act_t[0:rows, j:j + 1],
                                       dn_w[k0 + e][t].slice(dim=1, start=c * n, end=c * n + size),
                                       accumulate=not first_down)
                    first_down = False
        if n_buf == 1 and k0 + G < K and _os.environ.get("QV_BX_COMPUTE_ONLY", "0") != "1":
            load(k0 + G)
