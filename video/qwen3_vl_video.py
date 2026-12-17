"""Make Qwen3-VL-30B-A3B's video path run on Trainium with TorchNeuron, eager and torch.compile(fullgraph=True).

Ported from Muse-Glimmer-30B's muse_compile.py / muse_inputs.py. What differs for Qwen3-VL-MoE:

1. MoE experts. The stock "eager" experts loop over the experts hit (`nonzero`, data-dependent), so they cannot compile
   fullgraph. `static_experts_forward` (registered as experts_implementation="neuron_static"): one token per step
   (decode) gathers the top-k experts' weights (transformers' batched_mm); a prompt (prefill) runs every local expert
   on every token and weights the outputs (dense, static shapes; 64 local experts at EP 2).
2. Vision tower. The grid metadata (cu_seqlens, rotary position ids, position-embedding interpolation taps) is
   computed on the host once and passed in as kwargs (transformers pops them). Compiled, the per-segment attention
   (`torch.split(lengths.tolist())`) is replaced by one batched SDPA over equal-length segments (a video's segments are
   its temporal patches, all h*w long).
3. Deepstack. The decoder adds three vision-layer features to the first three layers at the video positions with a
   boolean-mask index (data-dependent shape); `index_deepstack` adds them at host-computed positions instead.
4. M-RoPE. The 3-D position ids come from the model's own get_rope_index, on the host; decode positions are
   p + rope_delta on the three rope axes.
"""
import hashlib
import os as _os
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import StaticCache
from transformers.cache_utils import StaticLayer
from transformers.integrations.moe import ExpertsInterface, batched_mm_experts_forward
from transformers.models.qwen3_vl_moe import modeling_qwen3_vl_moe as qm
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

# ---------------------------------------------------------------- inputs


def load_video(path, n_frames):
    """n_frames sampled evenly, plus metadata so the prompt gets the real timestamps (as Muse's muse_inputs)."""
    import imageio_ffmpeg
    from transformers.video_utils import VideoMetadata

    print(f"VIDEO {path} sha256={hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
    reader = imageio_ffmpeg.read_frames(path)
    meta = next(reader)
    w, h = meta["size"]
    frames = [np.frombuffer(f, dtype=np.uint8).reshape(h, w, 3) for f in reader]
    idx = np.linspace(0, len(frames) - 1, n_frames).round().astype(int).tolist()
    print(f"VIDEO {w}x{h} {len(frames)} frames @ {meta['fps']} fps, sampled {idx}")
    md = VideoMetadata(total_num_frames=len(frames), fps=meta["fps"], frames_indices=idx, width=w, height=h)
    return np.stack([frames[i] for i in idx]), md


def build_inputs(processor, prompt, video):
    """Chat-template the prompt with the pre-sampled frames. CPU tensors."""
    frames, md = video
    messages = [{"role": "user", "content": [{"type": "video", "video": "frames"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return processor(text=text, videos=[frames], video_metadata=[md], do_sample_frames=False, return_tensors="pt")


def rope_positions(model, inp):
    """(position_ids [4, 1, T] for the prompt: text row + 3 M-RoPE rows, rope_delta int). Host side."""
    ids = inp["input_ids"]
    tt = inp.get("mm_token_type_ids")
    if tt is None:  # text 0, image 1, video 2
        tt = (ids == model.config.video_token_id).int() * 2
    pos3, delta = model.model.get_rope_index(ids, mm_token_type_ids=tt, video_grid_thw=inp["video_grid_thw"],
                                             attention_mask=inp.get("attention_mask"))
    text = torch.arange(ids.shape[1]).view(1, 1, -1)
    return torch.cat([text, pos3.to(text.dtype)], dim=0), int(delta.reshape(-1)[0])


def decode_positions(p, delta, device):
    """[4, 1, 1] for decode position p: the text position, then p + delta on the three rope axes."""
    return torch.tensor([p, p + delta, p + delta, p + delta], device=device).view(4, 1, 1)


# ---------------------------------------------------------------- MoE experts


def static_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Static-shape experts. Few rows (decode): gather the routed experts (batched_mm). Many rows (prefill): every
    local expert on every row, weighted by the routing weight (0 for experts the row did not pick, and for EP
    sentinels = routes to another rank's experts)."""
    rows, k = top_k_index.shape
    if rows * k <= 64:
        return batched_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    n = self.gate_up_proj.shape[0]  # local experts
    dense_w = torch.zeros(rows, n + 1, dtype=torch.float32, device=hidden_states.device)
    dense_w = dense_w.scatter_add(1, top_k_index.clamp(max=n), top_k_weights.float())[:, :n]  # [rows, n]
    gate_up = torch.einsum("th,eoh->eto", hidden_states, self.gate_up_proj)  # [n, rows, 2I]
    act = self._apply_gate(gate_up)  # [n, rows, I]
    out = torch.einsum("eti,ehi->eth", act, self.down_proj)  # [n, rows, H]
    return torch.einsum("eth,te->th", out.float(), dense_w).to(hidden_states.dtype)


ExpertsInterface.register("neuron_static", static_experts_forward)


# ---------------------------------------------------------------- deepstack


def _index_deepstack(self, hidden_states, visual_pos, visual_embeds):
    """Stock _deepstack_process adds the features at a boolean mask; with an index tensor (host positions) it adds
    them with index_add (static shape). Same sum."""
    if visual_pos.dtype == torch.bool:
        return _STOCK_DEEPSTACK(self, hidden_states, visual_pos, visual_embeds)
    out = hidden_states[0].index_add(0, visual_pos, visual_embeds.to(hidden_states.dtype))
    return out.unsqueeze(0)


_STOCK_DEEPSTACK = qm.Qwen3VLMoeTextModel._deepstack_process
qm.Qwen3VLMoeTextModel._deepstack_process = _index_deepstack


# ---------------------------------------------------------------- vision tower


def precompute_vision_kwargs(visual, grid_thw):
    """Grid metadata for one fixed video size, computed on the host as the tower does; the tower pops them."""
    return dict(
        cu_seqlens=get_vision_cu_seqlens(grid_thw),
        position_ids=get_vision_position_ids(grid_thw, visual.spatial_merge_size),
        **dict(zip(("interp_indices", "interp_weights"), get_vision_interpolation_indices_and_weights(
            grid_thw, num_grid_per_side=visual.num_grid_per_side, mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners, spatial_merge_size=visual.config.spatial_merge_size))),
    )


_SEGMENT_LEN = {}


def _batched_vision_attention(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
    """Stock math, the segments batched: every segment of a video is one temporal patch, all the same length."""
    seq = hidden_states.shape[0]
    seg = _SEGMENT_LEN["len"]
    q, k, v = self.qkv(hidden_states).reshape(seq, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    cos, sin = position_embeddings
    q, k = qm.apply_rotary_pos_emb_vision(q, k, cos, sin)
    q, k, v = (t.reshape(seq // seg, seg, self.num_heads, -1).transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, scale=self.scaling)  # [segments, heads, seg, d]
    return self.proj(out.transpose(1, 2).reshape(seq, -1).contiguous())


def video_features(model, pixel_values, grid_thw, **vk):
    """(video embeds [N, H], deepstack features [3 x [N, H]]) without the per-video split (.tolist())."""
    out = model.model.visual(pixel_values.to(model.model.visual.dtype), grid_thw=grid_thw, return_dict=True, **vk)
    return out.pooler_output, tuple(out.deepstack_features)


_COMPILED = {}


def make_vision(model, pixel_values, grid_thw, compile=False):
    """A callable returning (embeds, deepstack) for this one video. Host metadata either way."""
    dev = pixel_values.device
    vk_cpu = precompute_vision_kwargs(model.model.visual, grid_thw.cpu())
    if not compile:
        return lambda: video_features(model, pixel_values, grid_thw, **{k: v.to(dev) for k, v in vk_cpu.items()})
    lens = (vk_cpu["cu_seqlens"][1:] - vk_cpu["cu_seqlens"][:-1]).unique()
    assert lens.numel() == 1, f"segments differ in length: {lens.tolist()}"
    _SEGMENT_LEN["len"] = int(lens[0])
    qm.Qwen3VLMoeVisionAttention.forward = _batched_vision_attention
    vk = {k: v.to(dev) for k, v in vk_cpu.items()}
    if "vision" not in _COMPILED:
        _COMPILED["vision"] = torch.compile(lambda pv, g, kw: video_features(model, pv, g, **kw),
                                            fullgraph=True, dynamic=False)
    fn = _COMPILED["vision"]
    return lambda: fn(pixel_values, grid_thw, vk)


def restore_stock_vision_attention():
    qm.Qwen3VLMoeVisionAttention.forward = _STOCK_VISION_ATTENTION


_STOCK_VISION_ATTENTION = qm.Qwen3VLMoeVisionAttention.forward


# ---------------------------------------------------------------- text decoder


def make_static_cache(text_config, max_cache_len, dtype, device, tp_size=1):
    """StaticCache allocated up front (lazy allocation would make the first prefill trace an empty cache)."""
    cache = StaticCache(config=text_config, max_cache_len=max_cache_len)
    cache.layers = [StaticLayer(max_cache_len=max_cache_len) for _ in cache.layers]
    kv_heads = text_config.num_key_value_heads // tp_size  # colwise k/v_proj under TP
    cache.early_initialization(1, kv_heads, text_config.head_dim, dtype, device)
    return cache


def _logits(model, hidden):
    """(greedy next token [1, 1], top-1 minus top-2 logit [1, 1] fp32), both inside the graph."""
    if hidden.shape[1] == 1 and _os.environ.get("QV_ABLATE", "") == "no_logits":  # timing: lm_head + top-2 skipped
        v = hidden[:, -1, :1].float()
        return (v * 0).long(), v
    if getattr(model, "qv_lm_diag", False) and hidden.shape[1] == 1:
        # QV_LOGITS_DIAG (24 layers: room for both weights): follow the stock pick; flag the steps where the kernel
        # path differs: +1000 a different id, +100 a margin off by > 0.01
        k_id, k_m = _logits_local(model, hidden)
        top = model.lm_head(hidden[:, -1:])[:, -1].float().topk(2, dim=-1)
        s_id, s_m = top.indices[:, :1], top.values[:, :1] - top.values[:, 1:]
        flag = 1000.0 * (k_id != s_id).float() + 100.0 * ((k_m - s_m).abs() > 0.01).float()
        return s_id, s_m + flag
    if getattr(model, "qv_lm_wt", None) is not None and not getattr(model, "qv_lm_diag", False):
        return _logits_local(model, hidden)  # QV_LOGITS_NKI: prefill too (the stock weight is freed)
    if hidden.shape[1] == 1 and getattr(model, "qv_lm_w", None) is not None:
        return _logits_local(model, hidden)
    top = model.lm_head(hidden[:, -1:])[:, -1].float().topk(2, dim=-1)
    return top.indices[:, :1], top.values[:, :1] - top.values[:, 1:]


def setup_local_logits(model):
    """QV_LOGITS_LOCAL=1 (decode): each rank's lm_head vocab shard, its top-2 on the rank, 3 numbers exchanged.
    Stock (colwise lm_head, gathered output): the full [1, 151936] logits gathered, then top-2 over all of them in
    the graph: ~0.83 ms a step (24-layer ablation), against a ~0.25 ms read of the rank's 311 MB shard."""
    import torch.distributed as dist

    w = model.lm_head.weight.detach()
    w = w.to_local() if hasattr(w, "to_local") else w
    world, rank = dist.get_world_size(), dist.get_rank()
    vocab = model.config.text_config.vocab_size
    if w.shape[0] * world != vocab:
        return False
    model.qv_lm_w, model.qv_lm_off = w.contiguous(), rank * w.shape[0]
    model.qv_world, model.qv_rank = world, rank
    if _os.environ.get("QV_LOGITS_NKI", "0") == "1":
        # [H, V / world] for the kernel's weight streams; the stock [V / world, H] copy is freed (no HBM to spare)
        model.qv_lm_wt = w.t().contiguous()
        if _os.environ.get("QV_LOGITS_DIAG", "0") == "1":
            model.qv_lm_diag = True
            return True
        model.qv_lm_w = None
        del w
        model.lm_head.weight = None
        import gc

        gc.collect()
        if hasattr(torch.neuron, "empty_cache"):
            torch.neuron.empty_cache()
    return True


def _lm_head_kernel():
    if "lm_head" not in _NKI:
        import nki
        from torch_neuronx.nki_hop import wrap_nki

        import lm_head_tkg

        _NKI["lm_head"] = wrap_nki(nki.jit(lm_head_tkg.lm_head_tkg))[
            int(_os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))]
    return _NKI["lm_head"]


def _logits_local(model, hidden):
    from torch.distributed import _functional_collectives as fc

    if getattr(model, "qv_lm_wt", None) is not None and not getattr(model, "qv_lm_ref", False):
        logits = _lm_head_kernel()(hidden[:, -1].contiguous(), model.qv_lm_wt)  # video/lm_head_tkg.py
        logits = (logits[0] if isinstance(logits, (tuple, list)) else logits).float()  # bf16 from the kernel
    elif getattr(model, "qv_lm_wt", None) is not None:  # reference for the check: the same weights in torch
        logits = (hidden[:, -1] @ model.qv_lm_wt).float()
    else:
        logits = F.linear(hidden[:, -1], model.qv_lm_w).float()  # [1, V / world]
    if _os.environ.get("QV_LOGITS_LOCAL_TOPK", "0") == "1":  # the shard's top-2 by topk (as the stock path)
        t = logits.topk(2, dim=-1)
        v1, v2, i1 = t.values[:, :1], t.values[:, 1:], t.indices[:, :1]
    else:
        v1, i1 = logits.max(dim=-1, keepdim=True)
        v2 = logits.scatter(1, i1, float("-inf")).max(dim=-1, keepdim=True).values
    loc = torch.cat([v1, v2, (i1 + model.qv_lm_off).float()], dim=-1)  # [1, 3]; ids < 2^24: exact in fp32
    # [world, 3] in rank (= vocab) order by a sum all-reduce of per-rank slots: the compiled all_gather_tensor gave
    # wrong picks (a full-model run with the stock GEMV + this path diverged at the first decode token)
    w_, r_ = model.qv_world, model.qv_rank
    vec = torch.cat([loc.new_zeros(1, 3 * r_), loc, loc.new_zeros(1, 3 * (w_ - 1 - r_))], dim=-1)
    allv = fc.all_reduce(vec, "sum", torch.distributed.group.WORLD).view(w_, 3)
    best = allv[:, 0].argmax().view(1, 1)  # first max: the lowest vocab id on ties, as a global argmax
    nxt = allv[:, 2:3].gather(0, best).long()  # gather, not allv[best]: static shape (no unbacked symbol)
    top2 = torch.cat([allv[:, 0], allv[:, 1]]).topk(2).values
    return nxt, (top2[0] - top2[1]).view(1, 1)


def make_step(model, compile=False):
    """One decode token over the StaticCache -> last-position logits."""

    def step(ids, cache, pos4):
        h = model.model.language_model(input_ids=ids, cache=cache, use_cache=True, position_ids=pos4).last_hidden_state
        return _logits(model, h)

    return torch.compile(step, fullgraph=True, dynamic=False) if compile else step


def make_prefill(model, compile=False):
    """Prefill from text ids + video features at host positions (index_copy, static shape) + deepstack."""

    def prefill(text_ids, vid_pos, feats, deepstack, cache, pos4):
        embeds = model.model.language_model.embed_tokens(text_ids)
        embeds = embeds[0].index_copy(0, vid_pos, feats.to(embeds.dtype)).unsqueeze(0)
        h = model.model.language_model(inputs_embeds=embeds, cache=cache, use_cache=True, position_ids=pos4,
                                       visual_pos_masks=vid_pos, deepstack_visual_embeds=list(deepstack)
                                       ).last_hidden_state
        return _logits(model, h)

    return torch.compile(prefill, fullgraph=True, dynamic=False) if compile else prefill


def split_video_tokens(input_ids, video_token_id):
    """(text ids with the video placeholders -> 0, sorted video positions). Host side."""
    mask = input_ids[0] == video_token_id
    return input_ids.masked_fill(mask.unsqueeze(0), 0), mask.nonzero().squeeze(-1)


def greedy_generate(step, prefill, prompt_len, rope_delta, cache, max_new_tokens, device, sync=lambda: None):
    """Greedy over two graphs: prefill (returns the first token, timing its vision part) and a 1-token decode.
    Reuse the same cache across calls (reset here): a new cache object would fail dynamo's guards.
    Returns (new_tokens [1, n], ttft_s, decode_s, margins [n] top-1 minus top-2 logit per token)."""
    cache.reset()
    # every decode position on the device up front: no host-to-device copy per step
    positions = [decode_positions(prompt_len + i, rope_delta, device) for i in range(max_new_tokens - 1)]
    sync()
    t0 = time.time()
    nxt, m = prefill(cache)
    sync()
    ttft = time.time() - t0
    tokens, margins = [nxt], [m]
    t1 = time.time()
    for pos in positions:
        nxt, m = step(nxt, cache, pos)
        tokens.append(nxt)
        margins.append(m)
    sync()
    dt = time.time() - t1
    return torch.cat(tokens, dim=-1), ttft, dt, torch.cat(margins, dim=-1)[0].cpu().tolist()


def feature_diff(ref, out):
    ref, out = ref.float().flatten(), out.float().flatten()
    return (ref - out).abs().max().item(), F.cosine_similarity(ref, out, dim=0).item()


def matching_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# ---------------------------------------------------------------- experts split on the intermediate dim (TP), NKI decode
# Loaded with EP 2 (64 whole experts a rank: what fits in memory), each decode step of the stock-shaped experts gathers
# the 8 routed experts' weights into a new tensor on BOTH ranks (half of them masked). `to_tp_experts` re-lays the
# experts once after load so that every rank holds every expert's 1/TP slice of the intermediate dim (the same bytes
# per rank), in nkilib's layout; the decode then runs nkilib moe_tkg in selective mode (reads only the 8 routed
# experts' slices, no copy) and the prefill the dense static path; one all-reduce sums the TP partials.


def to_tp_experts(model):
    """Re-shard every layer's experts from EP (whole experts per rank) to TP on the intermediate dim, in place."""
    import torch.distributed as dist

    world, rank = dist.get_world_size(), dist.get_rank()
    for layer in model.model.language_model.layers:
        ex = layer.mlp.experts
        gu, dn = ex.gate_up_proj, ex.down_proj
        gu = gu.to_local() if hasattr(gu, "to_local") else gu  # [E_local, 2I, H]
        dn = dn.to_local() if hasattr(dn, "to_local") else dn  # [E_local, H, I]
        e_local, two_i, h = gu.shape
        inter = two_i // 2
        rows = inter // world
        s = rank * rows
        full_gu = gu.new_empty(e_local * world, two_i, h)
        dist.all_gather_into_tensor(full_gu, gu.contiguous())
        gate, up = full_gu[:, s:s + rows, :], full_gu[:, inter + s:inter + s + rows, :]
        layer.mlp.nk_gate_up = torch.stack([gate.transpose(1, 2), up.transpose(1, 2)], dim=2).contiguous()  # [E,H,2,r]
        del full_gu, gate, up
        full_dn = dn.new_empty(e_local * world, h, inter)
        dist.all_gather_into_tensor(full_dn, dn.contiguous())
        layer.mlp.nk_down = full_dn[:, :, s:s + rows].transpose(1, 2).contiguous()  # [E, r, H]
        del full_dn
        del ex.gate_up_proj, ex.down_proj  # free the EP copies
        if _os.environ.get("QV_MOE_NKI_ROUTER", "0") == "1":  # only then: the full model is at the HBM edge (a
            w = layer.mlp.gate.weight.detach()  # copy a layer left too little for the NEFF loads: NRT_RESOURCE)
            w = w.to_local() if hasattr(w, "to_local") else w
            layer.mlp.nk_router_w = w.t().contiguous()  # [H, E]
        layer.mlp.nk_top_k = int(model.config.text_config.num_experts_per_tok)
        layer.mlp.forward = _tp_moe_forward.__get__(layer.mlp)
    del gu, dn
    torch.neuron.synchronize()
    # the freed EP copies sit in torch's caching allocator; the runtime loads NEFFs outside it (NRT_RESOURCE otherwise)
    import gc

    gc.collect()
    for fn in ("empty_cache",):
        if hasattr(torch.neuron, fn):
            getattr(torch.neuron, fn)()


def _moe_tkg_selective(hidden, gate_up, down, affinities, index):
    import contextlib

    import kmm  # the text track's in-trace swaps (QWEN3_VL_MOE_DOWN_NOSWAP / _FUSED_GATE_UP / _GATE_UP_COLTILE)
    from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

    with contextlib.ExitStack() as patches:  # both may apply: the vendored loop's gate/up then column-tiled
        if kmm.fused_enabled():
            patches.enter_context(kmm.fused_gate_up())
        if kmm.enabled():
            patches.enter_context(kmm.column_tiled_gate_up())
        return moe_tkg(hidden, gate_up, down, affinities, index, is_all_expert=False, activation_fn=ActFnType.SiLU,
                       expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)


def _moe_router_selective(hidden, router_t, gate_up, down, top_k):
    """QV_MOE_NKI_ROUTER=1: nkilib router_topk (logits, softmax, top-k, renormalize, scatter) then the experts
    kernel, one call. The router's affinities and expert ids stay on device (shared HBM) between the two; in torch
    the gate linear + softmax + topk + renorm + scatter to dense affinities were ~18.7 us a layer (ablation)."""
    import contextlib

    import kmm
    import nki.language as nl
    from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
    from nkilib.core.router_topk.router_topk import XSBLayout_tp2013__1, router_topk
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode, RouterActFnType

    T, E = hidden.shape[0], router_t.shape[1]
    aff = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm, name="qv_router_aff")
    idx = nl.ndarray((T, top_k), dtype=nl.uint32, buffer=nl.shared_hbm, name="qv_router_idx")
    router_topk(x=hidden, w=router_t, w_bias=None, router_logits=None, expert_affinities=aff, expert_index=idx,
                act_fn=RouterActFnType.SOFTMAX, k=top_k, x_hbm_layout=1, x_sb_layout=XSBLayout_tp2013__1,
                router_pre_norm=True, norm_topk_prob=True, use_column_tiling=True, skip_store_router_logits=True)
    with contextlib.ExitStack() as patches:
        if kmm.fused_enabled():
            patches.enter_context(kmm.fused_gate_up())
        if kmm.enabled():
            patches.enter_context(kmm.column_tiled_gate_up())
        return moe_tkg(hidden, gate_up, down, aff, idx, is_all_expert=False, activation_fn=ActFnType.SiLU,
                       expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)


def _router_kernel(top_k):
    key = ("router", top_k)
    if key not in _NKI:
        import os

        import nki
        from torch_neuronx.nki_hop import wrap_nki

        def moe_router_selective(hidden, router_t, gate_up, down):  # top_k from the closure (a partial loses it)
            return _moe_router_selective(hidden, router_t, gate_up, down, top_k)

        _NKI[key] = wrap_nki(nki.jit(moe_router_selective))[int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))]
    return _NKI[key]


_NKI = {}


def _selective_kernel():
    if "moe" not in _NKI:
        import os

        import nki
        from torch_neuronx.nki_hop import wrap_nki

        _NKI["moe"] = wrap_nki(nki.jit(_moe_tkg_selective))[int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))]
    return _NKI["moe"]


def _fused_kernel(eps, top_k):
    """nkilib moe_block_tkg (selective): post-attention RMSNorm + router softmax/top-k/renorm + experts, one call."""
    key = ("fused", eps, top_k)
    if key not in _NKI:
        import nki
        import nki.language as nl
        from torch_neuronx.nki_hop import wrap_nki

        def fused(hidden, gamma, router_t, gate_up, down):
            import contextlib

            import kmm  # the same in-trace experts swaps as the moe_tkg path (non-swap down, batched experts)
            from nkilib.core.moe_block.moe_block_tkg import moe_block_tkg
            from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode, RouterActFnType

            with contextlib.ExitStack() as patches:
                if kmm.fused_enabled():
                    patches.enter_context(kmm.fused_gate_up())
                if kmm.enabled():
                    patches.enter_context(kmm.column_tiled_gate_up())
                return fused_call(moe_block_tkg, ActFnType, ExpertAffinityScaleMode, RouterActFnType, hidden, gamma,
                                  router_t, gate_up, down)

        def fused_call(moe_block_tkg, ActFnType, ExpertAffinityScaleMode, RouterActFnType, hidden, gamma, router_t,
                       gate_up, down):
            return moe_block_tkg(inp=hidden, gamma=gamma, router_weights=router_t, expert_gate_up_weights=gate_up,
                                 expert_down_weights=down, eps=eps, top_k=top_k,
                                 router_act_fn=RouterActFnType.SOFTMAX, router_pre_norm=True, norm_topk_prob=True,
                                 expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                                 hidden_act_fn=ActFnType.SiLU, router_mm_dtype=nl.bfloat16, is_all_expert=False,
                                 skip_router_logits=True)

        _NKI[key] = wrap_nki(nki.jit(fused))[int(_os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))]
    return _NKI[key]


def _is_decode(x):
    return x.shape[0] <= 8 and x.device.type == "neuron"


def _fused_norm_forward(self, hidden_states):
    """post_attention_layernorm: identity on the decode graph (moe_block_tkg applies it), stock elsewhere."""
    if _is_decode(hidden_states.reshape(-1, hidden_states.shape[-1])):
        return hidden_states
    return type(self).forward(self, hidden_states)


def _moe_fused_local(self, x):
    """x [T, H] BEFORE post_attention_layernorm -> this rank's TP partial, one moe_block_tkg call."""
    out = _fused_kernel(self.nk_eps, self.nk_top_k)(x.unsqueeze(0), self.nk_gamma, self.nk_router_t,
                                                     self.nk_gate_up, self.nk_down)
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out.reshape(x.shape).to(x.dtype)


def to_fused_experts(model):
    """After to_tp_experts: the decode MoE block (norm + router + experts) as one nkilib moe_block_tkg call."""
    cfg = model.config.text_config
    for layer in model.model.language_model.layers:
        mlp, norm = layer.mlp, layer.post_attention_layernorm
        w = mlp.gate.weight.detach()
        w = w.to_local() if hasattr(w, "to_local") else w
        mlp.nk_router_t = w.t().contiguous()  # [H, E]
        mlp.nk_gamma = norm.weight.detach().float().unsqueeze(0).contiguous()  # [1, H]
        mlp.nk_eps, mlp.nk_top_k, mlp.nk_fused = float(norm.variance_epsilon), int(cfg.num_experts_per_tok), True
        norm.forward = _fused_norm_forward.__get__(norm)


def _moe_local(self, x, use_nki):
    """This rank's TP partial of the MoE block on x [T, H] (before the all-reduce)."""
    if use_nki and _os.environ.get("QV_MOE_NKI_ROUTER", "0") == "1":
        out = _router_kernel(self.nk_top_k)(x, self.nk_router_w, self.nk_gate_up, self.nk_down)
        return (out[0] if isinstance(out, (tuple, list)) else out).to(x.dtype)
    if use_nki and _os.environ.get("QV_ROUTER_FAST", "0") == "1":
        # = softmax over all experts, top-k, renormalize (softmax is monotonic; the renorm cancels its denominator):
        # top-k of the logits, then a softmax over those k
        top = F.linear(x, self.gate.weight).float().topk(self.nk_top_k, dim=-1)
        weights, index = top.values.softmax(dim=-1).to(x.dtype), top.indices  # bf16 as the stock router returns
    else:
        _, weights, index = self.gate(x)  # [T, K] (renormalized, logits dtype), [T, K] global expert ids
    n_exp = self.nk_gate_up.shape[0]
    aff = torch.zeros(x.shape[0], n_exp, dtype=torch.float32, device=x.device).scatter(1, index, weights.float())
    if use_nki and _os.environ.get("QV_ABLATE", "") == "no_kernel":  # timing: router + affinities kept, kernel skipped
        return (x.float() * aff.sum(-1, keepdim=True) * 0.5 + index.float().sum(-1, keepdim=True) * 1e-9).to(x.dtype)
    if use_nki:
        out = _selective_kernel()(x, self.nk_gate_up, self.nk_down, aff, index.to(torch.int32))
        return (out[0] if isinstance(out, (tuple, list)) else out).to(x.dtype)
    # dense: every expert's slice on every row, weighted (0 = not routed)
    gate_up = torch.einsum("th,ehkr->ektr", x, self.nk_gate_up)  # [E, 2, T, r]
    act = F.silu(gate_up[:, 0]) * gate_up[:, 1]  # [E, T, r]
    out = torch.einsum("etr,erh->eth", act, self.nk_down)  # [E, T, H]
    return torch.einsum("eth,te->th", out.float(), aff).to(x.dtype)


def _tp_moe_forward(self, hidden_states):
    from torch.distributed import _functional_collectives as fc

    b, t, h = hidden_states.shape
    x = hidden_states.view(-1, h)
    use_nki = _is_decode(x)
    # timing ablations on the decode graph only (QV_ABLATE: no_experts / no_moe_allreduce): wrong output, cost of a part
    ablate = _os.environ.get("QV_ABLATE", "") if use_nki else ""
    if ablate == "no_experts":
        out = x * 0.5
    elif use_nki and getattr(self, "nk_fused", False):
        out = _moe_fused_local(self, x)
    else:
        out = _moe_local(self, x, use_nki=use_nki)
    if ablate != "no_moe_allreduce":
        out = fc.all_reduce(out.reshape(-1, h).contiguous(), "sum", torch.distributed.group.WORLD)
    return out.reshape(b, t, h)


def check_fused_experts(model, n_layers=3, rows=1):
    """moe_block_tkg(x) vs moe_tkg(norm(x)) per layer (this rank's partial): max abs diff, |ref| max, cosine."""
    torch.manual_seed(0)
    res = []
    for i, layer in enumerate(model.model.language_model.layers[:n_layers]):
        dev, dt = layer.mlp.nk_gate_up.device, layer.mlp.nk_gate_up.dtype
        x = (torch.randn(rows, model.config.text_config.hidden_size) * 2.0).to(dt).to(dev)
        a = _moe_fused_local(layer.mlp, x).float().cpu()
        b = _moe_local(layer.mlp, type(layer.post_attention_layernorm).forward(layer.post_attention_layernorm, x),
                       use_nki=True).float().cpu()
        res.append((i, (a - b).abs().max().item(), b.abs().max().item(),
                    F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()))
    return res


def check_nki_experts(model, n_layers=3, rows=1):
    """NKI selective decode vs the dense path, same input, per layer (this rank's partial): max abs diff, cosine."""
    torch.manual_seed(0)
    res = []
    for i, layer in enumerate(model.model.language_model.layers[:n_layers]):
        x = (torch.randn(rows, model.config.text_config.hidden_size) * 0.5).to(layer.mlp.nk_gate_up.dtype)
        x = x.to(layer.mlp.nk_gate_up.device)
        a = _moe_local(layer.mlp, x, use_nki=True).float().cpu()
        b = _moe_local(layer.mlp, x, use_nki=False).float().cpu()
        res.append((i, (a - b).abs().max().item(), b.abs().max().item(),
                    F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()))
    return res


# ---------------------------------------------------------------- decode attention: nkilib attention_block_tkg
# One fused kernel per layer for the decode token (the text track's vLLM decode path): the layer's input RMSNorm
# (input_layernorm is then the identity on the decode graph; the residual still takes the un-normed input), QKV projection, q/k RMSNorm,
# RoPE, attention over the StaticCache (flat KV [1, kv_heads, S_max, d], the prior mask built in-kernel from the
# text position), the new K/V row written into the cache inside the kernel, O projection. The prefill keeps HF's path.


def _attn_tkg(X, g_x, W_qkv, g_q, g_k, cos, sin, K_cache, V_cache, mask, pos_ids, idx, W_out, eps, scale):
    from nkilib.core.utils.common_types import QuantizationType
    from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg

    import attn_hwdge  # QV_ATTN_HWDGE=1: the weight loads on hardware DMA queues

    with attn_hwdge.maybe():
        return _attn_tkg_call(attention_block_tkg, QuantizationType, X, g_x, W_qkv, g_q, g_k, cos, sin, K_cache,
                              V_cache, mask, pos_ids, idx, W_out, eps, scale)


def _attn_tkg_call(attention_block_tkg, QuantizationType, X, g_x, W_qkv, g_q, g_k, cos, sin, K_cache, V_cache, mask,
                   pos_ids, idx, W_out, eps, scale):
    return attention_block_tkg(
        X=X, X_hidden_dim_actual=None, rmsnorm_X_enabled=True, rmsnorm_X_eps=eps, rmsnorm_X_gamma=g_x,
        W_qkv=W_qkv, bias_qkv=None, quantization_type_qkv=QuantizationType.NONE, weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None, rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=eps,
        rmsnorm_QK_pre_rope_W_Q=g_q, rmsnorm_QK_pre_rope_W_K=g_k, cos=cos, sin=sin, rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=eps, rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False, active_blocks_table=None, K_cache=K_cache,
        V_cache=V_cache, attention_mask=mask, sink=None, update_cache=True, kv_cache_update_idx=idx,
        W_out=W_out, bias_out=None, quantization_type_out=QuantizationType.NONE, weight_dequant_scale_out=None,
        input_dequant_scale_out=None, transposed_out=False, out_in_sb=False, softmax_scale=scale, pos_ids=pos_ids,
        S_ctx=K_cache.shape[2])


def _attn_tkg_kernel():
    if "attn" not in _NKI:
        import nki
        from torch_neuronx.nki_hop import wrap_nki

        _NKI["attn"] = wrap_nki(nki.jit(_attn_tkg))[int(_os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))]
    return _NKI["attn"]


def _local(w):
    return w.to_local() if hasattr(w, "to_local") else w


def to_tkg_attention(model):
    """Pack each layer's local q/k/v weights into W_qkv [H, d*(q+2kv)] and o_proj into W_out [q*d, H]; patch forward."""
    for layer in model.model.language_model.layers:
        a = layer.self_attn
        a.nk_wqkv = torch.cat([_local(a.q_proj.weight).t(), _local(a.k_proj.weight).t(), _local(a.v_proj.weight).t()],
                              dim=1).contiguous()
        a.nk_wout = _local(a.o_proj.weight).t().contiguous()
        a.nk_gx = layer.input_layernorm.weight.view(1, -1)
        a.nk_eps_x = layer.input_layernorm.variance_epsilon
        layer.input_layernorm.forward = _decode_identity_norm_forward.__get__(layer.input_layernorm)
        a.nk_gq = a.q_norm.weight.view(1, -1)
        a.nk_gk = a.k_norm.weight.view(1, -1)
        a.nk_heads = _local(a.q_proj.weight).shape[0] // a.head_dim
        a.nk_mask = torch.ones(1, 1, a.nk_heads, 1, device=a.nk_wqkv.device)  # the active-only part of the mask
        a._hf_forward = a.forward
        a.forward = _tkg_attention_forward.__get__(a)


def _decode_identity_norm_forward(self, hidden_states):
    """input_layernorm: identity on the decode graph (attention_block_tkg applies it), stock elsewhere."""
    if _is_decode(hidden_states.reshape(-1, hidden_states.shape[-1])) and hidden_states.shape[1] == 1:
        return hidden_states
    return type(self).forward(self, hidden_states)


def _attn_tkg_local(self, hidden_states, cos, sin, text_pos, k_cache, v_cache):
    """This rank's partial attention output [1, 1, H] (before the all-reduce) for the UN-normed hidden state (the
    input RMSNorm runs in the kernel); writes K/V at text_pos in place."""
    half = self.head_dim // 2
    cos_k = cos[..., :half].reshape(1, 1, half).permute(2, 0, 1).contiguous().to(hidden_states.dtype)
    sin_k = sin[..., :half].reshape(1, 1, half).permute(2, 0, 1).contiguous().to(hidden_states.dtype)
    pos = text_pos.reshape(1, 1)
    out = _attn_tkg_kernel()(hidden_states.reshape(1, 1, -1), self.nk_gx, self.nk_wqkv, self.nk_gq, self.nk_gk, cos_k, sin_k,
                             k_cache, v_cache, self.nk_mask, pos.to(torch.float32), pos.to(torch.uint32),
                             self.nk_wout, eps=self.nk_eps_x, scale=self.scaling)
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out.reshape(1, 1, -1)


def _tkg_attention_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    from torch.distributed import _functional_collectives as fc

    text_pos = kwargs.get("position_ids")
    if not (_is_decode(hidden_states.reshape(-1, hidden_states.shape[-1])) and cache is not None
            and text_pos is not None and hidden_states.shape[1] == 1):
        return self._hf_forward(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
    layer = cache.layers[self.layer_idx]
    cos, sin = position_embeddings
    # timing ablations (QV_ABLATE: no_attn_kernel / no_attn_allreduce): wrong output, the cost of a part
    ablate = _os.environ.get("QV_ABLATE", "")
    if ablate == "no_attn_kernel":
        out = hidden_states.reshape(1, -1) * 0.5 + cos.reshape(1, -1)[:, :1] * 1e-9
    else:
        out = _attn_tkg_local(self, hidden_states, cos, sin, text_pos, layer.keys, layer.values)
    if ablate != "no_attn_allreduce":
        out = fc.all_reduce(out.reshape(1, -1).contiguous(), "sum", torch.distributed.group.WORLD)
    return out.reshape(hidden_states.shape), None


def check_tkg_attention(model, max_len, pos, n_layers=3):
    """Kernel vs HF math per layer (this rank's partial, random x and random cache, rope at pos + 37):
    (layer, out cosine, K row cosine, V row cosine)."""
    from transformers.models.qwen3_vl_moe import modeling_qwen3_vl_moe as m

    torch.manual_seed(0)
    lm = model.model.language_model
    res = []
    for i, layer in enumerate(lm.layers[:n_layers]):
        a = layer.self_attn
        dev, dt = a.nk_wqkv.device, a.nk_wqkv.dtype
        kvh = _local(a.k_proj.weight).shape[0] // a.head_dim
        x = torch.randn(1, 1, a.nk_wqkv.shape[0]).to(dt).to(dev)
        kc = torch.randn(1, kvh, max_len, a.head_dim).to(dt).to(dev)
        vc = torch.randn(1, kvh, max_len, a.head_dim).to(dt).to(dev)
        k0, v0 = kc.clone(), vc.clone()
        p3 = torch.full((3, 1, 1), pos + 37, device=dev)
        cos, sin = lm.rotary_emb(x, p3)
        tp = torch.tensor([[pos]], device=dev)
        o = _attn_tkg_local(a, x, cos, sin, tp, kc, vc).float().cpu()
        # reference: HF's own modules on the same input
        shp = (1, 1, -1, a.head_dim)
        xn = type(layer.input_layernorm).forward(layer.input_layernorm, x)
        q = a.q_norm(F.linear(xn, _local(a.q_proj.weight)).view(shp)).transpose(1, 2)
        k = a.k_norm(F.linear(xn, _local(a.k_proj.weight)).view(shp)).transpose(1, 2)
        v = F.linear(xn, _local(a.v_proj.weight)).view(shp).transpose(1, 2)
        q, k = m.apply_rotary_pos_emb(q, k, cos, sin)
        k0[:, :, pos], v0[:, :, pos] = k[:, :, 0], v[:, :, 0]
        grp = q.shape[1] // kvh
        K = k0[:, :, : pos + 1].float().repeat_interleave(grp, 1)
        V = v0[:, :, : pos + 1].float().repeat_interleave(grp, 1)
        att = (q.float() @ K.transpose(-1, -2) * a.scaling).softmax(-1) @ V  # [1, q, 1, d]
        ref = (att.transpose(1, 2).reshape(1, -1).to(dt) @ a.nk_wout).float().cpu()
        cs = lambda u, w: F.cosine_similarity(u.flatten().float().cpu(), w.flatten().float().cpu(), dim=0).item()  # noqa
        res.append((i, cs(o, ref), cs(kc[:, :, pos], k[:, :, 0]), cs(vc[:, :, pos], v[:, :, 0])))
    return res
