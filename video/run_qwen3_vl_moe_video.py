"""Qwen3-VL-30B-A3B-Instruct, video prompt, on Trainium with TorchNeuron (native PyTorch), tensor + expert parallel.

The same video, prompt, frame count and greedy 256 new tokens as Muse-Glimmer-30B's video job. Rungs:
  V3  eager (stock experts loop, stock vision attention; host grid metadata)
  V4  --compile --vision eager     text decoder fullgraph (prefill + decode graphs), vision tower eager
  V5  --compile --vision compile   text decoder and vision tower fullgraph

  torchrun --nproc_per_node 2 run_qwen3_vl_moe_video.py --video media/cat_sunglasses.mp4 [--compile --vision ...]

TP 2 for attention / lm_head, EP 2 for the 128 experts (64 a rank, transformers' all-reduce EP), the vision tower
replicated. 30B BF16 is ~61 GB: one logical core cannot hold it.
"""
import argparse
import os
import time

import torch
import torch_neuronx  # noqa: F401  registers the 'neuron' device
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.distributed import DistributedConfig

import qwen3_vl_video as qv

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-VL-30B-A3B-Instruct")
MODEL_REV = os.environ.get("MODEL_REV", "9c4b90e1e4ba969fd3b5378b57d966d725f1b86c")

p = argparse.ArgumentParser()
p.add_argument("--prompt", default="Describe this video.")
p.add_argument("--video", required=True)
p.add_argument("--video-frames", type=int, default=8)
p.add_argument("--max-new-tokens", type=int, default=256)
p.add_argument("--compile", action="store_true", help="text decoder torch.compile(backend='neuron', fullgraph=True)")
p.add_argument("--vision", choices=["eager", "compile"], default="eager")
p.add_argument("--experts", choices=["ep", "tp_nki", "tp_fused"], default="ep",
               help="with --compile: ep = loaded EP layout, static gather (decode) / dense (prefill); tp_nki = experts "
                    "re-sharded on the intermediate dim after load, nkilib moe_tkg selective decode; tp_fused = tp_nki with "
                    "the decode's post-attention norm + router + experts in one nkilib moe_block_tkg call")
p.add_argument("--attn", choices=["hf", "tkg"], default="hf",
               help="decode attention: hf = HF's module math (compiled); tkg = nkilib attention_block_tkg, one fused kernel "
                    "with the K/V cache write inside (prefill stays HF)")
p.add_argument("--text-layers", type=int, default=0,
               help="load only the first N decoder layers (profiling: same per-layer graph, room for profiler buffers; "
                    "the answer is then meaningless)")
args = p.parse_args()

# Process group WITHOUT device_id (transformers passes it -> DeviceMesh split_group(), which the neuron backend lacks).
torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
torch.distributed.init_process_group(backend="neuron")
tp = torch.distributed.get_world_size()
rank0 = torch.distributed.get_rank() == 0

processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
t_load = time.time()
extra = {}
if args.text_layers:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REV)
    cfg.text_config.num_hidden_layers = args.text_layers
    if getattr(cfg.text_config, "layer_types", None):
        cfg.text_config.layer_types = cfg.text_config.layer_types[:args.text_layers]
    extra["config"] = cfg
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, revision=MODEL_REV, dtype=torch.bfloat16, **extra,
    distributed_config=DistributedConfig(tp_size=tp, ep_size=tp, ep_implementation="all_reduce"),
    experts_implementation="neuron_static" if args.compile else "eager",
).eval()
dev = model.device
if args.compile and args.experts in ("tp_nki", "tp_fused"):
    t_rs = time.time()
    mem = lambda: {k: round(getattr(torch.neuron, k)() / 2**30, 2) for k in ("memory_allocated", "memory_reserved")
                   if hasattr(torch.neuron, k)}
    if rank0:
        print(f"MEMORY before re-shard (GiB): {mem()}")
    qv.to_tp_experts(model)
    if rank0:
        print(f"MEMORY after re-shard (GiB): {mem()}")
    with torch.inference_mode():
        for i, diff, scale, cos in qv.check_nki_experts(model):
            if rank0:
                print(f"EXPERTS CHECK layer {i}: nki vs dense max_abs_diff={diff:.3e} (|dense| max {scale:.3e}) cosine={cos:.6f}")
    if args.experts == "tp_fused":
        qv.to_fused_experts(model)
        with torch.inference_mode():
            for i, diff, scale, cos in qv.check_fused_experts(model):
                if rank0:
                    print(f"FUSED CHECK layer {i}: moe_block_tkg vs norm+moe_tkg max_abs_diff={diff:.3e} "
                          f"(|ref| max {scale:.3e}) cosine={cos:.6f}")
    if rank0:
        print(f"EXPERTS re-sharded EP -> TP on the intermediate dim in {time.time() - t_rs:.1f}s "
              f"(gate_up {tuple(model.model.language_model.layers[0].mlp.nk_gate_up.shape)})")
if args.compile and args.attn == "tkg":
    qv.to_tkg_attention(model)
    with torch.inference_mode():
        for i, c_out, c_k, c_v in qv.check_tkg_attention(model, 1024, 890):
            if rank0:
                print(f"ATTN CHECK layer {i}: attention_block_tkg vs HF math out cosine={c_out:.6f} "
                      f"K row cosine={c_k:.6f} V row cosine={c_v:.6f}")
if rank0:
    print(f"LOAD {time.time() - t_load:.1f}s device={dev} experts={model.config.text_config._experts_implementation} "
          f"tie_word_embeddings={model.config.tie_word_embeddings}")

inp = qv.build_inputs(processor, args.prompt, qv.load_video(args.video, args.video_frames))
pos4, rope_delta = qv.rope_positions(model, inp)
ids = inp["input_ids"]
prompt_len = ids.shape[1]
text_ids, vid_pos = qv.split_video_tokens(ids, model.config.video_token_id)
grid = inp["video_grid_thw"]
pv = inp["pixel_values_videos"].to(dev)
if rank0:
    print(f"RUN CONFIG: compile={args.compile} vision={args.vision} prompt_tokens={prompt_len} "
          f"video_grid_thw={grid.tolist()} video_tokens={vid_pos.numel()} pixel_values={tuple(pv.shape)} "
          f"rope_delta={rope_delta}")

text_ids, vid_pos, pos4 = text_ids.to(dev), vid_pos.to(dev), pos4.to(dev)
if args.compile:
    torch.compiler.set_default_backend("neuron")
if os.environ.get("QV_LOGITS_LOCAL", "0") == "1":
    ok = qv.setup_local_logits(model)
    if rank0:
        print(f"LOGITS local top-2 per vocab shard: {ok}")
    with torch.inference_mode():
        torch.manual_seed(0)
        for trial in range(3):
            hh = (torch.randn(1, 1, model.config.text_config.hidden_size) * 2.0).to(model.dtype).to(dev)
            a_i, a_m = qv._logits_local(model, hh)
            if getattr(model, "qv_lm_wt", None) is not None:  # kernel vs the same weights in torch (fp32)
                model.qv_lm_ref = True
                b_i, b_m = qv._logits_local(model, hh)
                model.qv_lm_ref = False
            else:
                w_save, model.qv_lm_w = model.qv_lm_w, None
                b_i, b_m = qv._logits(model, hh)
                model.qv_lm_w = w_save
            if rank0:
                print(f"LOGITS CHECK {trial}: local id {a_i.item()} margin {a_m.item():.4f} | stock id {b_i.item()} "
                      f"margin {b_m.item():.4f}")
step = qv.make_step(model, compile=args.compile)
mm_prefill = qv.make_prefill(model, compile=args.compile)
vision = qv.make_vision(model, pv, grid.to(dev), compile=args.vision == "compile")
vision_times = []


def prefill(cache):
    tv = time.time()
    feats, deepstack = vision()
    torch.neuron.synchronize()
    vision_times.append(time.time() - tv)
    return mm_prefill(text_ids, vid_pos, feats, deepstack, cache, pos4)


cache_len = prompt_len + args.max_new_tokens
if args.attn == "tkg":  # attention_block_tkg splits the cache over LNC2's 2 cores in 128-row tiles
    cache_len = -(-cache_len // 256) * 256
cache = qv.make_static_cache(model.config.text_config, cache_len, model.dtype, dev, tp_size=tp)
with torch.inference_mode():
    ref = None
    if args.vision == "compile":
        qv.restore_stock_vision_attention()
        ref = qv.make_vision(model, pv, grid.to(dev))()[0].cpu()
        vision = qv.make_vision(model, pv, grid.to(dev), compile=True)
    t0 = time.time()
    warm, _, _, _ = qv.greedy_generate(step, prefill, prompt_len, rope_delta, cache, args.max_new_tokens, dev,
                                    sync=torch.neuron.synchronize)
    warm = warm[0].cpu().tolist()
    if rank0:
        print(f"warmup (compile) took {time.time() - t0:.1f}s")
    out, ttft, decode_s, margins = qv.greedy_generate(step, prefill, prompt_len, rope_delta, cache, args.max_new_tokens, dev,
                                             sync=torch.neuron.synchronize)
    new = out[0].cpu().tolist()
    if ref is not None:
        diff, cos = qv.feature_diff(ref, vision()[0].cpu())
        if rank0:
            print(f"VISION CHECK (fullgraph vs stock eager attention): max_abs_diff={diff:.3e} cosine={cos:.6f}")

if rank0:
    n = len(new)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    cut = next((i for i, t in enumerate(new) if t in eos), n)
    print(f"DETERMINISM (warmup vs timed, same process): first {qv.matching_prefix(warm, new)}/{n} tokens identical")
    print("ANSWER: " + processor.decode(new[:cut], skip_special_tokens=True).replace("\n", " "))
    print(f"prefill {prompt_len} tokens: TTFT {ttft:.3f}s (vision tower {args.vision}: {vision_times[-1]:.3f}s)")
    print(f"decode {n - 1} tokens in {decode_s:.2f}s ({(n - 1) / decode_s:.2f} tok/s)")
    print(f"SUMMARY rung compile={args.compile} vision={args.vision} experts={args.experts} attn={args.attn}: vision_s={vision_times[-1]:.3f} "
          f"ttft_s={ttft:.3f} decode_tok_s={(n - 1) / decode_s:.2f} eos_at={cut}")
    print(f"MAIN_TOKENS: {new}")
    print(f"MARGINS: {[round(m, 3) for m in margins]}")
    ref_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "video_v3_eager_tokens.txt")
    if os.path.exists(ref_file):
        ref_toks = [int(x) for x in open(ref_file).read().split("[", 1)[1].split("]", 1)[0].split(",")]
        d = qv.matching_prefix(ref_toks, new)
        if d < n:
            print(f"DIVERGENCE vs eager at token {d}: ours {new[d]} ({processor.decode([new[d]])!r}) vs eager "
                  f"{ref_toks[d]} ({processor.decode([ref_toks[d]])!r}); our top-1 minus top-2 logit there = {margins[d]:.3f}; "
                  f"median margin {sorted(margins[:cut])[len(margins[:cut]) // 2]:.3f}")
torch.distributed.destroy_process_group()
