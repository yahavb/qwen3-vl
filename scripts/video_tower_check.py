"""The server's video tower rows against Hugging Face's tower on the same patches, on the CPU.

The server (sglang-neuron, QWEN3_VL_VIDEO_DUMP=<path>) saves the first video's tower output: per merged row the merged
embedding then the three deepstack features, [396, 2048 * 4] for the 12-frame clip, with the fp32 patches it ran on.
This runs transformers' Qwen3-VL-MoE vision tower (eager, its own per-temporal-group cu_seqlens) on those patches and
prints, per output block, the relative RMS error and the cosine of each row. A tower that let the frames attend across
groups, or spliced groups out of order, gives errors far above bf16 rounding.

    python scripts/video_tower_check.py --model-dir $MODEL_DIR --dump /cache/reference/video_rows_mgvideo.pt
"""
import argparse
import os

import torch

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--dump", required=True)
p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
p.add_argument("--calibrate", action="store_true",
               help="with --dtype float32: also HF's tower in bf16 (the rounding scale) and HF's tower with one "
                    "attention segment over the whole clip (what a missing group mask gives), each against fp32")
args = p.parse_args()

from transformers import Qwen3VLMoeForConditionalGeneration  # noqa: E402

torch.set_num_threads(os.cpu_count() or 1)
d = torch.load(args.dump)
rows, grid, feature = d["rows"].float(), tuple(d["grid"]), d["feature"]
print(f"TOWER dump {args.dump}: rows {tuple(rows.shape)} grid {grid} patches {tuple(feature.shape)}")
model = Qwen3VLMoeForConditionalGeneration.from_pretrained(args.model_dir, dtype=getattr(torch, args.dtype)).eval()
visual = model.model.visual
dtype = getattr(torch, args.dtype)


def run(thw):
    with torch.no_grad():
        out = visual(feature.to(dtype), grid_thw=torch.tensor(thw))
    emb = getattr(out, "pooler_output", None)
    deep = getattr(out, "deepstack_features", None)
    if emb is None:  # older transformers: (embeds, deepstack list)
        emb, deep = out
    if isinstance(emb, (list, tuple)):
        emb = torch.cat(list(emb), 0)
    return torch.cat([emb.float()] + [x.float() for x in deep], dim=-1)


def compare(label, ref, got=None):
    got = rows if got is None else got
    width = ref.shape[1] // 4
    for b, name in enumerate(["merged", "deepstack 0", "deepstack 1", "deepstack 2"]):
        a, r = got[:, b * width:(b + 1) * width], ref[:, b * width:(b + 1) * width]
        rel = float((a - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt())
        cos = torch.nn.functional.cosine_similarity(a, r, dim=-1)
        print(f"TOWER {label} {name}: rel RMS {rel:.4f}, row cosine min {float(cos.min()):.4f} median "
              f"{float(cos.median()):.4f}")


ref = run([list(grid)])
print(f"TOWER HF tower ({args.dtype}, per-group segments) output {tuple(ref.shape)}")
compare("server vs HF", ref)
if args.calibrate:
    import copy

    import sys

    hf = sys.modules[type(visual).__module__]  # the MoE model's own modeling module (its tower's globals)

    full = visual
    visual = copy.deepcopy(full).to(torch.bfloat16)
    dtype = torch.bfloat16
    compare("HF bf16 vs HF fp32", ref, run([list(grid)]))
    visual, dtype = full, torch.float32
    seqlens = hf.get_vision_attention_seqlens
    hf.get_vision_attention_seqlens = lambda g, c, kwargs=None: seqlens(g, c, merge_temporal=True, kwargs=kwargs)
    try:
        compare("HF one segment vs HF fp32", ref, run([list(grid)]))
    finally:
        hf.get_vision_attention_seqlens = seqlens
