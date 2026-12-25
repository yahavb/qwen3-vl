"""The CPU reference answer for the vision gate: Hugging Face transformers' Qwen3-VL-MoE, eager, on the host, greedy,
on the fixed image + prompt (vision_prompt.py) through the processor's own chat template. Writes the answer, its token
ids and the prompt length to --out (JSON), which sglang_vision_client.py gate --reference compares with.

    python scripts/qwen3_vl_hf_reference.py --model-dir $MODEL_DIR --dtype bfloat16 --max-new-tokens 128 --out ref.json
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision_prompt  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
p.add_argument("--max-new-tokens", type=int, default=128)
p.add_argument("--out", required=True)
p.add_argument("--score-only", action="store_true", help="skip the greedy answer: only teacher-force --score-dump")
p.add_argument("--score-dump", default="", help="a gate's --dump: teacher-force the server's answer through this model")
args = p.parse_args()

from PIL import Image  # noqa: E402
from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration  # noqa: E402

torch.set_num_threads(os.cpu_count() or 1)
dtype = getattr(torch, args.dtype)
if vision_prompt.VIDEO:
    print(f"REFERENCE video {vision_prompt.VIDEO} sha256={vision_prompt.video_sha256()} dtype={args.dtype} threads={torch.get_num_threads()}")
else:
    print(f"REFERENCE image {vision_prompt.IMAGE} sha256={vision_prompt.image_sha256()} served_size={os.environ.get('VISION_SERVED_SIZE', '-')} dtype={args.dtype} threads={torch.get_num_threads()}")
processor = AutoProcessor.from_pretrained(args.model_dir)
t = time.time()
model = Qwen3VLMoeForConditionalGeneration.from_pretrained(args.model_dir, dtype=dtype).eval()
print(f"REFERENCE loaded in {time.time() - t:.0f}s")
if vision_prompt.VIDEO:
    # the server's path: every frame decoded by PyAV (as sglang-neuron's qwen3_vl_video), the chat template's video
    # placeholder, and the HF processor with the frames' metadata (fps, indices: the prompt's timestamps), no sampling
    import hashlib

    import numpy as np

    frames, fps = vision_prompt.decode_video_frames(vision_prompt.video_bytes())
    print(f"REFERENCE video frames {frames.shape} fps {fps} sha256 of the RGB frames "
          f"{hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()}")
    n = frames.shape[0]
    metadata = {"fps": fps, "duration": n / fps, "total_num_frames": n,
                "frames_indices": np.arange(n, dtype=np.int64), "video_backend": "pyav"}
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": vision_prompt.text()}]}]
    chat = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[chat], videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)], video_metadata=[metadata],
                       do_sample_frames=False, return_tensors="pt")
    pv = inputs["pixel_values_videos"].to(torch.float32).contiguous()
    print(f"REFERENCE prompt_tokens={inputs['input_ids'].shape[1]} video_grid_thw={inputs['video_grid_thw'].tolist()} "
          f"sha256 of the fp32 patches {hashlib.sha256(pv.numpy().tobytes()).hexdigest()}")
else:
    image = vision_prompt.served_image()
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": vision_prompt.text()}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt")
    print(f"REFERENCE prompt_tokens={inputs['input_ids'].shape[1]} image_grid_thw={inputs['image_grid_thw'].tolist()}")
prompt_len = inputs["input_ids"].shape[1]
result = {"answer": None, "token_ids": [], "margins": [], "prompt_tokens": int(prompt_len), "dtype": args.dtype,
          "image_sha256": vision_prompt.image_sha256(),
          "video_sha256": vision_prompt.video_sha256() if vision_prompt.VIDEO else None}
if not args.score_only:
    t = time.time()
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, output_scores=True,
                             return_dict_in_generate=True)
    new = gen.sequences[0, prompt_len:]
    answer = processor.decode(new, skip_special_tokens=True)
    # top-1 minus top-2 logit of each generated token: how close each greedy choice was
    margins = []
    for scores in gen.scores:
        top = scores[0].float().topk(2)
        margins.append(float(top.values[0] - top.values[1]))
    print(f"REFERENCE generated {new.shape[0]} tokens in {time.time() - t:.0f}s")
    print(f"REFERENCE answer: {answer!r}")
    low = sorted(range(len(margins)), key=lambda i: margins[i])[:5]
    print("REFERENCE closest greedy choices (token index, token, margin): " + ", ".join(
        f"{i} {processor.decode(new[i:i + 1])!r} {margins[i]:.3f}" for i in low))
    result.update(answer=answer, token_ids=new.tolist(), margins=margins)

if args.score_dump and os.path.exists(args.score_dump):
    # teacher-force the server's answer: at each of its tokens, this model's top-1 and margin there
    server = json.load(open(args.score_dump))[0]["answer"]
    ids = processor.tokenizer(server, add_special_tokens=False, return_tensors="pt")["input_ids"]
    full = {k: v for k, v in inputs.items()}
    full["input_ids"] = torch.cat([inputs["input_ids"], ids], dim=1)
    full["attention_mask"] = torch.ones_like(full["input_ids"])
    if "mm_token_type_ids" in inputs:
        full["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros_like(ids)], dim=1)
    t = time.time()
    with torch.no_grad():
        logits = model(**full).logits[0, prompt_len - 1:-1].float()  # predicts each server token
    logp = torch.log_softmax(logits, -1)
    target = ids[0]
    top2 = logits.topk(2, dim=-1)
    agree = (top2.indices[:, 0] == target)
    ce = float(-logp.gather(1, target[:, None]).mean())
    rows = []
    for i in (~agree).nonzero().flatten().tolist():
        rows.append({"index": i, "server": processor.decode(target[i:i + 1]),
                     "model_top1": processor.decode(top2.indices[i, :1]),
                     "gap_top1_minus_server": float(logits[i, top2.indices[i, 0]] - logits[i, target[i]])})
    print(f"SCORE server answer through the CPU {args.dtype} model ({time.time() - t:.0f}s): {len(target)} tokens, "
          f"top-1 agreement {int(agree.sum())}/{len(target)}, cross-entropy {ce:.4f}")
    for r in rows:
        print(f"SCORE   token {r['index']}: server {r['server']!r}, CPU top-1 {r['model_top1']!r}, "
              f"logit gap {r['gap_top1_minus_server']:.3f}")
    result["score"] = {"server_answer": server, "tokens": len(target), "agree": int(agree.sum()), "ce": ce,
                       "disagreements": rows}
json.dump(result, open(args.out, "w"), indent=1)
