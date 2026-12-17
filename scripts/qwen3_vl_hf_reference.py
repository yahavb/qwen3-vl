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
args = p.parse_args()

from PIL import Image  # noqa: E402
from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration  # noqa: E402

torch.set_num_threads(os.cpu_count() or 1)
dtype = getattr(torch, args.dtype)
print(f"REFERENCE image sha256={vision_prompt.image_sha256()} dtype={args.dtype} threads={torch.get_num_threads()}")
processor = AutoProcessor.from_pretrained(args.model_dir)
t = time.time()
model = Qwen3VLMoeForConditionalGeneration.from_pretrained(args.model_dir, dtype=dtype).eval()
print(f"REFERENCE loaded in {time.time() - t:.0f}s")
image = Image.open(vision_prompt.IMAGE).convert("RGB")
messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": vision_prompt.text()}]}]
inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                       return_tensors="pt")
print(f"REFERENCE prompt_tokens={inputs['input_ids'].shape[1]} image_grid_thw={inputs['image_grid_thw'].tolist()}")
t = time.time()
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
new = out[0, inputs["input_ids"].shape[1]:]
answer = processor.decode(new, skip_special_tokens=True)
print(f"REFERENCE generated {new.shape[0]} tokens in {time.time() - t:.0f}s")
print(f"REFERENCE answer: {answer!r}")
json.dump({"answer": answer, "token_ids": new.tolist(), "prompt_tokens": int(inputs["input_ids"].shape[1]),
           "dtype": args.dtype, "image_sha256": vision_prompt.image_sha256()}, open(args.out, "w"), indent=1)
