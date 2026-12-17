"""Time the Hugging Face Qwen3-VL image processor on the fixed 832x480 image (scripts/vision_prompt.py), slow and fast,
on the host CPU: the work SGLang's tokenizer process does per image request before the scheduler sees it.

  python3 scripts/image_processor_bench.py --model-dir <snapshot>
"""
import argparse
import base64
import io
import statistics
import time

from PIL import Image

import vision_prompt

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--iters", type=int, default=20)
a = p.parse_args()

from transformers import AutoImageProcessor

raw = open(vision_prompt.IMAGE, "rb").read()
url = vision_prompt.image_data_url()


def decode():
    data = base64.b64decode(url.split(",", 1)[1])
    return Image.open(io.BytesIO(data)).convert("RGB").resize((832, 480), Image.BICUBIC)


def timed(fn, n):
    fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


print(f"IMGPROC decode+resize: {timed(decode, a.iters):.2f} ms")
img = decode()
for fast in (False, True):
    try:
        proc = AutoImageProcessor.from_pretrained(a.model_dir, use_fast=fast)
    except Exception as err:
        print(f"IMGPROC use_fast={fast}: FAILED {type(err).__name__}: {err}")
        continue
    out = proc(images=[img], return_tensors="pt")
    ms = timed(lambda: proc(images=[img], return_tensors="pt"), a.iters)
    print(f"IMGPROC use_fast={fast} {type(proc).__name__}: {ms:.2f} ms, pixel_values {tuple(out['pixel_values'].shape)}, "
          f"grid {out['image_grid_thw'].tolist()}")
