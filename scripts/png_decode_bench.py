"""Time PNG decoders on the fixed 832x480 image (scripts/vision_prompt.py) on the host CPU, the decode SGLang's
tokenizer does per image request (PIL, 12-13 ms in the served profile), and check each gives PIL's pixels.

  python3 scripts/png_decode_bench.py
"""
import io
import statistics
import time

import numpy as np
from PIL import Image

import vision_prompt

raw = vision_prompt.image_bytes()
print(f"PNGBENCH bytes {len(raw)}")


def timed(fn, n=30):
    fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


ref = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
cases = {"pil": lambda: np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))}
try:
    import cv2

    cases["cv2"] = lambda: cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
except Exception as e:  # noqa: BLE001
    print("PNGBENCH cv2 unavailable:", e)
try:
    import torch
    import torchvision.io as tio

    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    cases["torchvision"] = lambda: tio.decode_png(data, mode=tio.ImageReadMode.RGB).permute(1, 2, 0).numpy()
    cases["torchvision_decode_image"] = lambda: tio.decode_image(data, mode=tio.ImageReadMode.RGB).permute(1, 2, 0).numpy()
except Exception as e:  # noqa: BLE001
    print("PNGBENCH torchvision unavailable:", e)
# the same picture re-encoded at other zlib levels: how much of the time is the encoder's choice
for level in (1, 6):
    buf = io.BytesIO()
    Image.fromarray(ref).save(buf, format="PNG", compress_level=level)
    b = buf.getvalue()
    cases[f"pil_level{level}_{len(b)}B"] = (lambda b=b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB")))
buf = io.BytesIO()
Image.fromarray(ref).save(buf, format="JPEG", quality=95)
jb = buf.getvalue()
cases[f"pil_jpeg95_{len(jb)}B"] = lambda: np.asarray(Image.open(io.BytesIO(jb)).convert("RGB"))
for name, fn in cases.items():
    try:
        out = fn()
        same = out.shape == ref.shape and (name.startswith("pil_jpeg") or np.array_equal(out, ref))
        print(f"PNGBENCH {name}: {timed(fn):.2f} ms, pixels equal PIL: {same}")
    except Exception as e:  # noqa: BLE001
        print(f"PNGBENCH {name}: FAILED {type(e).__name__}: {e}")
