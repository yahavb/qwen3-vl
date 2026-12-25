"""The fixed image + prompt of the vision gate and benchmarks, shared by the server client and the CPU reference so both
send byte-identical inputs: media/cat_832x480.png (832x480, 390 image tokens) and a text prompt that brings the chat
prompt to about 1.2k tokens.

VISION_IMAGE=<file in media/ or a path> picks another image (e.g. cat_512x295.jpg, the 512-px JPEG of the traffic
profile); its data URL carries its own type (PNG or JPEG). VISION_SERVED_SIZE=WxH is the size the server resizes every
image to (the vision graph's grid x 16 px, QWEN3_VL_VISION_GRID): served_image() resizes the same way (PIL bicubic), so
the CPU reference sees the pixels the server's tower sees.

VISION_VIDEO=<file in media/ or a path> switches the gate and benchmarks to video input: that mp4 (default clip
cat_sunglasses_12f_352x208.mp4: 12 frames, 16 fps, 352x208, the shape lbw-web's /api/describe sends) as a video_url
data URL, and the video question (VIDEO_QUESTION) instead of the image prompt. The server decodes it with PyAV
(sglang-neuron sglang_patches/qwen3_vl_video.py) and so does the CPU reference (decode_video_frames, the same calls)."""
import base64
import hashlib
import os

_MEDIA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media")
IMAGE = os.path.join(_MEDIA, os.environ.get("VISION_IMAGE") or "cat_832x480.png")
_JPEG = IMAGE.lower().endswith((".jpg", ".jpeg"))
_MIME = "image/jpeg" if _JPEG else "image/png"

# ~800 text tokens of context before the question, so the whole prompt (template + 390 image tokens + text) is ~1.2k
CONTEXT = " ".join([
    "You are reviewing photographs for a travel magazine that publishes a weekly column about animals on holiday.",
    "Each review must name the animal, describe what it wears, describe the background and the light, and say",
    "whether the photo would work as a cover. Reviews are short, factual and in plain English. Do not invent details",
    "that are not visible in the photo, and do not mention the camera or the photographer.",
] * 12)
QUESTION = "Write the review for this photo."

_VIDEO = os.environ.get("VISION_VIDEO", "")
VIDEO = (_VIDEO if os.path.isabs(_VIDEO) else os.path.join(_MEDIA, _VIDEO)) if _VIDEO else ""
VIDEO_QUESTION = ("Describe this video clip in detail: the animal, what it wears, the background, the light, and any "
                  "motion between the frames.")


def video_bytes() -> bytes:
    with open(VIDEO, "rb") as f:
        return f.read()


def video_sha256() -> str:
    return hashlib.sha256(video_bytes()).hexdigest()


def video_data_url(data: bytes = None) -> str:
    return "data:video/mp4;base64," + base64.b64encode(video_bytes() if data is None else data).decode()


def decode_video_frames(data: bytes):
    """``(frames [T, H, W, 3] uint8, average fps)`` by PyAV, the calls sglang-neuron's qwen3_vl_video.decode_frames
    makes."""
    import io

    import av
    import numpy as np

    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
    return np.stack(frames), fps


_variants = {}


def video_variant_data_url(k: int) -> str:
    """The clip with the top-left 16x16 block of its first frame set from ``k``, re-encoded (H.264, PyAV): other
    decoded pixels, so no server cache (the plugin's tower rows, the prefix cache) holds it."""
    if k in _variants:
        return _variants[k]
    import io

    import av

    if "clip" not in _variants:
        _variants["clip"] = decode_video_frames(video_bytes())
    frames, fps = _variants["clip"]
    frames = frames.copy()
    frames[0, :16, :16] = (k % 256, (k // 256) % 256, (k // 65536) % 256)
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as out:
        from fractions import Fraction

        stream = out.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        for f in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    _variants[k] = video_data_url(buf.getvalue())
    return _variants[k]


def image_bytes() -> bytes:
    with open(IMAGE, "rb") as f:
        return f.read()


def image_sha256() -> str:
    return hashlib.sha256(image_bytes()).hexdigest()


def image_data_url() -> str:
    return f"data:{_MIME};base64," + base64.b64encode(image_bytes()).decode()


def served_image():
    """The image as an RGB PIL image at the server's size (VISION_SERVED_SIZE=WxH), bicubic, as the server resizes it
    (sglang_neuron/sglang_patches/qwen3_vl_image_size.py); unresized when the variable is unset."""
    from PIL import Image

    img = Image.open(IMAGE).convert("RGB")
    size = os.environ.get("VISION_SERVED_SIZE", "")
    if size:
        w, h = (int(x) for x in size.lower().split("x"))
        if img.size != (w, h):
            img = img.resize((w, h), Image.Resampling.BICUBIC)
    return img


def variant_data_url(k: int) -> str:
    """The image with pixel (0, 0) set from ``k``: another content hash, so no server cache (SGLang's preprocessed
    image cache, the plugin's vision rows) holds it; the picture is the same to the eye."""
    import io

    from PIL import Image

    img = Image.open(IMAGE).convert("RGB")
    img.putpixel((0, 0), (k % 256, (k // 256) % 256, (k // 65536) % 256))
    buf = io.BytesIO()
    if _JPEG:  # one pixel of a JPEG does not survive its re-encode: the top-left 8x8 block (one DCT block) carries k
        for y in range(8):
            for x in range(8):
                img.putpixel((x, y), (k % 256, (k // 256) % 256, (k // 65536) % 256))
        img.save(buf, format="JPEG", quality=90)
    else:
        img.save(buf, format="PNG")
    return f"data:{_MIME};base64," + base64.b64encode(buf.getvalue()).decode()


def text() -> str:
    if VIDEO:
        return VIDEO_QUESTION
    return CONTEXT + "\n\n" + QUESTION
