"""The fixed image + prompt of the vision gate and benchmarks, shared by the server client and the CPU reference so both
send byte-identical inputs: media/cat_832x480.png (832x480, 390 image tokens) and a text prompt that brings the chat
prompt to about 1.2k tokens."""
import base64
import hashlib
import os

IMAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media", "cat_832x480.png")

# ~800 text tokens of context before the question, so the whole prompt (template + 390 image tokens + text) is ~1.2k
CONTEXT = " ".join([
    "You are reviewing photographs for a travel magazine that publishes a weekly column about animals on holiday.",
    "Each review must name the animal, describe what it wears, describe the background and the light, and say",
    "whether the photo would work as a cover. Reviews are short, factual and in plain English. Do not invent details",
    "that are not visible in the photo, and do not mention the camera or the photographer.",
] * 12)
QUESTION = "Write the review for this photo."


def image_bytes() -> bytes:
    with open(IMAGE, "rb") as f:
        return f.read()


def image_sha256() -> str:
    return hashlib.sha256(image_bytes()).hexdigest()


def image_data_url() -> str:
    return "data:image/png;base64," + base64.b64encode(image_bytes()).decode()


def variant_data_url(k: int) -> str:
    """The image with pixel (0, 0) set from ``k``: another content hash, so no server cache (SGLang's preprocessed
    image cache, the plugin's vision rows) holds it; the picture is the same to the eye."""
    import io

    from PIL import Image

    img = Image.open(IMAGE).convert("RGB")
    img.putpixel((0, 0), (k % 256, (k // 256) % 256, (k // 65536) % 256))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def text() -> str:
    return CONTEXT + "\n\n" + QUESTION
