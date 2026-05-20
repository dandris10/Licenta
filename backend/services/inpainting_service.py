import base64

import cv2
import numpy as np
from PIL import Image, ImageFilter

from models.ml_models import registry

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SD_SIZE = 1024  # SDXL is trained on 1024 × 1024


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_to_pil(b64_string: str, target_size: int) -> Image.Image:
    """Decode a base64 image to a PIL Image resized to *target_size*."""
    image_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return pil.resize((target_size, target_size), Image.LANCZOS)


def _prepare_mask(b64_mask: str, target_size: int) -> Image.Image:
    """Decode, resize, threshold, and dilate the inpainting mask."""
    pil_mask = _decode_to_pil(b64_mask, target_size)
    pil_mask = pil_mask.convert("L")
    pil_mask = pil_mask.point(lambda x: 255 if x > 1 else 0)
    pil_mask = pil_mask.filter(ImageFilter.MaxFilter(11))
    return pil_mask


def _encode_pil(pil_img: Image.Image) -> str:
    """Encode a PIL Image to a base64 PNG string."""
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    success, buffer = cv2.imencode(".png", bgr)
    if not success:
        raise ValueError("Could not encode output image.")
    return base64.b64encode(buffer).decode("utf-8")


# ---------------------------------------------------------------------------
# Public service function
# ---------------------------------------------------------------------------

def run_inpainting(
    b64_image: str,
    b64_mask: str,
    prompt: str,
    negative_prompt: str,
) -> dict:
    """
    Run SDXL inpainting and return the result as a base64-encoded image.

    Returns:
        {"result": "<base64-png>"}
    """
    raw_bytes = base64.b64decode(b64_image)
    nparr = np.frombuffer(raw_bytes, np.uint8)
    raw_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    orig_h, orig_w = raw_bgr.shape[:2]

    pil_img = Image.fromarray(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))
    pil_img = pil_img.resize((SD_SIZE, SD_SIZE), Image.LANCZOS)

    pil_mask = _prepare_mask(b64_mask, SD_SIZE)

    output: Image.Image = registry.inpainting_pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=pil_img,
        mask_image=pil_mask,
        num_inference_steps=20,
        strength=0.99,
        guidance_scale=8.0,
    ).images[0]

    output = output.resize((orig_w, orig_h), Image.LANCZOS)

    return {"result": _encode_pil(output)}
