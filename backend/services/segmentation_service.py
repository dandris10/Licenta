import base64

import cv2
import numpy as np
import torch

from models.ml_models import registry, device, CLASS_LABELS, COLORS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CONFIDENCE_THRESHOLD = 0.7


def _decode_image(b64_string: str) -> np.ndarray:
    """Decode a base64 string into a BGR OpenCV image."""
    image_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def _encode_image(cv2_img: np.ndarray) -> str:
    """Encode a BGR OpenCV image to a base64 PNG string."""
    success, buffer = cv2.imencode(".png", cv2_img)
    if not success:
        raise ValueError("Could not encode image to PNG.")
    return base64.b64encode(buffer).decode("utf-8")


def _build_tensor(bgr_img: np.ndarray) -> torch.Tensor:
    """Resize, convert to RGB, normalise, and move to the correct device."""
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (256, 256))
    tensor = torch.from_numpy(resized).float() / 255.0
    return tensor.permute(2, 0, 1).unsqueeze(0).to(device)


def _run_single_model(model: torch.jit.ScriptModule, img_tensor: torch.Tensor, label: str) -> dict:
    """
    Run one segmentation model and return a result dict ready for the API
    response.
    """
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)
        conf_map, pred_mask = torch.max(probs, dim=1)
        conf_map = conf_map.squeeze(0).cpu().numpy()
        mask = pred_mask.squeeze(0).cpu().numpy()
        mask[conf_map < CONFIDENCE_THRESHOLD] = 0

    colored_mask = COLORS[mask]
    combined_mask_b64 = _encode_image(colored_mask)

    objects = []
    for idx in np.unique(mask).tolist():
        if idx == 0 or idx >= len(CLASS_LABELS):
            continue
        per_item_mask = np.zeros_like(mask)
        per_item_mask[mask == idx] = idx
        colored_item = COLORS[per_item_mask]
        objects.append({
            "name": CLASS_LABELS[idx],
            "mask": _encode_image(colored_item),
        })

    return {"label": label, "mask": combined_mask_b64, "objects": objects}


# ---------------------------------------------------------------------------
# Public service function
# ---------------------------------------------------------------------------

def run_segmentation(b64_image: str) -> dict:
    """
    Run all registered segmentation models against the supplied image.

    Returns:
        {"results": [<model_result>, ...]}
    """
    raw_img = _decode_image(b64_image)
    img_tensor = _build_tensor(raw_img)

    results = [
        _run_single_model(model, img_tensor, label)
        for label, model in registry.segmentation_models.items()
    ]
    return {"results": results}
