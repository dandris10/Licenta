from pydantic import BaseModel
from typing import Optional


class ImageRequest(BaseModel):
    image: str  # base64-encoded image


class InpaintRequest(BaseModel):
    image: str           # base64-encoded image
    mask: str            # base64-encoded mask
    prompt: str
    negative_prompt: Optional[str] = "deformed, blurry, bad anatomy, low quality"
