from fastapi import APIRouter, HTTPException

from models.schemas import ImageRequest, InpaintRequest
from services.segmentation_service import run_segmentation
from services.inpainting_service import run_inpainting

router = APIRouter()


@router.post("/predict")
async def predict(request: ImageRequest) -> dict:
    """
    Run all segmentation models against the uploaded image.

    Request body:
        image (str): base64-encoded image.

    Returns:
        {"results": [{"label": str, "mask": str, "objects": [...]}, ...]}
    """
    try:
        return run_segmentation(request.image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/stable-diffusion")
async def stable_diffusion_predict(request: InpaintRequest) -> dict:
    """
    Run SDXL inpainting using the supplied image, mask, and prompt.

    Request body:
        image           (str): base64-encoded source image.
        mask            (str): base64-encoded mask image.
        prompt          (str): text prompt describing the desired fill.
        negative_prompt (str, optional): undesired attributes.

    Returns:
        {"result": "<base64-encoded-png>"}
    """
    try:
        return run_inpainting(
            b64_image=request.image,
            b64_mask=request.mask,
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
