import torch
import numpy as np
from pathlib import Path
from diffusers import AutoPipelineForInpainting

# Directory where this file (and the .pt files) live
_MODELS_DIR = Path(__file__).parent

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASS_LABELS = [
    "background", "top", "outer", "skirt", "dress", "pants",
    "leggings", "headwear", "eyeglass", "neckwear", "belt",
    "footwear", "bag", "hair", "face", "skin", "ring",
    "wrist wearing", "socks", "gloves", "necklace", "rompers",
    "earrings", "tie",
]

COLORS = np.array(
    [
        [0, 0, 0],     [128, 0, 0],   [0, 128, 0],   [128, 128, 0],
        [0, 0, 128],   [128, 0, 128], [0, 128, 128], [128, 128, 128],
        [64, 0, 0],    [192, 0, 0],   [64, 128, 0],  [192, 128, 0],
        [64, 0, 128],  [192, 0, 128], [64, 128, 128],[192, 128, 128],
        [0, 64, 0],    [128, 64, 0],  [0, 192, 0],   [128, 192, 0],
        [0, 64, 128],  [128, 64, 128],[0, 192, 128], [128, 192, 128],
    ],
    dtype=np.uint8,
)

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """Loads and holds all ML models as a singleton-style registry."""

    def __init__(self):
        self.segmentation_models: dict[str, torch.jit.ScriptModule] = {}
        self.inpainting_pipe = None

    def load_all(self) -> None:
        """Load every model once at startup."""
        self._load_segmentation_models()
        self._load_inpainting_pipeline()
        print("All models loaded.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_segmentation_models(self) -> None:
        model_definitions = [
            ("U-Net Simple",    "unet_att&residuals_compiled.pt"),
            ("U-Net Attention", "unet_simple_compiled.pt"),
            ("U-Net Residual",  "unet_att&residuals_compiled.pt"),
            ("U-Net Hybrid",    "unet_hybrid_compiled.pt"),
        ]
        for label, path in model_definitions:
            abs_path = _MODELS_DIR / path
            m = torch.jit.load(str(abs_path), map_location=device)
            m.eval()
            self.segmentation_models[label] = m

    def _load_inpainting_pipeline(self) -> None:
        self.inpainting_pipe = AutoPipelineForInpainting.from_pretrained(
            "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        ).to("cuda")
        self.inpainting_pipe.enable_model_cpu_offload()


# ---------------------------------------------------------------------------
# Module-level singleton – imported by services
# ---------------------------------------------------------------------------

registry = ModelRegistry()