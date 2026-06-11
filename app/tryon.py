"""
app/tryon.py
─────────────
Public interface for the try-on pipeline.
Delegates to pipeline_loader which calls the HF Space remotely.
"""

import io
import logging
import random
from typing import Literal

from PIL import Image

logger = logging.getLogger("virtual-tryon.pipeline")

GarmentType = Literal["upper", "lower", "full"]


class TryOnPipeline:

    def __init__(
        self,
        device: str = "cpu",           # ignored when using HF Space
        model_id: str = "Nymbo/Virtual-Try-On",
        mixed_precision: str = "no",   # ignored when using HF Space
    ):
        self.device = device
        self.model_id = model_id
        self.mixed_precision = mixed_precision
        self.is_ready = False
        self._pipe = None
        self._mask_gen = None

    def load(self):
        from app.pipeline_loader import load_idmvton_pipeline, load_mask_generator
        logger.info(f"Connecting to inference backend: '{self.model_id}'…")
        self._pipe = load_idmvton_pipeline(
            model_id=self.model_id,
            device=self.device,
            mixed_precision=self.mixed_precision,
        )
        self._mask_gen = load_mask_generator(device=self.device)
        self.is_ready = True
        logger.info("Pipeline ready ✅")

    def unload(self):
        self._pipe = None
        self._mask_gen = None
        self.is_ready = False

    def run(
        self,
        person_bytes: bytes,
        garment_bytes: bytes,
        garment_type: GarmentType = "upper",
        num_inference_steps: int = 30,
        guidance_scale: float = 2.0,
        seed: int = -1,
    ) -> Image.Image:
        if not self.is_ready:
            raise RuntimeError("Pipeline is not loaded. Call load() first.")

        person_img  = _bytes_to_pil(person_bytes)
        garment_img = _bytes_to_pil(garment_bytes)

        # Resize to standard dimensions before sending
        person_img  = _resize_image(person_img,  target_w=768, target_h=1024)
        garment_img = _resize_image(garment_img, target_w=768, target_h=1024)

        mask, person_masked = self._mask_gen.generate(person_img, garment_type=garment_type)

        if seed == -1:
            seed = random.randint(0, 2**31)

        logger.info(f"Inference | steps={num_inference_steps} seed={seed}")

        result = self._pipe(
            image=person_img,
            condition_image=garment_img,
            mask_image=mask,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=None,
            height=1024,
            width=768,
        )
        return result.images[0]


def _bytes_to_pil(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _resize_image(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src_w, src_h = img.size
    scale = max(target_w / src_w, target_h / src_h)
    new_w, new_h = int(src_w * scale), int(src_h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - target_w) // 2
    top  = (new_h - target_h) // 2
    return img.crop((left, top, left + target_w, top + target_h))
