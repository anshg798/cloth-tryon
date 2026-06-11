"""
pipeline_loader.py  —  HuggingFace Space backend
──────────────────────────────────────────────────
Instead of loading 5 GB of weights locally, this calls the
IDM-VTON HuggingFace Space via gradio_client.

The Space runs on ZeroGPU (A10G, 24 GB VRAM) for free.
Inference time: ~20–35 seconds per request.

Setup (one time):
  1. Duplicate https://huggingface.co/spaces/Nymbo/Virtual-Try-On
     to your own account (so you aren't rate-limited on the public Space)
  2. Set HF_SPACE=YOUR_USERNAME/IDM-VTON in your .env
  3. Set HF_TOKEN=your_token in your .env
"""

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from PIL import Image

logger = logging.getLogger("virtual-tryon.loader")


# ── HF Space Pipeline ─────────────────────────────────────────────────────────

def load_idmvton_pipeline(
    model_id: str = "Nymbo/Virtual-Try-On",   # overridden by HF_SPACE env var
    device: str = "cpu",                        # ignored — inference is remote
    mixed_precision: str = "no",               # ignored — inference is remote
):
    """
    Returns a pipeline wrapper that calls the HF Gradio Space.
    No local model weights are downloaded.
    """
    space_id = os.getenv("HF_SPACE", model_id)
    hf_token = os.getenv("HF_TOKEN", None)

    logger.info(f"Connecting to HuggingFace Space: '{space_id}'...")
    return _HFSpacePipelineWrapper(space_id=space_id, hf_token=hf_token)


def load_mask_generator(device: str = "cpu"):
    """
    Mask generation is handled server-side by the HF Space itself.
    Return a no-op stub so the rest of the code stays the same.
    """
    return _NoOpMaskGenerator()


# ── HF Space wrapper ──────────────────────────────────────────────────────────

class _HFSpacePipelineWrapper:
    """
    Calls the IDM-VTON Gradio Space via gradio_client.
    The Space auto-generates the clothing mask internally,
    so we don't need a local Segformer model at all.
    """

    def __init__(self, space_id: str, hf_token: Optional[str] = None):
        self.space_id = space_id
        self.hf_token = hf_token
        self._client = None
        self._connect()

    def _connect(self):
        """Connect (or reconnect) to the Gradio Space."""
        from gradio_client import Client
        try:
            if self.hf_token:
                os.environ["HF_TOKEN"] = self.hf_token
                os.environ["HUGGING_FACE_HUB_TOKEN"] = self.hf_token
                os.environ["HUGGINGFACE_TOKEN"] = self.hf_token
            kwargs = {}
            if self.hf_token:
                kwargs["hf_token"] = self.hf_token
            self._client = Client(self.space_id, **kwargs)
            logger.info(f"Connected to HF Space '{self.space_id}' ✅")
        except Exception as exc:
            logger.error(f"Could not connect to HF Space '{self.space_id}': {exc}")
            raise

    def __call__(
        self,
        image,             # PIL Image – person (unused; path passed to Space)
        condition_image,   # PIL Image – garment
        mask_image,        # PIL Image – ignored (Space generates its own mask)
        num_inference_steps: int = 30,
        guidance_scale: float = 2.0,
        generator=None,
        height: int = 1024,
        width: int = 768,
    ):
        """Call the remote Space and return a result object with .images[0]."""
        from gradio_client import handle_file

        # Save PIL images to temp files (gradio_client needs file paths)
        with tempfile.TemporaryDirectory() as tmpdir:
            person_path  = str(Path(tmpdir) / "person.png")
            garment_path = str(Path(tmpdir) / "garment.png")

            image.save(person_path, format="PNG")
            condition_image.save(garment_path, format="PNG")

            # Retry once on connection error
            try:
                result = self._call_space(
                    person_path, garment_path, num_inference_steps
                )
            except Exception as exc:
                logger.warning(f"First attempt failed ({exc}), reconnecting…")
                self._connect()
                result = self._call_space(
                    person_path, garment_path, num_inference_steps
                )

        return result

    def _call_space(self, person_path: str, garment_path: str, steps: int):
        """
        Exact API signature from client.view_api() on yisol/IDM-VTON:

        predict(dict, garm_img, garment_des, is_checked, is_checked_crop,
                denoise_steps, seed, api_name="/tryon")
        -> (output: filepath, masked_image_output: filepath)

        Parameters:
          dict             – ImageEditor: {background, layers, composite}
          garm_img         – garment image filepath
          garment_des      – short text description (str, required)
          is_checked       – bool, auto-mask ON  (default True)
          is_checked_crop  – bool, auto-crop     (default False)
          denoise_steps    – float (default 30)
          seed             – float (default 42)
        """
        from gradio_client import handle_file

        logger.info(f"Calling HF Space '{self.space_id}' (steps={steps})…")

        raw = self._client.predict(
            {
                "background": handle_file(person_path),  # person image
                "layers":     [],
                "composite":  None,
            },
            handle_file(garment_path),  # garment image
            "shirt",                    # garment_des  — any short text
            True,                       # is_checked       — auto-mask ON
            False,                      # is_checked_crop  — default False
            float(steps),               # denoise_steps    — must be float
            42.0,                       # seed             — must be float
            api_name="/tryon",
        )

        # raw[0] = result image path, raw[1] = masked person image path (unused)
        result_image_path = raw[0]
        result_img = Image.open(result_image_path).convert("RGB")
        logger.info("HF Space returned result ✅")

        return _FakeResult(result_img)


class _FakeResult:
    """Mimics diffusers pipeline output so tryon.py doesn't need changing."""
    def __init__(self, image: Image.Image):
        self.images = [image]


# ── No-op mask generator ──────────────────────────────────────────────────────

class _NoOpMaskGenerator:
    """
    The HF Space generates its own mask internally.
    This stub satisfies the interface without doing any work.
    """

    def generate(self, person_img, garment_type: str = "upper"):
        w, h = person_img.size
        # Return a white mask (the Space ignores it anyway)
        from PIL import Image
        mask = Image.new("L", (w, h), 255)
        return mask, person_img
