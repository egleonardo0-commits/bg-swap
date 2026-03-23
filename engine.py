"""
BG Swap Engine — Troca de cor de fundo para fotos de estúdio.

Preserva sombras, iluminação e dimensões originais.
O sapato permanece 100% intocado.
"""

import logging

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from rembg import new_session, remove

logger = logging.getLogger(__name__)

# Images larger than this get resized before processing to prevent OOM
MAX_DIMENSION = 4096


@st.cache_resource(show_spinner=False)
def load_model():
    """Load and cache the u2net segmentation model.

    Called once on first access; cached across all sessions and reruns.
    On HF Spaces cold start, this downloads ~170MB.
    """
    return new_session("u2net")


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color string to RGB tuple."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (213, 213, 213)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def process_image(
    image: Image.Image,
    target_color: tuple[int, int, int],
    session=None,
) -> Image.Image:
    """
    Replace studio background color while preserving shadows and lighting.

    Algorithm:
    1. Segment foreground (shoe) from background using rembg
    2. Detect original background luminance from corner samples
    3. Calculate shadow ratio per pixel (how dark vs reference background)
    4. Apply target color with same shadow ratios (preserves studio look)
    5. Alpha-composite shoe over new background (shoe pixels untouched)
    """
    # Fix EXIF orientation (camera rotation metadata)
    image = ImageOps.exif_transpose(image)

    if image.mode != "RGB":
        image = image.convert("RGB")

    original_size = image.size

    # Resize oversized images to prevent OOM
    w, h = image.size
    if w > MAX_DIMENSION or h > MAX_DIMENSION:
        ratio = min(MAX_DIMENSION / w, MAX_DIMENSION / h)
        image = image.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
        logger.info("Resized %dx%d → %dx%d", w, h, image.width, image.height)

    # Use provided session or load cached model
    if session is None:
        session = load_model()

    # Segment foreground — alpha_matting with fallback to standard
    try:
        fg_rgba = remove(
            image,
            session=session,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
        )
    except Exception as e:
        logger.warning("Alpha matting failed (%s), using standard segmentation", e)
        fg_rgba = remove(image, session=session)

    # Extract alpha mask
    fg_array = np.array(fg_rgba)
    alpha = fg_array[:, :, 3].astype(np.float64) / 255.0

    # Original image as float
    original = np.array(image).astype(np.float64)
    img_h, img_w, _ = original.shape

    # Detect reference background luminance from corners
    cs = max(10, min(img_h, img_w) // 15)
    corner_pixels = np.concatenate([
        original[:cs, :cs].reshape(-1, 3),
        original[:cs, -cs:].reshape(-1, 3),
        original[-cs:, :cs].reshape(-1, 3),
        original[-cs:, -cs:].reshape(-1, 3),
    ])
    ref_luminance = np.mean(np.median(corner_pixels, axis=0))

    # Shadow preservation ratio
    original_luminance = np.mean(original, axis=2)
    shadow_ratio = np.clip(original_luminance / max(ref_luminance, 1.0), 0.0, 1.05)

    # New background with preserved shadows
    target = np.array(target_color, dtype=np.float64)
    new_bg = np.zeros_like(original)
    for c in range(3):
        new_bg[:, :, c] = target[c] * shadow_ratio

    # Alpha composite: shoe over new background
    alpha_3d = alpha[:, :, np.newaxis]
    result = original * alpha_3d + new_bg * (1.0 - alpha_3d)

    # Finalize
    result = np.clip(result, 0, 255).astype(np.uint8)
    result_img = Image.fromarray(result)

    # Restore original size if was resized
    if result_img.size != original_size:
        result_img = result_img.resize(original_size, Image.LANCZOS)

    return result_img
