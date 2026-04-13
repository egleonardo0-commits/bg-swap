"""
BG Swap Engine — Troca de cor de fundo + compressão de imagens.

Preserva sombras, iluminação e dimensões originais.
O sapato permanece 100% intocado.
"""

import io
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
    """Load and cache the segmentation model.

    BiRefNet-general-lite: state-of-the-art for fine structures (strap gaps,
    cutouts, open toes). Correctly segments gaps as background where u2net fails.
    Called once on first access; cached across all sessions and reruns.
    On HF Spaces cold start, this downloads ~224MB.
    """
    return new_session("birefnet-general-lite")


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color string to RGB tuple."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (227, 223, 220)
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
            alpha_matting_erode_size=3,
        )
    except Exception as e:
        logger.warning("Alpha matting failed (%s), using standard segmentation", e)
        fg_rgba = remove(image, session=session)

    # Extract alpha mask
    fg_array = np.array(fg_rgba)
    alpha = fg_array[:, :, 3].astype(np.float64) / 255.0

    # Clamp high-confidence regions: preserva anti-aliasing em borda (0.15–0.85)
    # mas força pixels sólidos de sapato (≥0.85) a alpha=1.0 pra evitar bleed do novo
    # fundo em sapatos claros, e pixels claramente de fundo (≤0.15) a 0.0.
    alpha = np.where(alpha >= 0.85, 1.0, alpha)
    alpha = np.where(alpha <= 0.15, 0.0, alpha)

    # Original image as float
    original = np.array(image).astype(np.float64)
    img_h, img_w, _ = original.shape

    # Detect reference background color from corners
    cs = max(10, min(img_h, img_w) // 15)
    corner_pixels = np.concatenate([
        original[:cs, :cs].reshape(-1, 3),
        original[:cs, -cs:].reshape(-1, 3),
        original[-cs:, :cs].reshape(-1, 3),
        original[-cs:, -cs:].reshape(-1, 3),
    ])
    ref_bg_color = np.median(corner_pixels, axis=0)   # per-channel (R, G, B)
    ref_luminance = np.mean(ref_bg_color)

    # Shadow preservation ratio
    original_luminance = np.mean(original, axis=2)
    shadow_ratio = np.clip(original_luminance / max(ref_luminance, 1.0), 0.0, 1.05)

    # Shadow ratio só faz sentido em pixels que eram fundo — em regiões de sapato
    # a luminância vem do próprio sapato e distorceria a cor final do novo fundo.
    shadow_ratio = np.where(alpha < 0.5, shadow_ratio, 1.0)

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


def compress_image(
    image: Image.Image,
    target_kb: int = 2048,
    min_quality: int = 10,
) -> tuple[bytes, int, tuple[int, int]]:
    """
    Compress image to fit under target_kb using JPEG quality reduction.

    Strategy:
    1. Binary search on JPEG quality (95 → min_quality)
    2. If quality=min_quality still too big, reduce dimensions proportionally

    Returns: (compressed_bytes, final_quality, final_dimensions)
    """
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")

    target_bytes = target_kb * 1024

    # Quick check: maybe it's already small enough at high quality
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    if buf.tell() <= target_bytes:
        return buf.getvalue(), 95, image.size

    # Binary search on quality
    lo, hi = min_quality, 95
    best_bytes = None
    best_quality = hi

    while lo <= hi:
        mid = (lo + hi) // 2
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=mid)
        size = buf.tell()

        if size <= target_bytes:
            best_bytes = buf.getvalue()
            best_quality = mid
            lo = mid + 1  # try higher quality
        else:
            hi = mid - 1

    if best_bytes is not None:
        return best_bytes, best_quality, image.size

    # Quality at minimum still too large — reduce dimensions
    current = image.copy()
    for scale in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]:
        new_w = int(image.width * scale)
        new_h = int(image.height * scale)
        if new_w < 100 or new_h < 100:
            break
        current = image.resize((new_w, new_h), Image.LANCZOS)
        buf = io.BytesIO()
        current.save(buf, format="JPEG", quality=min_quality)
        if buf.tell() <= target_bytes:
            return buf.getvalue(), min_quality, current.size

    # Last resort: return smallest possible
    buf = io.BytesIO()
    current.save(buf, format="JPEG", quality=min_quality)
    return buf.getvalue(), min_quality, current.size
