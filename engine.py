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
from scipy.ndimage import label as ndlabel, binary_opening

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
        return (227, 223, 220)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _refine_alpha_for_holes(alpha, original, ref_bg_color, max_rgb_distance=80.0):
    """
    Fix interior holes in the alpha mask — gaps between straps, cutouts, open toes.

    rembg often classifies the background visible through shoe openings as
    foreground (alpha ≈ 1.0). This detects those pixels by color similarity
    to the studio background and reduces their alpha so the new color applies.

    Safety guards:
    - Morphological opening removes isolated noise pixels
    - Components > 25% of foreground area are ignored (likely shoe surface)
    - If > 50% of foreground matches background color, skip entirely
      (handles white-shoe-on-white-background without damaging the shoe)
    """
    is_foreground = alpha > 0.4
    fg_area = np.sum(is_foreground)
    if fg_area == 0:
        return alpha

    # Euclidean RGB distance to reference background color
    diff = original - ref_bg_color[np.newaxis, np.newaxis, :]
    rgb_distance = np.sqrt(np.sum(diff ** 2, axis=2))

    # Candidate pixels: foreground + color close to background
    candidates = is_foreground & (rgb_distance < max_rgb_distance)

    # Remove isolated pixels (noise)
    candidates = binary_opening(candidates, structure=np.ones((3, 3)), iterations=1)

    candidate_count = int(np.sum(candidates))
    if candidate_count == 0:
        return alpha

    # Safety: if significant portion of foreground matches bg color, skip entirely
    # (handles light-colored products on light backgrounds without damaging surfaces)
    if candidate_count > fg_area * 0.2:
        logger.info("Hole refinement skipped: %d%% of foreground matches bg",
                     int(candidate_count / fg_area * 100))
        return alpha

    # Size filter: ignore components larger than 25% of foreground
    labeled, num_features = ndlabel(candidates)
    max_hole = fg_area * 0.25
    for i in range(1, num_features + 1):
        if np.sum(labeled == i) > max_hole:
            candidates[labeled == i] = False

    candidate_count = int(np.sum(candidates))
    if candidate_count == 0:
        return alpha

    # Smooth alpha reduction: closer to bg color → more transparent
    refined = alpha.copy()
    blend = np.clip(rgb_distance / max_rgb_distance, 0.0, 1.0) ** 2
    refined[candidates] = alpha[candidates] * blend[candidates]

    logger.info("Hole refinement: %d pixels corrected", candidate_count)
    return refined


def process_image(
    image: Image.Image,
    target_color: tuple[int, int, int],
    session=None,
) -> Image.Image:
    """
    Replace studio background color while preserving shadows and lighting.

    Algorithm:
    1. Segment foreground (shoe) from background using rembg
    2. Refine alpha mask for interior holes (straps, cutouts)
    3. Detect original background luminance from corner samples
    4. Calculate shadow ratio per pixel (how dark vs reference background)
    5. Apply target color with same shadow ratios (preserves studio look)
    6. Alpha-composite shoe over new background (shoe pixels untouched)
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

    # Refine alpha for interior holes (gaps between straps, cutouts, open toes)
    alpha = _refine_alpha_for_holes(alpha, original, ref_bg_color)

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
