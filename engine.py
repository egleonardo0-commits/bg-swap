"""
BG Swap Engine — Troca de cor de fundo para fotos de estúdio.

Preserva sombras, iluminação e dimensões originais.
O sapato permanece 100% intocado.
"""

import numpy as np
from PIL import Image, ImageOps
from rembg import remove


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color string to RGB tuple."""
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def process_image(
    image: Image.Image,
    target_color: tuple[int, int, int],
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

    # Ensure RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    original_size = image.size

    # --- Step 1: Segment foreground ---
    fg_rgba = remove(
        image,
        alpha_matting=True,
        alpha_matting_foreground_threshold=240,
        alpha_matting_background_threshold=10,
        alpha_matting_erode_size=10,
    )

    # --- Step 2: Extract alpha mask ---
    fg_array = np.array(fg_rgba)
    alpha = fg_array[:, :, 3].astype(np.float64) / 255.0

    # --- Step 3: Original image as float ---
    original = np.array(image).astype(np.float64)
    h, w, _ = original.shape

    # --- Step 4: Detect reference background from corners ---
    cs = max(10, min(h, w) // 15)
    corner_pixels = np.concatenate(
        [
            original[:cs, :cs].reshape(-1, 3),
            original[:cs, -cs:].reshape(-1, 3),
            original[-cs:, :cs].reshape(-1, 3),
            original[-cs:, -cs:].reshape(-1, 3),
        ]
    )
    ref_luminance = np.mean(np.median(corner_pixels, axis=0))

    # --- Step 5: Shadow preservation ratio ---
    # Clean background pixels → ratio ~1.0
    # Shadow pixels → ratio < 1.0 (proportionally darker)
    original_luminance = np.mean(original, axis=2)
    shadow_ratio = np.clip(original_luminance / max(ref_luminance, 1.0), 0.0, 1.05)

    # --- Step 6: New background with preserved shadows ---
    target = np.array(target_color, dtype=np.float64)
    new_bg = np.zeros_like(original)
    for c in range(3):
        new_bg[:, :, c] = target[c] * shadow_ratio

    # --- Step 7: Alpha composite (shoe over new background) ---
    alpha_3d = alpha[:, :, np.newaxis]
    result = original * alpha_3d + new_bg * (1.0 - alpha_3d)

    # --- Step 8: Finalize ---
    result = np.clip(result, 0, 255).astype(np.uint8)
    result_img = Image.fromarray(result)

    if result_img.size != original_size:
        result_img = result_img.resize(original_size, Image.LANCZOS)

    return result_img
