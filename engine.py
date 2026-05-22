"""
BG Swap Engine — Troca de cor de fundo + compressão de imagens.

Pipeline v5.0 (2026-04-15, hybrid semantic+chroma):
    1. bria-rmbg → hard semantic shoe mask (no color ambiguity)
    2. Erode/dilate 2px → definite_fg / definite_bg / edge_band
    3. In edge_band: refine alpha via distance-to-bg_color (anti-alias)
    4. Shadow preservation (luminance ratio) applied ONLY to definite_bg
       pixels — never on shoe nor edge, so no dark halo, no color shift
    5. Composite: result = orig * alpha + new_bg * (1 - alpha)

Why hybrid: pure chroma-key shifts colors on shoes close to bg color
(cream on white). Pure ML binary has pixel-perfect edges (visible line).
The hybrid uses ML for semantic fg/bg decision + chroma-key only in a
narrow 4-pixel ring for natural edge anti-aliasing.
"""
from __future__ import annotations

import io
import logging

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from rembg import new_session, remove
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    gaussian_filter,
    generate_binary_structure,
    label as scipy_label,
)

logger = logging.getLogger(__name__)

# Images larger than this get resized before processing to prevent OOM
MAX_DIMENSION = 4096

# Trimap and hole-fill parameters (see ADs in arch doc)
CLAMP_HIGH = 0.5
CLAMP_LOW = 0.04
HOLE_FILL_PAD = 30
HOLE_FILL_CLOSE_ITERS = 2
EDGE_EROSION_ITERS = 0

# Color-based hole detection (Phase 1b) — safety-net when BiRefNet
# classifies an enclosed hole as foreground (topology fill_holes doesn't
# catch those). Only applied with strict size + adjacency + total-area
# safeguards to avoid re-introducing the pre-a84e359 bug where white
# shoes were painted with bg color.
COLOR_HOLE_MAX_DIST = 35            # L1 distance to ref_bg_color
COLOR_HOLE_MIN_SIZE_PX = 20         # smallest component to consider
COLOR_HOLE_MAX_COMPONENT_RATIO = 0.05  # max component = 5% of fg area
COLOR_HOLE_MAX_TOTAL_RATIO = 0.15   # if >15% of fg matches bg color → ABORT
COLOR_HOLE_MIN_SHOE_ADJACENCY = 0.6  # 60% of the ring around component must be shoe


@st.cache_resource(show_spinner=False)
def load_model():
    """Load bria-rmbg (RMBG-2.0) for semantic shoe segmentation.
    CPU provider for subprocess-safe execution on Apple Silicon."""
    return new_session("bria-rmbg", providers=["CPUExecutionProvider"])


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color string to RGB tuple."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (227, 223, 220)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _detect_color_holes(
    binary_fg: np.ndarray,
    original: np.ndarray,
    ref_bg_color: np.ndarray,
) -> np.ndarray:
    """
    Detect enclosed "holes" that BiRefNet incorrectly classified as foreground.
    Happens when the segmenter is visually confident a hole (thong triangle,
    ankle strap interior) looks like shoe material.

    Strategy: find pixels inside binary_fg that are close in color to the
    original background, then confirm they form small ENCLOSED components
    surrounded by shoe on all sides.

    Safety nets (learned from the pre-a84e359 '_refine_alpha_for_holes' bug):
      1. Global abort: if > 15% of fg matches bg color → skip entirely.
         This handles white/cream shoes in white background (case 05).
      2. Per-component size cap: components > 5% of fg are ignored
         (likely shoe surface, not hole).
      3. Per-component min size: tiny noise components (< 50px) ignored.
      4. Adjacency: component must be surrounded ≥ 75% by non-candidate shoe.
      5. Border touch: components touching image border skipped (not a hole).
    """
    struct = generate_binary_structure(2, 2)

    # L1 color distance per pixel (cheap proxy for perceptual distance)
    dist = np.abs(original - ref_bg_color[np.newaxis, np.newaxis, :]).sum(axis=-1)
    candidates = binary_fg & (dist < COLOR_HOLE_MAX_DIST)

    # Opening to remove isolated noise pixels
    candidates = binary_opening(candidates, structure=struct, iterations=1)

    fg_area = int(binary_fg.sum())
    cand_area = int(candidates.sum())
    if fg_area == 0 or cand_area == 0:
        return np.zeros_like(binary_fg)

    # SAFETY 1: global abort for light-shoe-on-light-bg (case 05 pattern)
    if cand_area > fg_area * COLOR_HOLE_MAX_TOTAL_RATIO:
        logger.info(
            "Color hole detection skipped: %d%% of fg matches bg (threshold %d%%)",
            int(cand_area / fg_area * 100),
            int(COLOR_HOLE_MAX_TOTAL_RATIO * 100),
        )
        return np.zeros_like(binary_fg)

    # Label connected components of candidates
    labeled, n_components = scipy_label(candidates, structure=struct)

    max_size = fg_area * COLOR_HOLE_MAX_COMPONENT_RATIO
    confirmed = np.zeros_like(binary_fg)

    h, w = binary_fg.shape
    # Non-candidate shoe = actual shoe surface that should surround any real hole
    shoe_surface = binary_fg & ~candidates

    for i in range(1, n_components + 1):
        comp = labeled == i
        size = int(comp.sum())

        if size < COLOR_HOLE_MIN_SIZE_PX:
            continue
        if size > max_size:
            continue
        # Border touch → not an interior hole
        if (
            comp[0, :].any() or comp[-1, :].any()
            or comp[:, 0].any() or comp[:, -1].any()
        ):
            continue

        # Ring around component: 3px dilation minus component
        dilated = binary_dilation(comp, structure=struct, iterations=3)
        ring = dilated & ~comp
        if ring.sum() == 0:
            continue
        adjacency = (ring & shoe_surface).sum() / ring.sum()
        if adjacency < COLOR_HOLE_MIN_SHOE_ADJACENCY:
            continue

        confirmed |= comp

    return confirmed


def _build_trimap_and_holes(
    alpha: np.ndarray,
    original: np.ndarray = None,
    ref_bg_color: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct a 3-region trimap plus detect enclosed holes via TWO strategies:

      Strategy A (topology, always on): pad + close + binary_fill_holes.
        Catches holes where BiRefNet correctly left a gap in the mask.

      Strategy B (color-based, only if original+ref_bg_color provided):
        Detects enclosed components inside binary_fg that look like ref_bg.
        Catches holes where BiRefNet over-segmented (hole → fg).
        Has 5 safety nets to avoid breaking light shoes on light bg.

    Returns (definite_fg, definite_bg, unknown) — three disjoint boolean
    masks that cover the whole image.
    """
    binary_fg = alpha >= 0.5
    struct = generate_binary_structure(2, 2)

    # --- Strategy A: topology hole fill ---
    padded = np.pad(
        binary_fg, HOLE_FILL_PAD, mode="constant", constant_values=False
    )
    closed = binary_closing(
        padded, structure=struct, iterations=HOLE_FILL_CLOSE_ITERS
    )
    filled = binary_fill_holes(closed)
    holes_padded = filled & ~closed
    hole_mask_topology = holes_padded[
        HOLE_FILL_PAD:-HOLE_FILL_PAD, HOLE_FILL_PAD:-HOLE_FILL_PAD
    ]

    # --- Strategy B: color-based hole fill (only if inputs available) ---
    if original is not None and ref_bg_color is not None:
        hole_mask_color = _detect_color_holes(binary_fg, original, ref_bg_color)
    else:
        hole_mask_color = np.zeros_like(binary_fg)

    hole_mask = hole_mask_topology | hole_mask_color

    # --- Tight clamp ---
    definite_fg_raw = alpha >= CLAMP_HIGH
    # 1-px erosion kills the half-pixel boundary bleed region
    definite_fg = binary_erosion(
        definite_fg_raw, structure=struct, iterations=EDGE_EROSION_ITERS
    )
    # Holes trump definite_fg: even if clamp says shoe, topology/color says hole
    definite_fg = definite_fg & ~hole_mask
    definite_bg = (alpha <= CLAMP_LOW) | hole_mask
    unknown = ~(definite_fg | definite_bg)

    return definite_fg, definite_bg, unknown


def _composite_trimap(
    original: np.ndarray,
    alpha: np.ndarray,
    new_bg: np.ndarray,
    definite_fg: np.ndarray,
    definite_bg: np.ndarray,
    unknown: np.ndarray,
) -> np.ndarray:
    """
    3-region compositing: shoe stays intact, bg+holes get target color,
    unknown band blends via renormalized alpha.
    """
    # Start with original so definite_fg is zero-touch by construction
    result = original.copy()

    # definite_bg: full replace with new_bg (includes topological holes)
    result[definite_bg] = new_bg[definite_bg]

    # unknown: alpha composite with alpha renormalized from [LOW, HIGH] to [0, 1]
    if unknown.any():
        unk_alpha = np.clip(
            (alpha[unknown] - CLAMP_LOW) / (CLAMP_HIGH - CLAMP_LOW), 0.0, 1.0
        )
        unk_alpha_3d = unk_alpha[:, np.newaxis]
        result[unknown] = (
            original[unknown] * unk_alpha_3d
            + new_bg[unknown] * (1.0 - unk_alpha_3d)
        )

    return result


CHROMA_INNER_TOLERANCE = 18
CHROMA_OUTER_TOLERANCE = 40
EDGE_BAND_PX = 2


def process_image(
    image: Image.Image,
    target_color: tuple[int, int, int],
    session=None,
) -> Image.Image:
    """
    Hybrid semantic + chroma-key background replacement.

      1. bria-rmbg semantic mask → shoe vs not-shoe
      2. Erode/dilate by EDGE_BAND_PX to define definite_fg / definite_bg /
         edge_band (4px ring around the mask contour)
      3. alpha = 1 on definite_fg, 0 on definite_bg, chroma-key soft value
         in edge_band (linear ramp between bg-distance thresholds)
      4. Shadow preservation via luminance ratio ONLY on definite_bg
         (never on shoe nor edge → no color shift, no dark halo)
      5. Composite: result = orig * alpha + new_bg * (1 - alpha)
    """
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    original_size = image.size

    w, h = image.size
    if w > MAX_DIMENSION or h > MAX_DIMENSION:
        ratio = min(MAX_DIMENSION / w, MAX_DIMENSION / h)
        image = image.resize(
            (int(w * ratio), int(h * ratio)), Image.LANCZOS
        )
        logger.info("Resized %dx%d → %dx%d", w, h, image.width, image.height)

    arr = np.array(image).astype(np.float64)
    img_h, img_w, _ = arr.shape

    if session is None:
        session = load_model()
    cut = remove(image, session=session)
    mask = np.array(cut.split()[3], dtype=np.uint8) > 127

    struct = generate_binary_structure(2, 2)

    # Detect enclosed holes where rembg classified bg-through-gaps as shoe
    # (e.g. strap openings where white background shows through)
    holes = _detect_color_holes(mask, arr.astype(np.uint8), np.median(
        np.concatenate([
            arr[:20, :20].reshape(-1, 3),
            arr[:20, -20:].reshape(-1, 3),
            arr[-20:, :20].reshape(-1, 3),
            arr[-20:, -20:].reshape(-1, 3),
        ]), axis=0,
    ).astype(np.uint8))
    mask_fixed = mask & ~holes

    definite_fg = binary_erosion(mask_fixed, structure=struct, iterations=EDGE_BAND_PX)
    definite_bg = ~binary_dilation(mask_fixed, structure=struct, iterations=EDGE_BAND_PX)
    edge_band = ~(definite_fg | definite_bg)

    cs = max(20, min(img_h, img_w) // 10)
    corner_pixels = np.concatenate([
        arr[:cs, :cs].reshape(-1, 3),
        arr[:cs, -cs:].reshape(-1, 3),
        arr[-cs:, :cs].reshape(-1, 3),
        arr[-cs:, -cs:].reshape(-1, 3),
    ])
    bg_color = np.median(corner_pixels, axis=0)
    bg_luminance = max(bg_color.mean(), 1.0)

    alpha = definite_fg.astype(np.float64)
    if edge_band.any():
        dist = np.sqrt(((arr - bg_color[None, None, :]) ** 2).sum(axis=-1))
        edge_alpha = np.clip(
            (dist - CHROMA_INNER_TOLERANCE)
            / (CHROMA_OUTER_TOLERANCE - CHROMA_INNER_TOLERANCE),
            0.0,
            1.0,
        )
        alpha[edge_band] = edge_alpha[edge_band]

    target = np.array(target_color, dtype=np.float64)
    new_bg = np.broadcast_to(target[None, None, :], arr.shape).copy()
    if definite_bg.any():
        orig_luminance = arr.mean(axis=2)
        shadow_ratio = np.clip(orig_luminance / bg_luminance, 0.0, 1.0)
        new_bg[definite_bg] = (
            target[None, :] * shadow_ratio[definite_bg][:, None]
        )

    alpha_3 = alpha[..., None]
    result = arr * alpha_3 + new_bg * (1.0 - alpha_3)
    result_img = Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))

    if result_img.size != original_size:
        result_img = result_img.resize(original_size, Image.LANCZOS)

    return result_img


RATIO_PRESETS = {
    "Original": None,
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "16:9": (16, 9),
    "9:16": (9, 16),
    "Custom": None,
}


def compute_canvas_dims(
    img_w: int, img_h: int, ratio: tuple[int, int]
) -> tuple[int, int]:
    base = max(img_w, img_h)
    rw, rh = ratio
    if rw >= rh:
        w = base
        h = round(base * rh / rw)
    else:
        h = base
        w = round(base * rw / rh)
    return min(w, MAX_DIMENSION), min(h, MAX_DIMENSION)


def canvas_resize(
    image: Image.Image,
    width: int,
    height: int,
    bg_color: tuple[int, int, int],
    align_offset: tuple[int, int] | None = None,
) -> Image.Image:
    if image.mode != "RGB":
        image = image.convert("RGB")

    canvas = Image.new("RGB", (width, height), bg_color)

    img_w, img_h = image.size
    if img_w > width or img_h > height:
        ratio = min(width / img_w, height / img_h)
        image = image.resize(
            (int(img_w * ratio), int(img_h * ratio)), Image.LANCZOS
        )
        img_w, img_h = image.size

    if align_offset is not None:
        x, y = align_offset
    else:
        x = (width - img_w) // 2
        y = (height - img_h) // 2

    canvas.paste(image, (x, y))
    return canvas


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

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    if buf.tell() <= target_bytes:
        return buf.getvalue(), 95, image.size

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
            lo = mid + 1
        else:
            hi = mid - 1

    if best_bytes is not None:
        return best_bytes, best_quality, image.size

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

    buf = io.BytesIO()
    current.save(buf, format="JPEG", quality=min_quality)
    return buf.getvalue(), min_quality, current.size
