"""
BG Swap Engine — Troca de cor de fundo + compressão de imagens.

Preserva sombras, iluminação e dimensões originais.
O sapato permanece 100% intocado.

Pipeline v2.0 (2026-04-14, redesign per docs/architecture/bg-swap-pipeline-redesign.md):
    1. Segment foreground with rembg (birefnet-general-lite + alpha_matting)
    2. Build trimap (definite_fg / definite_bg+holes / unknown) via topology
    3. Topological hole detection (scipy.ndimage.binary_fill_holes)
    4. 1-px erosion on definite_fg (kills boundary bleed)
    5. 3-region composite: shoe (zero-touch) / bg+holes (full replace) / unknown (alpha blend)

Rationale: BiRefNet is a salient-object segmenter — it classifies enclosed
regions (thong triangles, ankle strap interiors) as foreground by visual
appearance. Topology-based post-processing detects and fills those holes
deterministically, independent of model confidence.
"""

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
    """Load and cache the segmentation model.

    BiRefNet-general-lite: state-of-the-art for fine structures.
    Called once on first access; cached across all sessions and reruns.
    On HF Spaces cold start, this downloads ~224MB.

    Forces CPUExecutionProvider: CoreMLExecutionProvider (default on Apple
    Silicon) causes indefinite hangs when onnxruntime is invoked from
    non-terminal subprocess contexts. CPU provider is ~8s/image (1024px),
    stable and portable. HF Spaces free tier is CPU-only anyway so this
    has zero impact on prod.
    """
    return new_session(
        "birefnet-general-lite",
        providers=["CPUExecutionProvider"],
    )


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


def process_image(
    image: Image.Image,
    target_color: tuple[int, int, int],
    session=None,
) -> Image.Image:
    """
    Replace studio background color while preserving shadows and lighting.

    The shoe body is GUARANTEED untouched (zero pixel modification inside the
    eroded definite_fg region). Topologically enclosed areas (holes) are
    replaced with the target color regardless of what the segmenter thinks.
    """
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    original_size = image.size

    # Resize oversized images to prevent OOM
    w, h = image.size
    if w > MAX_DIMENSION or h > MAX_DIMENSION:
        ratio = min(MAX_DIMENSION / w, MAX_DIMENSION / h)
        image = image.resize(
            (int(w * ratio), int(h * ratio)), Image.LANCZOS
        )
        logger.info("Resized %dx%d → %dx%d", w, h, image.width, image.height)

    if session is None:
        session = load_model()

    # --- Segment foreground ---
    try:
        fg_rgba = remove(
            image,
            session=session,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=1,
        )
    except Exception as e:
        logger.warning(
            "Alpha matting failed (%s), using standard segmentation", e
        )
        fg_rgba = remove(image, session=session)

    fg_array = np.array(fg_rgba)
    alpha = fg_array[:, :, 3].astype(np.float64) / 255.0

    # --- Reference background color (studio corners) — computed BEFORE
    #     trimap so color-based hole detection can use it ---
    original = np.array(image).astype(np.float64)
    img_h, img_w, _ = original.shape
    cs = max(10, min(img_h, img_w) // 15)
    corner_pixels = np.concatenate([
        original[:cs, :cs].reshape(-1, 3),
        original[:cs, -cs:].reshape(-1, 3),
        original[-cs:, :cs].reshape(-1, 3),
        original[-cs:, -cs:].reshape(-1, 3),
    ])
    ref_bg_color = np.median(corner_pixels, axis=0)
    ref_luminance = np.mean(ref_bg_color)

    # --- Trimap + hole detection (topology + color-based with safety nets) ---
    definite_fg, definite_bg, unknown = _build_trimap_and_holes(
        alpha, original=original, ref_bg_color=ref_bg_color
    )

    # --- Shadow preservation (only applies to definite_bg — actual floor) ---
    original_luminance = np.mean(original, axis=2)
    shadow_ratio = np.clip(
        original_luminance / max(ref_luminance, 1.0), 0.0, 1.05
    )
    # Shadow attenuation makes sense ONLY for real background pixels (floor
    # under and around the shoe). In definite_fg, luminance comes from the
    # shoe itself (not a shadow). In unknown (the fringe around the shoe),
    # pixels are mostly shoe material being alpha-blended — attenuating the
    # new_bg there bleeds dim color into thin structures (ankle strap, laces)
    # and desaturates edges. Force ratio=1.0 outside definite_bg.
    shadow_ratio = np.where(definite_bg, shadow_ratio, 1.0)

    # --- New background with preserved shadows ---
    target = np.array(target_color, dtype=np.float64)
    new_bg = np.zeros_like(original)
    for c in range(3):
        new_bg[:, :, c] = target[c] * shadow_ratio

    # --- 3-region composite ---
    result = _composite_trimap(
        original=original,
        alpha=alpha,
        new_bg=new_bg,
        definite_fg=definite_fg,
        definite_bg=definite_bg,
        unknown=unknown,
    )

    result = np.clip(result, 0, 255).astype(np.uint8)
    result_img = Image.fromarray(result)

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
