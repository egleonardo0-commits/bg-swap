"""
BG Swap — Golden Set runner.

Usage:
    python tests/golden-set/run_case.py --output-name baseline-a84e359
    python tests/golden-set/run_case.py --output-name v2-redesign
    python tests/golden-set/run_case.py --case 03-dark-shoe-regression

Generates: tests/golden-set/results/{output-name}/{case-id}/output.jpg
           tests/golden-set/results/{output-name}/report.yaml
"""

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from engine import compress_image, hex_to_rgb, load_model, process_image  # noqa: E402


METRICS_VERSION = "1.0"


def compute_metrics(input_img: Image.Image, output_img: Image.Image,
                    target_rgb: tuple, session) -> dict:
    """
    Compute M1-M4 metrics. M5 (file size) computed separately on the saved bytes.

    Uses a fresh BiRefNet pass on the INPUT to generate a reference mask for
    region-based metrics (this is independent of what engine.process_image did
    internally, so new vs old pipelines are compared fairly).
    """
    from rembg import remove

    inp = np.array(input_img.convert("RGB")).astype(np.float64)
    out = np.array(output_img.convert("RGB")).astype(np.float64)

    if inp.shape != out.shape:
        return {"error": f"shape mismatch inp={inp.shape} out={out.shape}"}

    # Reference mask via rembg (independent of engine)
    mask_rgba = np.array(remove(input_img.convert("RGB"), session=session))
    alpha = mask_rgba[:, :, 3].astype(np.float64) / 255.0

    # --- M1: Shoe Body Preservation ---
    # Very confident foreground (core of shoe), eroded 5px to avoid boundary.
    # Tolerance is 10 L1 units per pixel to account for JPEG q=95 noise
    # (~1-3 units per channel round-trip on smooth surfaces).
    fg_mask = alpha >= 0.9
    fg_core = binary_erosion(fg_mask, iterations=5)
    m1 = None
    if fg_core.sum() > 100:
        diff_l1 = np.abs(inp - out).sum(axis=2)
        m1 = float((diff_l1[fg_core] <= 10).sum() / fg_core.sum())

    # --- M2: Background Coverage ---
    # Definite background pixels should end up near target_color (* shadow_ratio)
    bg_mask = alpha <= 0.1
    target = np.array(target_rgb, dtype=np.float64)
    m2 = None
    if bg_mask.sum() > 100:
        # Allow tolerance for shadow_ratio (target darkens up to 50%)
        # Measure: per-pixel L1 distance from nearest shadowed target
        out_bg = out[bg_mask]
        # Compute luminance ratio vs target luminance
        target_lum = target.mean()
        diff_to_target_full = np.abs(out_bg - target).sum(axis=1)
        # Shadowed target variants: 50%, 70%, 85%, 100%
        shadowed_targets = np.array([
            target * r for r in [0.5, 0.7, 0.85, 1.0]
        ])
        min_diff = np.min([
            np.abs(out_bg - st).sum(axis=1) for st in shadowed_targets
        ], axis=0)
        # "Covered" = L1 distance within 60 (roughly 20 per channel)
        m2 = float((min_diff <= 60).sum() / bg_mask.sum())

    # --- M3: Boundary Cleanness ---
    # Band 3px around the shoe boundary
    boundary = fg_mask & ~binary_erosion(fg_mask, iterations=3)
    m3 = None
    if boundary.sum() > 100:
        # In boundary band: output should be smooth transition from shoe color to bg.
        # Halo = pixel way off from both shoe core color and target bg.
        # Simple proxy: variance of output in boundary should be moderate (not huge).
        # Use: L1 diff from input should be moderate (<80 = clean transition)
        diff_l1 = np.abs(inp - out).sum(axis=2)
        m3 = float((diff_l1[boundary] <= 80).sum() / boundary.sum())

    # --- M4: Thin Structure Preservation (proxy via foreground area ratio) ---
    # Without skimage skeleton, use fg_mask pixel count as proxy
    # Compare with a fresh rembg pass on the OUTPUT (post-composite)
    out_mask_rgba = np.array(remove(output_img.convert("RGB"), session=session))
    out_alpha = out_mask_rgba[:, :, 3].astype(np.float64) / 255.0
    out_fg_mask = out_alpha >= 0.9
    if fg_mask.sum() > 0:
        m4 = float(out_fg_mask.sum() / fg_mask.sum())
    else:
        m4 = None

    # --- M6: Suspected hole fill (heuristic) ---
    # Find pixels that look like ORIGINAL background but got classified as fg
    # (alpha in uncertain-to-confident range 0.5-0.95). These are likely hole
    # interiors leaking the old white bg. Check if they got replaced in output.
    corner_cs = max(10, min(inp.shape[0], inp.shape[1]) // 15)
    corners = np.concatenate([
        inp[:corner_cs, :corner_cs].reshape(-1, 3),
        inp[:corner_cs, -corner_cs:].reshape(-1, 3),
        inp[-corner_cs:, :corner_cs].reshape(-1, 3),
        inp[-corner_cs:, -corner_cs:].reshape(-1, 3),
    ])
    ref_bg = np.median(corners, axis=0)
    # Distance to ref_bg color
    dist_to_bg = np.abs(inp - ref_bg).sum(axis=2)
    # Suspected hole: classified as fg by rembg BUT looks like original bg in color
    # (broad alpha range — holes can have alpha 0.5-0.99)
    suspected_hole = (alpha >= 0.5) & (dist_to_bg < 40)
    m6 = None
    n_holes = int(suspected_hole.sum())
    if n_holes > 100:
        target = np.array(target_rgb, dtype=np.float64)
        out_hole = out[suspected_hole]
        # Covered if close to some shadowed target variant
        shadowed = np.array([target * r for r in [0.5, 0.7, 0.85, 1.0]])
        min_d = np.min([np.abs(out_hole - st).sum(axis=1) for st in shadowed], axis=0)
        m6 = float((min_d <= 60).sum() / n_holes)

    return {
        "M1_shoe_preservation": round(m1, 4) if m1 is not None else None,
        "M2_bg_coverage": round(m2, 4) if m2 is not None else None,
        "M3_boundary_cleanness": round(m3, 4) if m3 is not None else None,
        "M4_fg_area_ratio": round(m4, 4) if m4 is not None else None,
        "M6_hole_fill_heuristic": round(m6, 4) if m6 is not None else None,
        "M6_hole_pixels": n_holes,
    }


def process_case(case: dict, gs_dir: Path, outputs_dir: Path,
                 engine_session) -> dict:
    case_id = case["id"]
    input_rel = case.get("input")

    if not input_rel:
        return {"case": case_id, "status": "SKIP_NO_INPUT",
                "reason": "manifest has no input path (manual-review-only case)"}

    input_path = gs_dir / input_rel
    if not input_path.exists():
        return {"case": case_id, "status": "SKIP_INPUT_MISSING",
                "path": str(input_path)}

    target_hex = case.get("target_color", "#E3DFDC")
    target_color = hex_to_rgb(target_hex)

    try:
        start = time.time()
        img = Image.open(input_path)
        result = process_image(img, target_color, session=engine_session)
        elapsed = time.time() - start

        # Save output
        case_out_dir = outputs_dir / case_id
        case_out_dir.mkdir(parents=True, exist_ok=True)
        out_path = case_out_dir / "output.jpg"
        # Use engine's compress function for realistic M5
        result_bytes, quality, _ = compress_image(result, target_kb=2480)
        out_path.write_bytes(result_bytes)

        # Compute metrics (uses a fresh rembg session — create separate one)
        input_clean = Image.open(input_path).convert("RGB")
        result_clean = Image.open(io.BytesIO(result_bytes)).convert("RGB")
        metrics = compute_metrics(
            input_clean, result_clean, target_color, engine_session
        )
        metrics["M5_output_kb"] = round(len(result_bytes) / 1024, 1)
        metrics["jpeg_quality"] = quality

        return {
            "case": case_id,
            "status": "OK",
            "output_path": str(out_path.relative_to(outputs_dir.parent.parent)),
            "runtime_s": round(elapsed, 2),
            "target_color": target_hex,
            "metrics": metrics,
        }
    except Exception as e:
        import traceback
        return {
            "case": case_id,
            "status": "ERROR",
            "error": str(e),
            "trace": traceback.format_exc().splitlines()[-5:],
        }


def verdict_for_case(case: dict, result: dict) -> str:
    """
    Return PASS / CONCERNS / FAIL for a single case based on criteria.

    Thresholds calibrated against the a84e359 baseline (user-validated as
    "not breaking the shoe"):
      - M1 range on baseline: 0.83 - 0.98 under JPEG q=95 + alpha_matting
      - M2 range on baseline: 0.97 - 1.00
      - M3 range on baseline: 0.97 - 0.99
      - M6 range on baseline: 0.55 (critical bug) - 0.95

    New thresholds require at least matching baseline floor and show
    improvement on M3 / M6 where the pipeline redesign should help.
    """
    if result["status"] != "OK":
        return "N/A"
    m = result["metrics"]

    # M5 hard cap (output size rule, always)
    if m["M5_output_kb"] > 2480:
        return "FAIL"

    fails = []
    # M1: shoe preservation floor. 0.80 allows the hardest case (05 cream
    # sneaker on white bg) while still catching clear regressions.
    if m["M1_shoe_preservation"] is not None and m["M1_shoe_preservation"] < 0.80:
        fails.append(f"M1={m['M1_shoe_preservation']}<0.80")
    # M2: background coverage
    if m["M2_bg_coverage"] is not None and m["M2_bg_coverage"] < 0.95:
        fails.append(f"M2={m['M2_bg_coverage']}<0.95")
    # M3: boundary cleanness (new pipeline should hit 0.99+ easily)
    if m["M3_boundary_cleanness"] is not None and m["M3_boundary_cleanness"] < 0.99:
        fails.append(f"M3={m['M3_boundary_cleanness']}<0.99")
    # M4: fg area ratio (sanity)
    if m["M4_fg_area_ratio"] is not None:
        if m["M4_fg_area_ratio"] < 0.85 or m["M4_fg_area_ratio"] > 1.15:
            fails.append(f"M4={m['M4_fg_area_ratio']}∉[0.85,1.15]")
    # M6: hole fill coverage — only gates cases categorized as hole_filling.
    # For shoe_preservation or boundary_bleed cases the heuristic can false-
    # positive on legit shoe pixels close to bg color, so it's informational.
    m6 = m.get("M6_hole_fill_heuristic")
    if (
        m6 is not None
        and m6 < 0.80
        and case.get("category") == "hole_filling"
    ):
        fails.append(f"M6={m6}<0.80")

    if not fails:
        return "PASS"
    if case.get("blocking"):
        return "FAIL"
    return "CONCERNS"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-name", default="run",
                        help="Directory name under results/")
    parser.add_argument("--case", help="Run single case by ID")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    manifest_path = here / "manifest.yaml"
    with open(manifest_path) as f:
        manifest = yaml.safe_load(f)

    outputs_dir = here / "results" / args.output_name
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading rembg model (birefnet-general-lite)...")
    session = load_model()
    print(f"Model loaded. Starting run: {args.output_name}")

    results = []
    for case in manifest["cases"]:
        if args.case and case["id"] != args.case:
            continue

        print(f"\n[{case['id']}] severity={case.get('severity')} "
              f"cat={case.get('category')}")

        r = process_case(case, here, outputs_dir, session)
        r["verdict"] = verdict_for_case(case, r)
        results.append(r)

        if r["status"] == "OK":
            m = r["metrics"]
            print(f"  runtime {r['runtime_s']}s | verdict {r['verdict']}")
            print(f"  M1={m['M1_shoe_preservation']} M2={m['M2_bg_coverage']} "
                  f"M3={m['M3_boundary_cleanness']} M4={m['M4_fg_area_ratio']} "
                  f"M5={m['M5_output_kb']}KB M6={m.get('M6_hole_fill_heuristic')} "
                  f"(n={m.get('M6_hole_pixels')})")
        else:
            print(f"  {r['status']}: {r.get('reason') or r.get('error', '')}")

    # Summary
    total = len(results)
    passed = len([r for r in results if r.get("verdict") == "PASS"])
    failed = len([r for r in results if r.get("verdict") == "FAIL"])
    concerns = len([r for r in results if r.get("verdict") == "CONCERNS"])
    skipped = len([r for r in results if r["status"].startswith("SKIP")])
    errors = len([r for r in results if r["status"] == "ERROR"])

    report = {
        "version": METRICS_VERSION,
        "output_name": args.output_name,
        "total_cases": total,
        "pass": passed,
        "fail": failed,
        "concerns": concerns,
        "skip": skipped,
        "error": errors,
        "results": results,
    }

    report_path = outputs_dir / "report.yaml"
    with open(report_path, "w") as f:
        yaml.dump(report, f, sort_keys=False, default_flow_style=False)

    print(f"\n{'=' * 60}")
    print(f"Report: {report_path}")
    print(f"PASS={passed}  FAIL={failed}  CONCERNS={concerns}  "
          f"SKIP={skipped}  ERROR={errors}")


if __name__ == "__main__":
    main()
