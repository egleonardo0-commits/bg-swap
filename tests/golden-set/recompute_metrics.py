"""
Recompute metrics on previously-saved golden set outputs without running
the engine again. Useful when metric thresholds change.

Usage:
    PYTHONUNBUFFERED=1 python tests/golden-set/recompute_metrics.py --run-name baseline-a84e359
"""

import argparse
import sys
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

# Import metric helpers from the runner
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_case import compute_metrics, verdict_for_case  # noqa: E402

from rembg import new_session  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    manifest = yaml.safe_load((here / "manifest.yaml").read_text())
    run_dir = here / "results" / args.run_name

    if not run_dir.exists():
        print(f"ERROR: {run_dir} does not exist")
        sys.exit(1)

    from engine import hex_to_rgb

    print(f"Loading rembg session (CPU provider) for metric passes...", flush=True)
    session = new_session(
        "birefnet-general-lite",
        providers=["CPUExecutionProvider"],
    )
    print("Session loaded. Recomputing metrics.", flush=True)

    results = []
    for case in manifest["cases"]:
        case_id = case["id"]
        input_rel = case.get("input")
        if not input_rel:
            results.append({
                "case": case_id,
                "status": "SKIP_NO_INPUT",
                "verdict": "N/A",
            })
            continue

        input_path = here / input_rel
        output_path = run_dir / case_id / "output.jpg"

        if not input_path.exists() or not output_path.exists():
            results.append({
                "case": case_id,
                "status": "SKIP_MISSING",
                "verdict": "N/A",
            })
            continue

        target_hex = case.get("target_color", "#E3DFDC")
        target_color = hex_to_rgb(target_hex)

        print(f"\n[{case_id}] computing metrics...", flush=True)

        try:
            input_img = Image.open(input_path).convert("RGB")
            output_img = Image.open(output_path).convert("RGB")

            metrics = compute_metrics(input_img, output_img, target_color, session)
            metrics["M5_output_kb"] = round(output_path.stat().st_size / 1024, 1)

            r = {
                "case": case_id,
                "status": "OK",
                "output_path": str(output_path.relative_to(here.parent.parent)),
                "target_color": target_hex,
                "metrics": metrics,
            }
            r["verdict"] = verdict_for_case(case, r)
            results.append(r)

            print(f"  verdict {r['verdict']}", flush=True)
            print(f"  M1={metrics['M1_shoe_preservation']} "
                  f"M2={metrics['M2_bg_coverage']} "
                  f"M3={metrics['M3_boundary_cleanness']} "
                  f"M4={metrics['M4_fg_area_ratio']} "
                  f"M5={metrics['M5_output_kb']}KB "
                  f"M6={metrics.get('M6_hole_fill_heuristic')} "
                  f"(n={metrics.get('M6_hole_pixels')})", flush=True)
        except Exception as e:
            import traceback
            results.append({
                "case": case_id,
                "status": "ERROR",
                "error": str(e),
                "trace": traceback.format_exc().splitlines()[-5:],
                "verdict": "N/A",
            })
            print(f"  ERROR: {e}", flush=True)

    # Summary
    summary = {
        "version": "1.0-recomputed",
        "output_name": args.run_name,
        "pass": len([r for r in results if r.get("verdict") == "PASS"]),
        "fail": len([r for r in results if r.get("verdict") == "FAIL"]),
        "concerns": len([r for r in results if r.get("verdict") == "CONCERNS"]),
        "skip": len([r for r in results if r["status"].startswith("SKIP")]),
        "error": len([r for r in results if r["status"] == "ERROR"]),
        "results": results,
    }

    report_path = run_dir / "report-recomputed.yaml"
    report_path.write_text(yaml.dump(summary, sort_keys=False, default_flow_style=False))

    print(f"\n{'=' * 60}")
    print(f"Report: {report_path}")
    print(f"PASS={summary['pass']}  FAIL={summary['fail']}  "
          f"CONCERNS={summary['concerns']}  SKIP={summary['skip']}  "
          f"ERROR={summary['error']}", flush=True)


if __name__ == "__main__":
    main()
