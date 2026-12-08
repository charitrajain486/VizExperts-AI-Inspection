"""CLI entrypoint for VizExperts CAD-to-real visual component inspection."""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from inspection import (
    align_cad_to_real,
    align_test_to_reference,
    build_review_dashboard,
    export_results,
    inspect_cad_to_real,
    inspect_reference_based,
    load_configuration,
    render_annotated_outputs,
)
from inspection.loader import extract_components


def run_configuration(config_dir: str, out_root: str, label: str) -> List[Dict]:
    """Run visual inspection across all real photographs in a dataset configuration."""
    cfg = load_configuration(config_dir)
    out_dir = os.path.join(out_root, label)
    os.makedirs(out_dir, exist_ok=True)

    if cfg["mask_filename_mismatch"]:
        print(
            f"[{label}] Note: JSON references '{cfg['json_mask_key']}', "
            f"resolved actual mask '{cfg['mask_filename']}'."
        )

    # 1. Refine CAD-to-real alignment against BG_00.png
    fg_aligned, mask_aligned, cad_reg_info = align_cad_to_real(
        cfg["fg_img"], cfg["bg_img"], cfg["mask_red"]
    )
    specs_cad = extract_components(cfg["entries"], mask_aligned)

    # 2. Evaluate BG_00.png using CAD-to-real structural comparison
    bg_results = inspect_cad_to_real(specs_cad, cfg["bg_img"], fg_img=fg_aligned)
    bg_stem = f"{label}_BG_00"
    render_annotated_outputs(
        out_dir, bg_stem, fg_aligned, cfg["bg_img"], specs_cad, bg_results, mask_aligned
    )
    export_results(out_dir, bg_stem, "cad_to_real", cad_reg_info, bg_results)

    run_summaries: List[Dict] = [
        _build_summary_row(label, "BG_00.png", "cad_to_real", cad_reg_info, bg_results)
    ]

    # Propagate geometry/clutter unverifiable flags from baseline CAD-to-real check
    pre_unverifiable = {
        r.stencil_value: r.reason for r in bg_results if r.status == "UNVERIFIABLE"
    }

    # 3. For configurations with additional test photographs (Config 1), run reference-based
    # change detection against BG_00.png using the CAD-aligned mask.
    if cfg["test_images"]:
        specs_ref = extract_components(cfg["entries"], mask_aligned)
        obj_mask = (mask_aligned > 0).astype("uint8")
        for fname, test_img in cfg["test_images"]:
            aligned_test, test_reg_info = align_test_to_reference(
                cfg["bg_img"], test_img, obj_mask
            )
            test_results = inspect_reference_based(
                specs_ref, cfg["bg_img"], aligned_test, pre_unverifiable=pre_unverifiable
            )
            stem = f"{label}_{os.path.splitext(fname)[0]}"
            render_annotated_outputs(
                out_dir, stem, fg_aligned, aligned_test, specs_ref, test_results, mask_aligned
            )
            export_results(out_dir, stem, "reference_based", test_reg_info, test_results)
            run_summaries.append(
                _build_summary_row(label, fname, "reference_based", test_reg_info, test_results)
            )

    return run_summaries


def _build_summary_row(
    label: str, image_name: str, mode: str, reg_info: Dict, results: List
) -> Dict:
    present = [r.name for r in results if r.status == "PRESENT"]
    absent = [r.name for r in results if r.status == "ABSENT"]
    unver = [r.name for r in results if r.status == "UNVERIFIABLE"]
    return {
        "configuration": label,
        "image": image_name,
        "mode": mode,
        "registration": reg_info,
        "counts": {
            "present": len(present),
            "absent": len(absent),
            "unverifiable": len(unver),
        },
        "absent_components": absent,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated CAD-to-real component presence visual inspection."
    )
    parser.add_argument(
        "--dataset-root",
        default="AI_sample_CAD",
        help="Path to the AI_sample_CAD dataset directory (default: AI_sample_CAD).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where annotated images and CSV/JSON reports are saved.",
    )
    args = parser.parse_args()

    all_summaries: List[Dict] = []
    # Configuration 1 (root of AI_sample_CAD)
    all_summaries.extend(run_configuration(args.dataset_root, args.output_dir, "config1"))

    # Additional nested configurations (e.g., TestCase2)
    for entry in sorted(os.listdir(args.dataset_root)):
        sub = os.path.join(args.dataset_root, entry)
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "0000.json")):
            all_summaries.extend(run_configuration(sub, args.output_dir, entry))

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)

    dashboard_path = build_review_dashboard(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        out_html="review.html",
    )

    print("\n=== Inspection Summary ===")
    for row in all_summaries:
        c = row["counts"]
        print(
            f"{row['configuration']:10s} | {row['image']:22s} | {row['mode']:15s} | "
            f"PRESENT={c['present']:2d}, ABSENT={c['absent']:2d}, UNVERIFIABLE={c['unverifiable']:2d} | "
            f"absent={row['absent_components']}"
        )
    print(f"\nReview dashboard generated: {dashboard_path}")


if __name__ == "__main__":
    main()
