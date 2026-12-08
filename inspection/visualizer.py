"""Annotated CAD, real-image, and side-by-side visualization rendering."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .detectors import STATUS_ABSENT, STATUS_PRESENT, STATUS_UNVERIFIABLE, InspectionResult
from .loader import ComponentSpec


COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    STATUS_PRESENT: (40, 200, 40),       # Green (BGR)
    STATUS_ABSENT: (40, 40, 235),        # Red (BGR)
    STATUS_UNVERIFIABLE: (160, 160, 160),  # Gray (BGR)
}


def _annotate_single_image(
    base_img: np.ndarray,
    specs_by_sv: Dict[int, ComponentSpec],
    results: List[InspectionResult],
    title: str,
) -> np.ndarray:
    """Overlay translucent status masks, contours, labels, and a summary legend."""
    canvas = base_img.copy()
    overlay = base_img.copy()
    h, w = canvas.shape[:2]

    # Draw largest components first so small fasteners remain clearly visible on top
    ordered = sorted(results, key=lambda r: r.visible_pixels, reverse=True)
    total_obj_area = sum(r.visible_pixels for r in results if r.visible_pixels > 0)
    panel_area_thresh = max(50_000, int(0.05 * total_obj_area))

    for res in ordered:
        spec = specs_by_sv.get(res.stencil_value)
        color = COLOR_MAP[res.status]

        if spec is not None and spec.mask is not None and spec.contours:
            # Subtle tint for large housing/cover panels, stronger tint for localized parts
            if res.visible_pixels < panel_area_thresh:
                overlay[spec.mask > 0] = color
            thickness = 3 if res.visible_pixels >= panel_area_thresh else 4
            cv2.drawContours(canvas, spec.contours, -1, color, thickness)
        elif spec is not None and spec.raw_pixels > 0 and res.status == STATUS_UNVERIFIABLE:
            # Highlight raw unverifiable sliver pixels in gray on CAD view if any exist
            pass

    cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)

    # Re-draw crisp contours & labels after blending
    placed_boxes: List[Tuple[int, int, int, int]] = []
    for res in ordered:
        spec = specs_by_sv.get(res.stencil_value)
        if spec is None or spec.bbox is None or not spec.contours:
            continue
        color = COLOR_MAP[res.status]
        thickness = 3 if res.visible_pixels >= panel_area_thresh else 4
        cv2.drawContours(canvas, spec.contours, -1, color, thickness)

        bx, by, bw, bh = spec.bbox
        short_name = res.name.replace("hex nut style 1 gradeab_iso-7_BRep_1.", "hex_nut_")
        label = f"{short_name} [{res.status[0]}:{res.score:.2f}]"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.55, w / 4200.0)
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 2)

        # Place label near top-left of bbox, nudging vertically to minimize overlaps
        lx = max(8, min(w - tw - 12, bx))
        ly = max(th + 10, by - 8)
        if res.visible_pixels >= panel_area_thresh:
            lx = max(12, bx + 16)
            ly = max(th + 16, by + th + 16)

        for _ in range(12):
            cand_box = (lx - 4, ly - th - 4, lx + tw + 4, ly + baseline + 4)
            overlap = any(
                not (
                    cand_box[2] < pb[0]
                    or cand_box[0] > pb[2]
                    or cand_box[3] < pb[1]
                    or cand_box[1] > pb[3]
                )
                for pb in placed_boxes
            )
            if not overlap:
                break
            ly = min(h - 10, ly + th + 12)

        placed_boxes.append((lx - 4, ly - th - 4, lx + tw + 4, ly + baseline + 4))
        cv2.rectangle(canvas, (lx - 4, ly - th - 4), (lx + tw + 4, ly + baseline + 4), (20, 20, 20), -1)
        cv2.rectangle(canvas, (lx - 4, ly - th - 4), (lx + tw + 4, ly + baseline + 4), color, 2)
        cv2.putText(canvas, label, (lx, ly), font, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

    # Top-left summary HUD
    counts = {
        STATUS_PRESENT: sum(1 for r in results if r.status == STATUS_PRESENT),
        STATUS_ABSENT: sum(1 for r in results if r.status == STATUS_ABSENT),
        STATUS_UNVERIFIABLE: sum(1 for r in results if r.status == STATUS_UNVERIFIABLE),
    }
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.7, w / 3400.0)
    hud_lines = [
        (title, (255, 255, 255)),
        (f"PRESENT: {counts[STATUS_PRESENT]}", COLOR_MAP[STATUS_PRESENT]),
        (f"ABSENT: {counts[STATUS_ABSENT]}", COLOR_MAP[STATUS_ABSENT]),
        (f"UNVERIFIABLE: {counts[STATUS_UNVERIFIABLE]}", COLOR_MAP[STATUS_UNVERIFIABLE]),
    ]
    line_h = int(34 * scale / 0.8)
    box_w = int(680 * scale / 0.8)
    box_h = 18 + line_h * len(hud_lines)
    cv2.rectangle(canvas, (14, 14), (14 + box_w, 14 + box_h), (20, 20, 20), -1)
    cv2.rectangle(canvas, (14, 14), (14 + box_w, 14 + box_h), (220, 220, 220), 2)
    for i, (txt, col) in enumerate(hud_lines):
        cv2.putText(canvas, txt, (26, 14 + line_h * (i + 1) - 4), font, scale, col, 2, cv2.LINE_AA)

    return canvas


def render_annotated_outputs(
    out_dir: str,
    stem: str,
    fg_img: np.ndarray,
    real_img: np.ndarray,
    specs: List[ComponentSpec],
    results: List[InspectionResult],
    mask_red_raw: np.ndarray | None = None,
) -> Dict[str, str]:
    """Save annotated CAD image, annotated real image, and side-by-side comparison."""
    os.makedirs(out_dir, exist_ok=True)
    specs_by_sv = {s.stencil_value: s for s in specs}

    # On CAD view, also lightly tint raw occluded slivers in gray so unverifiable parts are visible
    fg_base = fg_img.copy()
    if mask_red_raw is not None:
        unver_svs = {r.stencil_value for r in results if r.status == STATUS_UNVERIFIABLE}
        if unver_svs:
            sliver_mask = np.isin(mask_red_raw, list(unver_svs))
            fg_base[sliver_mask] = (160, 160, 160)

    cad_ann = _annotate_single_image(fg_base, specs_by_sv, results, f"CAD: {stem}")
    real_ann = _annotate_single_image(real_img, specs_by_sv, results, f"Real: {stem}")

    cad_path = os.path.join(out_dir, f"{stem}_annotated_cad.png")
    real_path = os.path.join(out_dir, f"{stem}_annotated_real.png")
    comp_path = os.path.join(out_dir, f"{stem}_comparison.png")

    cv2.imwrite(cad_path, cad_ann)
    cv2.imwrite(real_path, real_ann)

    # Downscaled side-by-side comparison for quick review
    target_w = 1200
    scale = target_w / cad_ann.shape[1]
    target_h = int(cad_ann.shape[0] * scale)
    comparison = np.hstack([
        cv2.resize(cad_ann, (target_w, target_h)),
        cv2.resize(real_ann, (target_w, target_h)),
    ])
    cv2.imwrite(comp_path, comparison)

    return {
        "annotated_cad": cad_path,
        "annotated_real": real_path,
        "comparison": comp_path,
    }
