"""CSV and JSON result exporters."""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, List

from .detectors import STATUS_ABSENT, STATUS_PRESENT, STATUS_UNVERIFIABLE, InspectionResult


def export_results(
    out_dir: str,
    stem: str,
    mode: str,
    registration_info: Dict,
    results: List[InspectionResult],
) -> Dict[str, str]:
    """Write per-component inspection results to CSV and JSON files."""
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{stem}_results.csv")
    json_path = os.path.join(out_dir, f"{stem}_results.json")

    fieldnames = [
        "stencil_value",
        "name",
        "status",
        "score",
        "visible_pixels",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "metrics_json",
        "decision_reason",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            bx, by, bw, bh = r.bbox if r.bbox is not None else ("", "", "", "")
            writer.writerow(
                {
                    "stencil_value": r.stencil_value,
                    "name": r.name,
                    "status": r.status,
                    "score": r.score,
                    "visible_pixels": r.visible_pixels,
                    "bbox_x": bx,
                    "bbox_y": by,
                    "bbox_w": bw,
                    "bbox_h": bh,
                    "metrics_json": json.dumps(r.metrics),
                    "decision_reason": r.reason,
                }
            )

    summary = {
        "total_components": len(results),
        "present": sum(1 for r in results if r.status == STATUS_PRESENT),
        "absent": sum(1 for r in results if r.status == STATUS_ABSENT),
        "unverifiable": sum(1 for r in results if r.status == STATUS_UNVERIFIABLE),
    }
    payload = {
        "image_stem": stem,
        "inspection_mode": mode,
        "registration": registration_info,
        "summary": summary,
        "components": [
            {
                "stencil_value": r.stencil_value,
                "name": r.name,
                "status": r.status,
                "score": r.score,
                "visible_pixels": r.visible_pixels,
                "bbox": list(r.bbox) if r.bbox is not None else None,
                "metrics": r.metrics,
                "decision_reason": r.reason,
            }
            for r in results
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return {"csv": csv_path, "json": json_path}
