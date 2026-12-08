"""Dynamic loading of CAD metadata, component masks, contours, and shape descriptors."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


MIN_VISIBLE_PIXELS = 250
MIN_BBOX_SPAN = 10


@dataclass
class ComponentSpec:
    """Metadata and geometry extracted dynamically for one CAD component."""

    stencil_value: int
    name: str
    raw_pixels: int
    visible_pixels: int
    verifiable: bool
    mask: Optional[np.ndarray]  # uint8 binary mask (0/1) at image resolution, or None
    bbox: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    contours: List[np.ndarray]
    solidity: float
    unverifiable_reason: str = ""


def resolve_mask_path(config_dir: str, json_mask_key: str) -> str:
    """Resolve the mask BMP path, falling back cleanly if JSON key differs from disk filename."""
    candidate = os.path.join(config_dir, json_mask_key)
    if os.path.isfile(candidate):
        return candidate

    default_mask = os.path.join(config_dir, "Mask_00_00.bmp")
    if os.path.isfile(default_mask):
        return default_mask

    for fname in sorted(os.listdir(config_dir)):
        if fname.lower().endswith(".bmp"):
            return os.path.join(config_dir, fname)

    raise FileNotFoundError(
        f"No mask BMP found in {config_dir} (JSON referenced '{json_mask_key}')."
    )


def clean_component_mask(
    mask_red: np.ndarray,
    stencil_value: int,
    min_pixels: int = MIN_VISIBLE_PIXELS,
    min_span: int = MIN_BBOX_SPAN,
) -> Tuple[Optional[np.ndarray], int, str]:
    """
    Extract and denoise a component mask from the red channel.

    Uses a 3x3 morphological opening to remove 1-pixel-wide Z-buffer/anti-aliasing
    slivers from occluded internal components, then retains significant connected
    components.
    """
    raw_mask = (mask_red == stencil_value).astype(np.uint8)
    raw_pixels = int(raw_mask.sum())
    if raw_pixels == 0:
        return None, 0, "Zero pixels in CAD segmentation mask (occluded or out of view)"

    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    if int(opened.sum()) < min_pixels:
        return (
            None,
            raw_pixels,
            f"Insufficient visible solid area after 3x3 sliver removal "
            f"(raw={raw_pixels} px, solid={int(opened.sum())} px < {min_pixels} px)",
        )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if num_labels <= 1:
        return None, raw_pixels, "No connected components remained after morphological opening"

    areas = stats[1:, cv2.CC_STAT_AREA]
    area_thresh = max(50, int(0.05 * areas.max()))
    cleaned = np.zeros_like(opened)
    for label_idx, area in enumerate(areas, start=1):
        if area >= area_thresh:
            cleaned[labels == label_idx] = 1

    vis_pixels = int(cleaned.sum())
    if vis_pixels < min_pixels:
        return (
            None,
            raw_pixels,
            f"Visible area too small for reliable inspection ({vis_pixels} px < {min_pixels} px)",
        )

    ys, xs = np.where(cleaned > 0)
    w = int(xs.max() - xs.min() + 1)
    h = int(ys.max() - ys.min() + 1)
    if w < min_span or h < min_span:
        return (
            None,
            raw_pixels,
            f"Component silhouette too thin ({w}x{h} px < {min_span} px minimum span)",
        )

    return cleaned, raw_pixels, ""


def extract_components(
    entries: List[Dict],
    mask_red: np.ndarray,
    min_pixels: Optional[int] = None,
) -> List[ComponentSpec]:
    """Build ComponentSpec entries dynamically from JSON records and a red-channel mask."""
    if min_pixels is None:
        obj_area = int((mask_red > 0).sum())
        min_pixels = max(64, int(0.0001 * obj_area)) if obj_area > 0 else MIN_VISIBLE_PIXELS

    min_span = max(6, int(0.003 * min(mask_red.shape[:2])))
    specs: List[ComponentSpec] = []
    for entry in entries:
        sv = int(entry["StencilValue"])
        name = str(entry["Name"])
        cleaned, raw_px, reason = clean_component_mask(
            mask_red, sv, min_pixels=min_pixels, min_span=min_span
        )

        if cleaned is None:
            specs.append(
                ComponentSpec(
                    stencil_value=sv,
                    name=name,
                    raw_pixels=raw_px,
                    visible_pixels=0,
                    verifiable=False,
                    mask=None,
                    bbox=None,
                    contours=[],
                    solidity=0.0,
                    unverifiable_reason=reason,
                )
            )
            continue

        ys, xs = np.where(cleaned > 0)
        x0, y0 = int(xs.min()), int(ys.min())
        w = int(xs.max() - x0 + 1)
        h = int(ys.max() - y0 + 1)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        solidity = 1.0
        if contours:
            all_pts = np.vstack(contours)
            hull = cv2.convexHull(all_pts)
            hull_area = float(cv2.contourArea(hull))
            if hull_area > 0:
                solidity = float(cleaned.sum()) / hull_area

        specs.append(
            ComponentSpec(
                stencil_value=sv,
                name=name,
                raw_pixels=raw_px,
                visible_pixels=int(cleaned.sum()),
                verifiable=True,
                mask=cleaned,
                bbox=(x0, y0, w, h),
                contours=list(contours),
                solidity=solidity,
            )
        )
    return specs


def load_configuration(config_dir: str) -> Dict:
    """Load CAD render, reference photo, test photos, mask, and component metadata."""
    json_path = os.path.join(config_dir, "0000.json")
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    json_mask_key = next(iter(meta.keys()))
    entries = meta[json_mask_key]
    mask_path = resolve_mask_path(config_dir, json_mask_key)

    fg_path = os.path.join(config_dir, "FG_00.png")
    bg_path = os.path.join(config_dir, "BG_00.png")

    fg_img = cv2.imread(fg_path, cv2.IMREAD_COLOR)
    bg_img = cv2.imread(bg_path, cv2.IMREAD_COLOR)
    mask_bgr = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if fg_img is None or bg_img is None or mask_bgr is None:
        raise IOError(f"Failed to load FG/BG/Mask images in {config_dir}")

    # OpenCV reads BGR; component IDs are encoded in channel 2 (red channel).
    mask_red = mask_bgr[:, :, 2] if mask_bgr.ndim == 3 else mask_bgr

    test_images: List[Tuple[str, np.ndarray]] = []
    for fname in sorted(os.listdir(config_dir)):
        if fname.startswith("BG_00_TestImage") and fname.lower().endswith(".png"):
            img = cv2.imread(os.path.join(config_dir, fname), cv2.IMREAD_COLOR)
            if img is not None:
                test_images.append((fname, img))

    return {
        "config_dir": config_dir,
        "json_mask_key": json_mask_key,
        "mask_filename": os.path.basename(mask_path),
        "mask_filename_mismatch": json_mask_key != os.path.basename(mask_path),
        "entries": entries,
        "fg_img": fg_img,
        "bg_img": bg_img,
        "mask_red": mask_red,
        "test_images": test_images,
    }
