"""Image registration utilities for CAD-to-real and test-to-reference alignment."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def _clean_mask_boundaries(mask_red: np.ndarray) -> np.ndarray:
    """Extract clean geometric boundary edges from valid stencil regions."""
    obj_area = int((mask_red > 0).sum())
    min_area = max(64, int(0.0001 * obj_area)) if obj_area > 0 else 250
    edges = np.zeros_like(mask_red, dtype=np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    for sv in np.unique(mask_red):
        if sv == 0:
            continue
        opened = cv2.morphologyEx((mask_red == sv).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        if int(opened.sum()) < min_area:
            continue
        bnd = cv2.dilate(opened, kernel) - cv2.erode(opened, kernel)
        edges |= bnd * 255
    return edges


def _eval_soft_chamfer(
    pts_xy: np.ndarray,
    dist_bg: np.ndarray,
    warp_2x3: np.ndarray,
    decay_px: float = 8.0,
) -> Tuple[float, float]:
    """Compute smooth exponential Chamfer score and median edge distance (px)."""
    if len(pts_xy) == 0:
        return 0.0, 0.0
    transformed = (warp_2x3[:, :2] @ pts_xy.T).T + warp_2x3[:, 2]
    px = np.round(transformed[:, 0]).astype(int)
    py = np.round(transformed[:, 1]).astype(int)
    h, w = dist_bg.shape
    valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if not np.any(valid):
        return 0.0, float("inf")
    d = dist_bg[py[valid], px[valid]]
    return float(np.exp(-d / decay_px).mean()), float(np.median(d))


def align_cad_to_real(
    fg_img: np.ndarray,
    bg_img: np.ndarray,
    mask_red: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Refine global CAD-to-real alignment using boundary-based ECC registration.

    Uses clean stencil boundaries (immune to CAD surface texture noise) and
    CLAHE-normalized Canny edges on the real photo, selecting the rigid transform
    that achieves the highest smooth Chamfer boundary alignment.
    """
    cad_bnd = _clean_mask_boundaries(mask_red).astype(np.float32)

    bg_gray = cv2.cvtColor(bg_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    bg_eq = clahe.apply(bg_gray)
    bg_edges = cv2.Canny(cv2.GaussianBlur(bg_eq, (5, 5), 0), 35, 110)

    roi = cv2.dilate((mask_red > 0).astype(np.uint8), np.ones((81, 81), np.uint8))
    scale = 0.25
    cad_small = cv2.resize(cv2.GaussianBlur(cad_bnd, (21, 21), 5), None, fx=scale, fy=scale)
    bg_small = cv2.resize(
        cv2.GaussianBlur(bg_edges.astype(np.float32), (21, 21), 5), None, fx=scale, fy=scale
    )
    roi_small = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    dist_bg = cv2.distanceTransform(255 - bg_edges, cv2.DIST_L2, 3)
    ys, xs = np.where(cad_bnd > 0)
    pts_xy = (
        np.stack([xs, ys], axis=1).astype(np.float32)[::4]
        if len(xs) > 0
        else np.empty((0, 2), np.float32)
    )

    best_warp = np.eye(2, 3, dtype=np.float32)
    identity_score, identity_med = _eval_soft_chamfer(pts_xy, dist_bg, best_warp)
    best_score, best_med = identity_score, identity_med
    chosen_mode = "Identity"

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
    for mode_name, mode in [
        ("Translation", cv2.MOTION_TRANSLATION),
        ("Euclidean", cv2.MOTION_EUCLIDEAN),
    ]:
        cand = np.eye(2, 3, dtype=np.float32)
        try:
            _, cand = cv2.findTransformECC(
                cad_small, bg_small, cand, mode, criteria, inputMask=roi_small
            )
            cand_full = cand.copy()
            cand_full[0, 2] /= scale
            cand_full[1, 2] /= scale
            score, med_d = _eval_soft_chamfer(pts_xy, dist_bg, cand_full)
            if score > best_score + 0.005:
                best_score, best_med = score, med_d
                best_warp = cand_full
                chosen_mode = mode_name
        except cv2.error:
            continue

    h, w = bg_img.shape[:2]
    if chosen_mode == "Identity":
        fg_aligned = fg_img.copy()
        mask_aligned = mask_red.copy()
    else:
        fg_aligned = cv2.warpAffine(
            fg_img, best_warp, (w, h), flags=cv2.INTER_LINEAR
        )
        mask_aligned = cv2.warpAffine(
            mask_red, best_warp, (w, h), flags=cv2.INTER_NEAREST
        )

    reg_info = {
        "mode": chosen_mode,
        "soft_chamfer_before": round(identity_score, 4),
        "soft_chamfer_after": round(best_score, 4),
        "median_edge_dist_before_px": round(identity_med, 2),
        "median_edge_dist_after_px": round(best_med, 2),
        "tx_px": round(float(best_warp[0, 2]), 2),
        "ty_px": round(float(best_warp[1, 2]), 2),
        "warp_matrix": np.round(best_warp, 5).tolist(),
    }
    return fg_aligned, mask_aligned, reg_info


def align_test_to_reference(
    ref_img: np.ndarray,
    test_img: np.ndarray,
    object_mask: np.ndarray,
) -> Tuple[np.ndarray, Dict]:
    """
    Check and refine global rigid alignment between a test photograph and BG_00 reference.

    Skips warping if >85% of object pixels already agree within 2 intensity levels.
    """
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)

    obj = object_mask > 0
    if np.any(obj):
        unchanged_frac = float(
            (np.abs(ref_gray[obj].astype(np.int16) - test_gray[obj].astype(np.int16)) <= 2).mean()
        )
        if unchanged_frac > 0.85:
            return test_img.copy(), {"mode": "Identity", "tx_px": 0.0, "ty_px": 0.0}

    scale = 0.25
    ref_s = cv2.resize(ref_gray, None, fx=scale, fy=scale).astype(np.float32)
    test_s = cv2.resize(test_gray, None, fx=scale, fy=scale).astype(np.float32)
    roi_s = cv2.resize(
        obj.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
    )

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)
    try:
        _, warp = cv2.findTransformECC(
            ref_s, test_s, warp, cv2.MOTION_EUCLIDEAN, criteria, inputMask=roi_s
        )
        warp[0, 2] /= scale
        warp[1, 2] /= scale
        if abs(warp[0, 2]) < 1.0 and abs(warp[1, 2]) < 1.0:
            return test_img.copy(), {"mode": "Identity", "tx_px": 0.0, "ty_px": 0.0}
        h, w = ref_img.shape[:2]
        aligned = cv2.warpAffine(test_img, warp, (w, h), flags=cv2.INTER_LINEAR)
        return aligned, {
            "mode": "Euclidean",
            "tx_px": round(float(warp[0, 2]), 2),
            "ty_px": round(float(warp[1, 2]), 2),
        }
    except cv2.error:
        return test_img.copy(), {"mode": "Identity", "tx_px": 0.0, "ty_px": 0.0}
