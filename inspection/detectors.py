"""Component presence/absence detectors for Reference-Based and CAD-to-Real inspection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .loader import ComponentSpec


STATUS_PRESENT = "PRESENT"
STATUS_ABSENT = "ABSENT"
STATUS_UNVERIFIABLE = "UNVERIFIABLE"


@dataclass
class InspectionResult:
    """Per-component classification output with quantitative scores and rationale."""

    stencil_value: int
    name: str
    status: str
    score: float
    visible_pixels: int
    bbox: Tuple[int, int, int, int] | None
    metrics: Dict[str, float] = field(default_factory=dict)
    reason: str = ""


def _object_diagonal(specs: List[ComponentSpec]) -> float:
    """Compute diagonal length (px) of the union of all verifiable CAD components."""
    xs_min, ys_min, xs_max, ys_max = [], [], [], []
    for s in specs:
        if s.verifiable and s.bbox is not None:
            bx, by, bw, bh = s.bbox
            xs_min.append(bx)
            ys_min.append(by)
            xs_max.append(bx + bw)
            ys_max.append(by + bh)
    if not xs_min:
        return 1000.0
    return float(np.hypot(max(xs_max) - min(xs_min), max(ys_max) - min(ys_min)))


def _masked_ncc(arr_a: np.ndarray, arr_b: np.ndarray, mask: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation restricted to mask > 0."""
    idx = mask > 0
    if int(idx.sum()) < 10:
        return 0.0
    a = arr_a[idx].astype(np.float32)
    b = arr_b[idx].astype(np.float32)
    sa = float(a.std())
    sb = float(b.std())
    if sa < 1e-3 or sb < 1e-3:
        return 0.0
    return float(np.mean(((a - a.mean()) / sa) * ((b - b.mean()) / sb)))


def _search_local_rot_trans(
    ref_gray: np.ndarray,
    test_gray: np.ndarray,
    comp_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    pad: int = 40,
    angle_step: int = 15,
) -> Tuple[float, int, int, int]:
    """
    Search a local +/-pad pixel window and 0..360 degree rotations using masked NCC.

    Handles fasteners that are slightly displaced or rotated in test photographs while
    preserving appearance consistency against flat painted-over or scribbled regions.
    """
    x0, y0, w, h = bbox
    x1, y1 = x0 + w, y0 + h
    ref_patch = ref_gray[y0:y1, x0:x1]
    mask_patch = comp_mask[y0:y1, x0:x1]

    sy0 = max(0, y0 - pad)
    sy1 = min(test_gray.shape[0], y1 + pad)
    sx0 = max(0, x0 - pad)
    sx1 = min(test_gray.shape[1], x1 + pad)
    search_patch = test_gray[sy0:sy1, sx0:sx1]

    cx, cy = w / 2.0, h / 2.0
    best_ncc = -1.0
    best_dx, best_dy, best_ang = 0, 0, 0

    for ang in range(0, 360, angle_step):
        rot_mat = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        rot_ref = cv2.warpAffine(ref_patch, rot_mat, (w, h), flags=cv2.INTER_LINEAR)
        rot_mask = cv2.warpAffine(mask_patch, rot_mat, (w, h), flags=cv2.INTER_NEAREST)
        if int(rot_mask.sum()) < 50:
            continue
        res = cv2.matchTemplate(search_patch, rot_ref, cv2.TM_CCOEFF_NORMED, mask=rot_mask)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if np.isfinite(max_val) and max_val > best_ncc:
            best_ncc = float(max_val)
            best_dx = int(max_loc[0] - (x0 - sx0))
            best_dy = int(max_loc[1] - (y0 - sy0))
            best_ang = ang

    return best_ncc, best_dx, best_dy, best_ang


def _is_cluttered_grazing_silhouette(
    spec: ComponentSpec,
    obj_mask: np.ndarray,
    fg_gray: Optional[np.ndarray],
    bg_raw_edges: np.ndarray,
    obj_diag: float,
) -> Tuple[bool, str]:
    """
    Detect tiny grazing silhouette parts whose CAD projection spills onto cluttered
    external background (where 3D parallax makes edge/texture checks unreliable).
    """
    if spec.bbox is None or spec.mask is None:
        return False, ""
    bx, by, bw, bh = spec.bbox
    rel_diag = float(np.hypot(bw, bh)) / obj_diag
    if rel_diag >= 0.15:
        return False, ""

    img_h, img_w = bg_raw_edges.shape
    margin = max(12, int(0.011 * obj_diag))
    x0 = max(0, bx - margin)
    y0 = max(0, by - margin)
    x1 = min(img_w, bx + bw + margin)
    y1 = min(img_h, by + bh + margin)

    ext_bg = obj_mask[y0:y1, x0:x1] == 0
    ext_frac = float(ext_bg.mean())
    if ext_frac < 0.30 or int(ext_bg.sum()) < 50:
        return False, ""

    ext_edge_density = float((bg_raw_edges[y0:y1, x0:x1][ext_bg] > 0).mean())
    fg_lit_frac = 1.0
    if fg_gray is not None:
        fg_vals = fg_gray[by : by + bh, bx : bx + bw][spec.mask[by : by + bh, bx : bx + bw] > 0]
        fg_lit_frac = float((fg_vals > 20).mean()) if len(fg_vals) > 0 else 0.0

    if ext_edge_density >= 0.08 and fg_lit_frac < 0.60:
        return (
            True,
            f"Grazing outer silhouette (rel_diag={rel_diag:.3f}, fg_lit={fg_lit_frac:.2f}) "
            f"adjacent to cluttered external background (edge_density={ext_edge_density:.3f})",
        )
    return False, ""


def inspect_reference_based(
    specs: List[ComponentSpec],
    ref_img: np.ndarray,
    test_img: np.ndarray,
    pre_unverifiable: Optional[Dict[int, str]] = None,
) -> List[InspectionResult]:
    """
    Evaluate component presence by comparing test_img against reference BG_00.png.

    Combines direct masked NCC, mean absolute difference, Sobel gradient retention,
    and (when direct similarity drops on small parts) rotation+translation template search.
    """
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    test_gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    obj_diag = _object_diagonal(specs)
    search_pad = max(15, int(0.015 * obj_diag))

    ref_mag = cv2.magnitude(
        cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    test_mag = cv2.magnitude(
        cv2.Sobel(test_gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(test_gray, cv2.CV_32F, 0, 1, ksize=3),
    )

    results: List[InspectionResult] = []
    for spec in specs:
        if not spec.verifiable or spec.mask is None or spec.bbox is None:
            results.append(
                InspectionResult(
                    stencil_value=spec.stencil_value,
                    name=spec.name,
                    status=STATUS_UNVERIFIABLE,
                    score=0.0,
                    visible_pixels=spec.visible_pixels,
                    bbox=spec.bbox,
                    metrics={"raw_pixels": float(spec.raw_pixels)},
                    reason=spec.unverifiable_reason,
                )
            )
            continue

        if pre_unverifiable and spec.stencil_value in pre_unverifiable:
            results.append(
                InspectionResult(
                    stencil_value=spec.stencil_value,
                    name=spec.name,
                    status=STATUS_UNVERIFIABLE,
                    score=0.0,
                    visible_pixels=spec.visible_pixels,
                    bbox=spec.bbox,
                    metrics={"raw_pixels": float(spec.raw_pixels)},
                    reason=pre_unverifiable[spec.stencil_value],
                )
            )
            continue

        x0, y0, w, h = spec.bbox
        x1, y1 = x0 + w, y0 + h
        m_patch = spec.mask[y0:y1, x0:x1]
        ref_p = ref_gray[y0:y1, x0:x1]
        tst_p = test_gray[y0:y1, x0:x1]

        direct_ncc = _masked_ncc(ref_p, tst_p, m_patch)
        mad = float(np.abs(ref_p[m_patch > 0] - tst_p[m_patch > 0]).mean())
        ref_g = float(ref_mag[y0:y1, x0:x1][m_patch > 0].mean())
        tst_g = float(test_mag[y0:y1, x0:x1][m_patch > 0].mean())
        grad_ratio = tst_g / (ref_g + 1e-6)

        best_ncc = direct_ncc
        dx, dy, ang = 0, 0, 0
        rel_diag = float(np.hypot(w, h)) / obj_diag
        if direct_ncc < 0.85 and rel_diag < 0.30:
            rot_ncc, dx, dy, ang = _search_local_rot_trans(
                ref_gray, test_gray, spec.mask, spec.bbox, pad=search_pad
            )
            if rot_ncc > best_ncc:
                best_ncc = rot_ncc

        metrics = {
            "direct_ncc": round(direct_ncc, 4),
            "best_ncc": round(best_ncc, 4),
            "mad": round(mad, 2),
            "grad_ratio": round(grad_ratio, 4),
            "shift_dx": float(dx),
            "shift_dy": float(dy),
            "rot_deg": float(ang),
        }

        if direct_ncc >= 0.85 or (direct_ncc >= 0.70 and mad <= 10.0):
            status = STATUS_PRESENT
            score = direct_ncc
            reason = (
                f"Consistent with reference BG_00 (direct_ncc={direct_ncc:.3f}, "
                f"mad={mad:.1f}, grad_ratio={grad_ratio:.2f})"
            )
        elif best_ncc >= 0.75 and grad_ratio >= 0.55:
            status = STATUS_PRESENT
            score = best_ncc
            reason = (
                f"Present with local displacement/rotation relative to reference "
                f"(rot_ncc={best_ncc:.3f} at dx={dx:+d}, dy={dy:+d}, rot={ang} deg, "
                f"grad_ratio={grad_ratio:.2f})"
            )
        else:
            status = STATUS_ABSENT
            grad_factor = min(1.0, grad_ratio / 0.50)
            score = max(0.0, best_ncc) * grad_factor
            reason = (
                f"Significant appearance/structural loss vs reference "
                f"(direct_ncc={direct_ncc:.3f}, best_ncc={best_ncc:.3f}, "
                f"mad={mad:.1f}, grad_ratio={grad_ratio:.2f})"
            )

        results.append(
            InspectionResult(
                stencil_value=spec.stencil_value,
                name=spec.name,
                status=status,
                score=round(score, 4),
                visible_pixels=spec.visible_pixels,
                bbox=spec.bbox,
                metrics=metrics,
                reason=reason,
            )
        )

    return results


def inspect_cad_to_real(
    specs: List[ComponentSpec],
    real_img: np.ndarray,
    fg_img: Optional[np.ndarray] = None,
) -> List[InspectionResult]:
    """
    Evaluate component presence via color- and lighting-invariant CAD-to-real structure.

    Uses resolution-normalized thresholds, CLAHE Canny distance transforms (Chamfer
    boundary recall) with local parallax tolerance, and interior core gradient relief
    for solid 3D components.
    """
    real_gray = cv2.cvtColor(real_img, cv2.COLOR_BGR2GRAY)
    fg_gray = cv2.cvtColor(fg_img, cv2.COLOR_BGR2GRAY) if fg_img is not None else None
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    real_eq = clahe.apply(real_gray)
    real_edges = cv2.Canny(cv2.GaussianBlur(real_eq, (3, 3), 0), 30, 95)
    raw_edges = cv2.Canny(cv2.GaussianBlur(real_gray, (3, 3), 0), 35, 100)
    dist_to_edge = cv2.distanceTransform(255 - real_edges, cv2.DIST_L2, 3)

    real_f = real_gray.astype(np.float32)
    real_mag = cv2.magnitude(
        cv2.Sobel(real_f, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(real_f, cv2.CV_32F, 0, 1, ksize=3),
    )

    img_h, img_w = real_gray.shape
    obj_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for s in specs:
        if s.verifiable and s.mask is not None:
            obj_mask[s.mask > 0] = 1

    obj_diag = _object_diagonal(specs)
    pad = max(10, int(0.010 * obj_diag))
    step = max(2, pad // 5)
    results: List[InspectionResult] = []

    for spec in specs:
        if not spec.verifiable or spec.mask is None or spec.bbox is None:
            results.append(
                InspectionResult(
                    stencil_value=spec.stencil_value,
                    name=spec.name,
                    status=STATUS_UNVERIFIABLE,
                    score=0.0,
                    visible_pixels=spec.visible_pixels,
                    bbox=spec.bbox,
                    metrics={"raw_pixels": float(spec.raw_pixels)},
                    reason=spec.unverifiable_reason,
                )
            )
            continue

        is_grazing, grazing_reason = _is_cluttered_grazing_silhouette(
            spec, obj_mask, fg_gray, raw_edges, obj_diag
        )
        if is_grazing:
            results.append(
                InspectionResult(
                    stencil_value=spec.stencil_value,
                    name=spec.name,
                    status=STATUS_UNVERIFIABLE,
                    score=0.0,
                    visible_pixels=spec.visible_pixels,
                    bbox=spec.bbox,
                    metrics={"raw_pixels": float(spec.raw_pixels)},
                    reason=grazing_reason,
                )
            )
            continue

        bx, by, bw, bh = spec.bbox
        rel_diag = float(np.hypot(bw, bh)) / obj_diag
        x0 = max(0, bx - 4)
        y0 = max(0, by - 4)
        x1 = min(img_w, bx + bw + 5)
        y1 = min(img_h, by + bh + 5)

        cm_p = spec.mask[y0:y1, x0:x1]
        hp, wp = cm_p.shape
        max_dim = max(hp, wp)
        min_dim = min(hp, wp)
        edge_tol = max(2.0, 0.0017 * obj_diag, 0.015 * max_dim)

        k_bnd_sz = max(3, min(7, int(0.0022 * obj_diag) | 1))
        k_bnd = np.ones((k_bnd_sz, k_bnd_sz), np.uint8)
        bnd = cv2.dilate(cm_p, k_bnd) - cv2.erode(cm_p, k_bnd)
        bnd_idx = bnd > 0

        best_bnd_rec = 0.0
        best_dx, best_dy = 0, 0
        if rel_diag < 0.30 and np.any(bnd_idx):
            sy0, sy1 = max(0, y0 - pad), min(img_h, y1 + pad)
            sx0, sx1 = max(0, x0 - pad), min(img_w, x1 + pad)
            d_pad = dist_to_edge[sy0:sy1, sx0:sx1]
            for dy in range(-pad, pad + 1, step):
                for dx in range(-pad, pad + 1, step):
                    ry0 = (y0 - sy0) + dy
                    rx0 = (x0 - sx0) + dx
                    if 0 <= ry0 and 0 <= rx0 and ry0 + hp <= d_pad.shape[0] and rx0 + wp <= d_pad.shape[1]:
                        sub = d_pad[ry0 : ry0 + hp, rx0 : rx0 + wp]
                        rec = float((sub[bnd_idx] <= edge_tol).mean())
                        if rec > best_bnd_rec:
                            best_bnd_rec, best_dx, best_dy = rec, dx, dy
        elif np.any(bnd_idx):
            best_bnd_rec = float((dist_to_edge[y0:y1, x0:x1][bnd_idx] <= edge_tol).mean())

        ry0 = max(0, min(img_h - hp, y0 + best_dy))
        rx0 = max(0, min(img_w - wp, x0 + best_dx))

        # Classify geometry structurally using resolution-independent relative size & solidity
        if rel_diag >= 0.30:
            category = "large_panel"
            core_grad = 0.0
            score = best_bnd_rec
        elif spec.solidity < 0.75:
            category = "annular_ring"
            core_grad = 0.0
            score = best_bnd_rec
        else:
            category = "solid_fastener"
            k_er = max(7, min(41, int(0.30 * min_dim) | 1))
            inner = cv2.erode(cm_p, np.ones((k_er, k_er), np.uint8))
            if int(inner.sum()) < 40:
                inner = cv2.erode(cm_p, np.ones((5, 5), np.uint8))
            if int(inner.sum()) < 20:
                inner = cm_p
            core_grad = float(real_mag[ry0 : ry0 + hp, rx0 : rx0 + wp][inner > 0].mean())
            score = 0.72 * best_bnd_rec + 0.28 * min(1.0, core_grad / 30.0)

        present_thresh = 0.56
        if score >= present_thresh and (category != "solid_fastener" or best_bnd_rec >= 0.50):
            status = STATUS_PRESENT
            reason = (
                f"CAD structure verified ({category}): boundary_recall={best_bnd_rec:.3f}"
                + (f", core_grad={core_grad:.1f}" if category == "solid_fastener" else "")
                + f", local_offset=({best_dx:+d},{best_dy:+d})"
            )
        else:
            status = STATUS_ABSENT
            reason = (
                f"Missing CAD structure ({category}): boundary_recall={best_bnd_rec:.3f}"
                + (f", core_grad={core_grad:.1f}" if category == "solid_fastener" else "")
                + f" below verification threshold"
            )

        results.append(
            InspectionResult(
                stencil_value=spec.stencil_value,
                name=spec.name,
                status=status,
                score=round(score, 4),
                visible_pixels=spec.visible_pixels,
                bbox=spec.bbox,
                metrics={
                    "boundary_recall": round(best_bnd_rec, 4),
                    "core_gradient": round(core_grad, 2),
                    "solidity": round(spec.solidity, 3),
                    "rel_diag": round(rel_diag, 3),
                    "local_dx": float(best_dx),
                    "local_dy": float(best_dy),
                },
                reason=reason,
            )
        )

    return results
