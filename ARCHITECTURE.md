# System Architecture — Industrial CAD-to-Real Inspection & Metrology (Problem Statement 2)

This document outlines a practical, production-grade computer vision architecture extending the 2D prototype in this repository to **6-DoF CAD registration, metric dimensional measurement, tolerance verification, and multi-view inspection**.

---

## 1. End-to-End Pipeline Overview

```text
Multi-View Cameras ──► Undistortion & Calibration (K, dist)
                                │
                                ▼
                    Coarse Pose Estimation (PnP + RANSAC)
                                │
                                ▼
                 6-DoF CAD Registration (Render-and-Compare / ICP)
                                │
                                ▼
          Visibility & Occlusion Reasoning (Z-buffer / Ray-cast)
             ├── Occluded / Grazing ──► Defer to Other Views / UNVERIFIABLE
             └── Clearly Visible ─────► Component Presence + Sub-pixel Metrology
                                              │
                                              ▼
                                 Uncertainty & Tolerance Check (GD&T)
                                              │
                                              ▼
                           Multi-View Fusion ──► Final PASS / FAIL / UNVERIFIABLE
```

---

## 2. Camera Calibration

Accurate metric metrology requires separating sensor projection from lens distortion:

- **Intrinsic Calibration:** Estimate focal lengths $(f_x, f_y)$, principal point $(c_x, c_y)$, and radial/tangential distortion coefficients $(k_1, k_2, p_1, p_2, k_3)$ using Zhang's planar target method (e.g., ChArUco board imaged across 20–30 tilts/depths covering image corners).
- **Target Reprojection Error:** Keep RMS reprojection error $\le 0.25\text{ px}$.
- **Multi-Camera Extrinsic Calibration:** When multiple fixed cameras observe an assembly, calibrate relative extrinsics $(R_{ij}, t_{ij})$ jointly via bundle adjustment using shared ChArUco targets visible across camera pairs.
- **Operational Controls:** Lock focus/aperture mechanically (set screws), pre-compute undistortion remap LUTs (`cv2.initUndistortRectifyMap`) for real-time speed, and run daily drift checks against a reference artifact.

---

## 3. 6-DoF Pose Estimation

Instead of assuming near-aligned CAD renders, estimate the rigid transform $T_{cam \leftarrow cad} \in SE(3)$:

1. **Coarse Localization:**
   - **Structured / Cooperative Line:** Detect fiducial markers (AprilTags on fixture) or known CAD corner/hole features, or run template-based viewpoint matching across pre-rendered CAD keyframes (e.g., LineMOD / edge-orientation histograms).
   - **Depth-Assisted (if RGB-D / structured light is used):** Segment foreground point cloud via plane removal (RANSAC) + FPFH/PPF global registration.
2. **PnP + RANSAC:**
   - Given 2D-3D correspondences $(u_i, X_i)$, solve $T_{cam \leftarrow cad}$ with `cv2.solvePnPRansac` (EPnP) to reject false matches, followed by `cv2.solvePnPIterative` (Levenberg-Marquardt) on inliers.

---

## 4. CAD Registration Refinement

Initial PnP pose often has a few millimeters of drift due to feature localization noise:

- **Edge-Based Render-and-Compare (RGB):** Project the 3D CAD mesh at the initial pose to extract visible silhouette + crease edges and surface normals. Optimize the 6-DoF update $\delta \xi \in \mathfrak{se}(3)$ via Gauss-Newton / Levenberg-Marquardt minimizing Chamfer distance (or oriented edge distance) between projected CAD edges and Canny/sub-pixel edges in the undistorted photo.
- **RGB-D / Multi-View Stereo Refinement:** Combine photometric edge alignment with point-to-plane ICP against the CAD surface mesh.
- **Verification Gate:** Compute normalized edge alignment score and inlier residual; if registration confidence falls below threshold, flag `REGISTRATION_FAILED` rather than silently misclassifying components.

---

## 5. Component Localization & Occlusion Reasoning

Once $T_{cam \leftarrow cad}$ is known:

- **Synthetic Buffer Rendering:** Render per-component **instance ID (stencil) buffer**, **depth buffer**, and **surface normal map** at the exact camera intrinsics $K$.
- **Visibility Culling:** A component is verifiable in view $v$ only if:
  1. Projected visible pixel area exceeds $A_{\min}$ (excluding morphological border slivers).
  2. Visible fraction relative to its unoccluded projection exceeds a minimum ratio (e.g., $\ge 35\%$).
  3. Surface viewing angle $\theta = \arccos(\hat{n} \cdot \hat{v})$ is below grazing limit (e.g., $\theta \le 70^\circ$).
- **Bounded Local Search:** Allow small component-level search windows derived from the pose covariance ($\pm 3\sigma$ projected pixel radius) to handle manufacturing tolerances (e.g., slightly rotated hex nuts or floating washers) without matching adjacent identical fasteners.

---

## 6. Dimensional Measurement (Metrology)

Moving from presence/absence to quantitative inspection (hole diameters, plate dimensions, bolt spacing, gap/flushness):

1. **Pixel-to-Metric Mapping:**
   - For components lying on a known CAD plane (e.g., front mounting plate), compute the exact plane-induced homography $H = K (R - \frac{t n^T}{d}) K^{-1}$ from the 6-DoF pose and back-project 2D image points onto the 3D CAD surface plane in millimeters.
   - Alternatively, ray-cast each pixel $p$ along $r = K^{-1}\tilde{p}$ and intersect with the registered CAD surface/plane at depth $Z(p)$.
2. **Sub-Pixel Edge Localization:**
   - Sample intensity profiles perpendicular to expected CAD edges (1D calipers) and locate zero-crossings of the second derivative or fit a logistic/Gaussian edge model to achieve **0.05–0.15 px** repeatability.
3. **Geometric Fitting:**
   - Fit circles/ellipses (Taubin/Fitzgibbon least-squares + RANSAC) for washers and empty holes (`Bolts_M8_1/2` hole diameter check).
   - Fit lines (orthogonal distance regression + RANSAC) for plate edges, slot widths, and parallelism.
   - Compute Euclidean 3D distances between fitted centers/lines in the CAD coordinate frame.

---

## 7. Tolerances & Uncertainty Propagation

Every inspection decision should compare measurement against GD&T limits **plus** measurement uncertainty:

- **Nominal & Tolerance:** Each CAD feature carries a nominal value $M_{\text{nom}}$ and tolerance band $[M_{\text{nom}} - T_-, M_{\text{nom}} + T_+]$ (e.g., hole diameter $10.0 \pm 0.2\text{ mm}$, center-to-center pitch $150.0 \pm 0.5\text{ mm}$).
- **Uncertainty Budget ($\sigma_{\text{total}}$):**
  $$\sigma_{\text{total}} = \sqrt{\sigma_{\text{cal}}^2 + \sigma_{\text{pose}}^2 + \sigma_{\text{edge}}^2}$$
  where $\sigma_{\text{edge}} \approx \frac{Z}{f} \sigma_{px}$ maps sub-pixel edge noise to mm, $\sigma_{\text{pose}}$ comes from the PnP Jacobian covariance, and $\sigma_{\text{cal}}$ from calibration residuals.
- **Guard-Banded Decision Rule:**
  - **PASS:** Measurement lies strictly inside $[M_{\text{nom}} - T_- + k\sigma_{\text{total}},\; M_{\text{nom}} + T_+ - k\sigma_{\text{total}}]$ (e.g., $k=2$ or $3$).
  - **FAIL:** Measurement lies strictly outside $[M_{\text{nom}} - T_- - k\sigma_{\text{total}},\; M_{\text{nom}} + T_+ + k\sigma_{\text{total}}]$.
  - **UNVERIFIABLE / REVIEW:** Measurement falls inside the guard band or $\sigma_{\text{total}}$ exceeds e.g. $25\%$ of the tolerance width (sensor resolution insufficient for that spec).

---

## 8. Multi-View Inspection

A single view leaves internal or rear components occluded (18 of 32 in Config 1; 24 of 32 in Config 2):

1. **View Coverage Planning (Next-Best-View / Fixed Rig):**
   - Use the CAD model to select a minimal set of camera viewpoints $\{v_1, \dots, v_M\}$ (via greedy set cover over component visibility + viewing-angle quality) so every component in the BOM is clearly visible in $\ge 1$ view (ideally $\ge 2$ views for cross-check).
   - For Config 1 + Config 2 in this dataset, combining the oblique front/top view (`AI_sample_CAD/`) with side views (`TestCase2/`) and opposite-side views covers both exterior plates and interior slotted-wall nuts (`M8_nuts_*`, `M10_nuts_*`, `small_washer_*`, `side_cover`, `slanted_plate`).
2. **Cross-View Evidence Fusion:**
   - For each component $c$, aggregate evidence only across views $v \in \mathcal{V}_c$ where $c$ is verifiable (non-occluded, good viewing angle, clean registration).
   - Weight each view's log-odds or confidence score by its projected pixel area and $\cos(\theta_{\text{view}})$:
     $$P(c = \text{PRESENT} \mid \mathcal{V}_c) = \sigma\!\left(\sum_{v \in \mathcal{V}_c} w_{c,v} \, \ell_{c,v}\right)$$
   - If $\mathcal{V}_c = \emptyset$ across all captured views, report `UNVERIFIABLE`.
   - For dimensional features (e.g., 3D hole center or depth), triangulate multi-view 2D detections or average 3D back-projections weighted by inverse measurement covariance $\Sigma_v^{-1}$.
