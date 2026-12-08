# CAD-to-Real Component Visual Inspection

Lightweight computer vision pipeline built with **Python, OpenCV, and NumPy** to verify whether individual CAD assembly components are **PRESENT**, **ABSENT**, or **UNVERIFIABLE** in real inspection photographs.

---

## Project Structure

```text
VizExperts-AI/
├── AI_sample_CAD/                 # Input dataset (Config 1 & TestCase2)
├── inspection/
│   ├── __init__.py
│   ├── loader.py                  # JSON/BMP loading, red-channel extraction, mask denoising
│   ├── registration.py            # Edge/boundary ECC registration & Chamfer verification
│   ├── detectors.py               # Reference-based & CAD-to-real structural detectors
│   ├── visualizer.py              # Annotated CAD, real, and side-by-side renders
│   └── exporter.py                # Per-component CSV & JSON report writers
├── inspect_components.py          # Main CLI entrypoint
├── outputs/                       # Generated annotated images, CSVs, and JSONs
├── requirements.txt
├── README.md
└── ARCHITECTURE.md                # System design for Problem Statement 2
```

---

## Installation

Create and activate a Python virtual environment inside the project directory, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

Run the pipeline across all configurations and photographs in `AI_sample_CAD/`:

```bash
.venv/bin/python inspect_components.py --dataset-root AI_sample_CAD --output-dir outputs
```

Generated artifacts per photograph inside `outputs/<config>/`:
- `*_annotated_cad.png` — CAD render overlaid with component statuses (Green = `PRESENT`, Red = `ABSENT`, Gray = `UNVERIFIABLE`)
- `*_annotated_real.png` — Real photograph overlaid with component statuses and scores
- `*_comparison.png` — Side-by-side CAD vs. Real visualization
- `*_results.csv` / `*_results.json` — Per-component stencil values, bounding boxes, metrics, confidence scores, and decision reasons
- `outputs/summary.json` — Cross-configuration summary across all processed photographs

---

## Algorithm Overview

### 1. Dynamic Mask & Metadata Extraction (`inspection/loader.py`)
- Reads `0000.json` dynamically (`Name`, `StencilValue`) without hardcoding any IDs or expected answers.
- Resolves mask path mismatches automatically (e.g., `TestCase2/0000.json` references `0000_00.bmp` while the actual file is `Mask_00_00.bmp`).
- Extracts per-component masks from OpenCV BGR channel 2 (red channel).
- **Sliver & Occlusion Filtering:** Many occluded internal components produce 1-pixel-wide Z-buffer/anti-aliasing bleed lines in the stencil mask (e.g., `side_cover` has 4,332 raw 1px-wide pixels). A `3x3` morphological opening followed by connected-component filtering removes boundary bleed. Components with zero pixels or fewer than `max(64, 0.0001 * obj_area)` solid visible pixels (or thin bounding span) are marked **`UNVERIFIABLE`**.

### 2. Image Registration (`inspection/registration.py`)
- Computes clean CAD stencil boundaries (avoiding noisy CAD surface texture edges) and CLAHE-normalized Canny edges on the real photograph, restricted to a dilated foreground ROI so cluttered backgrounds do not pull alignment.
- Evaluates `Translation` and `Euclidean` Enhanced Correlation Coefficient (`cv2.findTransformECC`) candidates against `Identity` using smooth exponential Chamfer scoring (`exp(-d / 8.0)`), applying the transform only if it improves alignment (`+0.005`).
- For test photographs in Configuration 1, verifies rigid alignment against `BG_00.png` before change detection.

### 3. Configuration 1 — Reference-Based Change Detection (`inspection/detectors.py`)
- Evaluates `BG_00.png` itself using the CAD-to-real structural detector (verifying baseline presence and flagging grazing cluttered-background silhouettes as `UNVERIFIABLE`).
- Evaluates `BG_00_TestImage*.png` against `BG_00.png`:
  - Computes **masked zero-mean NCC** (`direct_ncc`), mean absolute intensity difference (`mad`), and **Sobel gradient energy ratio** (`grad_ratio`).
  - If `direct_ncc` drops below `0.85` on a localized component (`rel_diag < 0.30`), performs a **local rotation + translation search** (`±pad`, `0°..360°` in `15°` steps) via masked `cv2.matchTemplate(TM_CCOEFF_NORMED)`. This handles displaced/rotated fasteners (such as the rotated top-right bolt/washer in `BG_00_TestImage2.png`) while rejecting flat painted-out areas (`BG_00_TestImage.png`, `grad_ratio = 0.007`) and defaced/corrupted fasteners (`BG_00_TestImage3.png`).

### 4. Configuration 2 — CAD-to-Real Structural Comparison (`inspection/detectors.py`)
- Robust to synthetic CAD vs. real-world color and lighting differences (teal/pink/yellow CAD vs. grey painted steel).
- Uses **CLAHE Canny distance transforms** to measure **boundary Chamfer recall** (`boundary_recall`) with resolution-scaled local parallax tolerance (`0.010 * obj_diag`) and edge tolerance (`max(2.0, 0.0017 * obj_diag, 0.015 * max_dim)`).
- Uses relative size (`rel_diag = bbox_diag / obj_diag`) and mask **solidity** (`area / convex_hull_area`) to separate geometry classes without hardcoding names or pixel resolutions:
  - **Large panels** (`rel_diag >= 0.30`, e.g., `Box`, `Side cover-1`): verified via boundary contour recall.
  - **Annular rings** (`solidity < 0.75`, e.g., washers): verified via inner/outer circular boundary recall.
  - **Solid fasteners** (`solidity >= 0.75`, `rel_diag < 0.30`): verified via both boundary recall and **eroded interior core gradient** (`core_gradient`), cleanly distinguishing raised 3D hex bolt heads from empty circular mounting holes.
- **Cluttered Grazing Silhouette Check:** Tiny outer-silhouette slivers (`rel_diag < 0.15`, `>= 30%` external neighborhood) bordering busy background textures (`edge_density >= 0.08`) with mostly unlit CAD pixels (`< 60%`) — such as `hex nut ...003` on the left wall edge in Configuration 1 — are marked `UNVERIFIABLE` rather than falsely matching background clutter.

---

## Observed Results Summary

| Configuration | Photograph | Mode | Present | Absent | Unverifiable | Flagged Absent Components |
|---|---|---|---:|---:|---:|---|
| Config 1 | `BG_00.png` | `cad_to_real` | 13 | 0 | 19 | — |
| Config 1 | `BG_00_TestImage.png` | `reference_based` | 11 | 2 | 19 | `large_washer_1`, `hex nut ...021` |
| Config 1 | `BG_00_TestImage2.png` | `reference_based` | 13 | 0 | 19 | — *(top-right bolt+washer detected with local offset/rotation)* |
| Config 1 | `BG_00_TestImage3.png` | `reference_based` | 12 | 1 | 19 | `hex nut ...017` |
| TestCase 2 | `BG_00.png` | `cad_to_real` | 6 | 2 | 24 | `Bolts_M8_2`, `Bolts_M8_1` |

*(No accuracy percentages are claimed because ground-truth per-component annotations are not supplied separately from the dataset images.)*

---

## Limitations

1. **Single-View Occlusion:** Components hidden inside or behind the enclosure (18 in Config 1, 24 in Config 2) cannot be inspected from a single camera viewpoint and are conservatively reported as `UNVERIFIABLE`.
2. **2D Registration Under 3D Perspective:** Global `SE(2)` registration plus `±24 px` local shift compensates for small viewpoint differences, but significant 3D out-of-plane rotation or severe perspective mismatch between CAD and camera would require full 6-DoF PnP pose estimation (addressed in [ARCHITECTURE.md](file:///home/charitra-jain/Downloads/VizExperts-AI/ARCHITECTURE.md)).
3. **Grazing Silhouette Parts Near Cluttered Backgrounds:** Very thin components sitting directly on the outer silhouette boundary (e.g., `hex nut ...003` at `36x131 px` on the left wall edge in Config 1) can overlap patterned background textures under slight perspective shifts.
4. **Empty Hole vs. Bolt Contrast:** In CAD-to-real mode, solid fasteners rely on boundary shape plus interior gradient relief; an absent fastener replaced by a heavily textured/damaged hole or a completely featureless low-contrast bolt under extreme glare could reduce separation margin.
5. **Displaced Fasteners in Reference Mode:** `BG_00_TestImage2.png` exhibits a rotated/shifted top-right bolt+washer. The current policy classifies it as `PRESENT` (since the physical hardware is present within `±40 px`) while recording the displacement in `decision_reason`; stricter assembly specs could promote large offsets to a `MISALIGNED` defect state.
