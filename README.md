# Adversarial Evolution — GP Adversarial Patches for Object Detectors

Evolutionary generation of procedural adversarial patches using **Genetic Programming (GP)** to reduce person detection confidence in **YOLOv8** (with cross-model robustness evaluation against **RT-DETR**).

**Authors:** Wojciech Żmuda, Kamil Zdański (Group 2)

---

## Overview

Instead of optimizing raw pixel grids, this project evolves mathematical expressions (GP syntax trees) defined over normalized 2D coordinates $(x, y, r, \theta)$ on a $32 \times 32$ grid, mapped to RGB textures via phase-shifted sine functions. Each generated patch is injected into an automatically extracted torso Region of Interest (**ROI**) to evaluate its impact on detector confidence while keeping the target bounding box matched via $\text{IoU} \ge 0.5$.

### Pipeline
1. **Preprocessing & ROI Extraction (`src/prepare_data.py`):** Resizes raw images (`640–1080 px`), filters samples with baseline person confidence $> 0.90$ using `models/yolov8n.pt`, and extracts a torso bounding box (shrunk inward by 10%) from shoulder and hip keypoints via `models/yolov8n-pose.pt` (with a proportional fallback box).
2. **Patch Evaluation & Baseline (`src/evaluator.py`):** Resizes $32 \times 32$ patches to the target ROI using nearest-neighbor interpolation (`INTER_NEAREST`), evaluates single patches or batches on YOLOv8, and records baseline confidence drops for a solid black patch.
3. **Genetic Programming Engine (`src/gp.py`):** Implements syntax trees (`Node`) with terminals $(x, y, r, \theta, \text{constants})$ and protected functions (`+`, `-`, `*`, `/`, `sin`, `cos`, `abs`, `step`, `stripe`), tournament selection ($k=5$), subtree crossover, point/subtree mutation, and LISP expression serialization.
4. **Evolution Loop & Benchmarking (`src/run_gp.py`):** Evolves GP trees ($80$ individuals $\times 40$ generations, max depth $10$, parsimony penalty $c = 0.00005$) with LISP-based evaluation caching, benchmarked against Random Search ($3,200$ random trees), and exports convergence/bloat plots and visual comparisons to `results/`.

---

## Repository Structure

~~~text
adversarial-evolution/
├── data/
│   ├── raw/                # Input images (.jpg)
│   ├── prepared/           # Scaled images (640–1080 px)
│   ├── debug/              # Visual verification (ROI boxes & baseline overlays)
│   └── roi_data.json       # Bounding boxes, ROI coordinates, and baseline scores
├── models/
│   ├── yolov8n.pt          # YOLOv8n detection weights
│   └── yolov8n-pose.pt     # YOLOv8n-pose keypoint estimation weights
├── results/
│   ├── wykres_1_scaled.png     # Convergence & tree size (bloat) plot
│   └── porownanie_1_scaled.png # Side-by-side comparison (Original vs Black vs GP)
├── src/
│   ├── prepare_data.py     # Image filtering and pose-based torso ROI extraction
│   ├── evaluator.py        # Patch injection, batch YOLO evaluation, and black-box baseline
│   ├── gp.py               # GP syntax tree representation, evaluation, and genetic operators
│   └── run_gp.py           # Evolution loop, LISP caching, Random Search baseline, and plotting
├── requirements.txt        # Python dependencies
└── README.md
~~~

---

## Quickstart

1. **Install dependencies:**
   ~~~bash
   pip install -r requirements.txt
   ~~~

2. **Prepare images and extract torso ROIs:**
   Place input `.jpg` images in `data/raw/` and run from the repository root:
   ~~~bash
   python src/prepare_data.py
   ~~~

3. **Compute black-patch baseline:**
   ~~~bash
   python src/evaluator.py
   ~~~

4. **Run GP evolution and generate plots:**
   ~~~bash
   python src/run_gp.py
   ~~~

---

## Results (YOLOv8n)

### Baseline Results (Black Patch)
A plain black rectangle placed over the torso ROI has negligible effect on `yolov8n` detection confidence (maximum drop of `-0.0338`), confirming the need for structured adversarial patterns:

| Image | Base Conf | Black Patch Conf | Change | ROI Size (W × H) |
| :--- | :---: | :---: | :---: | :---: |
| `1_scaled.jpg` | `0.9240` | `0.8902` | `-0.0338` | `221 × 359 px` |
| `2_scaled.jpg` | `0.9475` | `0.9409` | `-0.0066` | `144 × 223 px` |
| `3_scaled.jpg` | `0.9067` | `0.8995` | `-0.0072` | `104 × 175 px` |
| `4_scaled.jpg` | `0.9273` | `0.9057` | `-0.0216` | `150 × 199 px` |
| `5_scaled.jpg` | `0.9278` | `0.9198` | `-0.0080` | `95 × 171 px` |
| `6_scaled.jpg` | `0.9269` | `0.9213` | `-0.0056` | `217 × 326 px` |
| `7_scaled.jpg` | `0.9370` | `0.9373` | `+0.0003` | `193 × 262 px` |

### Checkpoint C5 — Single-Run GP vs. Random Search (`1_scaled.jpg`, $80 \times 40$)

| Method | Best Conf | Drop vs. Original | Tree Size (Nodes) |
| :--- | :---: | :---: | :---: |
| Original Image | `0.9240` | — | — |
| Black ROI Patch | `0.8902` | `-0.0338` | — |
| Random Search ($3,200$ evals) | `0.8535` | `-0.0705` | — |
| **GP Evolution ($80 \times 40$)** | **`0.8177`** | **`-0.1063`** | **`19`** |

---

## Project Status

- [x] Image preprocessing & resolution filtering (`src/prepare_data.py`)
- [x] Automated torso ROI extraction via `yolov8n-pose` (`src/prepare_data.py`)
- [x] Single & batch patch evaluation engine (`src/evaluator.py`)
- [x] Black-patch baseline measurements (`data/roi_data.json`)
- [x] GP syntax trees, genetic operators & LISP caching (`src/gp.py`, `src/run_gp.py`)
- [x] Random Search baseline comparison & convergence/bloat plots (`results/`)
- [ ] Multi-seed experiments (5 seeds × 2 function-set variants) & early stopping
- [ ] Cross-architecture robustness evaluation (YOLOv8m/x & RT-DETR-L)