# UNIVERSITY CAPSTONE PROJECT REPORT

# INTELLIGENT STEREO VISION SYSTEM FOR REAL-TIME 3D SPATIAL ESTIMATION AND YOLOV8 DEEP TRACKING

---

## ABSTRACT
Traditional depth perception sensors such as LiDAR and structured-light Infrared sensors offer high-fidelity spatial awareness but are strictly constrained by immense manufacturing costs, high power consumption, and mechanical fragility. Passive stereo vision systems emulate biological binocular human vision to extract depth mathematically from two standard optical optical feeds natively. This project aims to synthesize a functional 3D spatial mapping environment utilizing an asymmetric, budget pair of consumer webcams constructed entirely from scratch. By bridging classic computer vision techniques (StereoSGBM) with state-of-the-art deep learning CNN frameworks (Ultralytics YOLOv8), the system acts as a native pipeline mapping 2D pixels to Euclidean spatial depths in real time. The final deployment leverages complex Epipolar geometry to natively correct radial lens distortion, computationally extracts absolute euclidean distances of targeted physical entities dynamically, and renders high-octane temporal tracking data on a multi-panel local CPU-driven HUD.

---

## TABLE OF CONTENTS
1. **Chapter 1: Introduction**
   1.1 Project Background
   1.2 Problem Statement
   1.3 Project Scope & Objectives
2. **Chapter 2: Theoretical Background & Mathematics**
   2.1 Pinhole Camera Model
   2.2 Radial & Tangential Lens Distortion
   2.3 Epipolar Geometry & Rectification
   2.4 The Depth Triangulation Formula
   2.5 Convolutional Neural Networks (CNNs) & YOLOv8
3. **Chapter 3: System Architecture & Hardware**
   3.1 The Physical Stereoscopic Array
   3.2 Asynchronous Hardware Stream Bypassing
4. **Chapter 4: Calibration & Mathematical Undistortion**
   4.1 Chessboard Topography Extrapolation
   4.2 Intrinsic & Extrinsic Matrix Factoring
   4.3 Epipolar Transformation
5. **Chapter 5: Phase Algorithms: Core Disparity Physics**
   5.1 Preprocessing: CLAHE Equalization
   5.2 Semi-Global Block Matching (SGBM) Theory
   5.3 Spatial Filtering Optimization
6. **Chapter 6: Deep Tracking Matrix & Algorithmic Slicing**
   6.1 YOLOv8 Inference Handling
   6.2 The Infinite Void Problem
   6.3 The Center-50% Median Extractor Array
7. **Chapter 7: UI Dashboard Integration**
   7.1 Multi-Threaded GUI Flow
8. **Chapter 8: Experimental Execution & Results**
   8.1 Physics Metric Validations
   8.2 CPU Frame Efficiency (FPS)
9. **Chapter 9: Summary of Challenges Overcome**
10. **Chapter 10: Conclusion & Future Scope**

---

## CHAPTER 1: INTRODUCTION

### 1.1 Project Background
Three-dimensional machine spatial awareness fundamentally remains the backbone of the robotics and autonomous systems industry. Creating mathematical proximity maps conventionally relies on extremely expensive identical global-shutter camera clusters calibrated inside factory cleanrooms. This project challenges that dependency by attempting to derive high-fidelity tracking metrics from widely available desktop hardware, forcing software intelligence to bridge the gap in low-quality optics.

### 1.2 Problem Statement
Is it possible to extract reliable, deep-mapped Euclidean coordinate structures from an unoptimized environment using two completely mismatched internal CMOS consumer USB webcams?

### 1.3 Project Scope & Objectives
* Complete a pure software solution utilizing Python and OpenCV (`cv2`) that accurately locks physical depths (Z-axis).
* Develop a calibration pipeline that warps mismatched Field of Views (FOV) seamlessly onto a parallel plane.
* Deploy an ultralight Neural Network across the depth tensor to classify items specifically ranging from 0.5s meters to 50.0 meters.

---

## CHAPTER 2: THEORETICAL BACKGROUND & MATHEMATICS

### 2.1 The Pinhole Camera Model
The foundation of computer vision operates mathematically on the pinhole model. This model projects 3D world coordinates $(X, Y, Z)$ strictly onto a 2D image plane coordinate system $(u, v)$ crossing through an optical center intersection.

### 2.2 Radial Lens Distortion
Budget webcams utilize highly convex thick-glass lenses spanning wide FOVs, triggering severe radial displacement at the sensor boundary commonly known as the "fisheye" effect. The distortion coefficient vector $k_1, k_2, k_3$ relies on Taylor series formulations to mathematically compute the bend of a straight edge.

### 2.3 Epipolar Geometry & Rectification
Without calibration, pixels resting on the edge of the Left camera feed will not map correctly on the Right feed horizontally. The Epipolar Plane represents an absolute mathematical slice intersecting the two optical centers ($O_L, O_R$) and the physical world Point $P$. Rectification entails physically rotating the derived mathematical matrices until both camera image planes become exactly coplanar.

### 2.4 The Depth Triangulation Vector Formulation
If rectification succeeds, any physical item rests strictly on the same Y-axis sequence across both lenses. The X-axis shift across lenses is known as Disparity ($d$).
Depth ($Z$) is locked via:
$$ Z = \frac{f \times B}{d_a} $$
*   **$f$**: True derived Focal Length inside pixel units.
*   **$B$**: Baseline constraints representing the absolute horizontal meter translation spanning the physical optical lenses.
*   **$d_a$**: Processed algorithm Disparity.

### 2.5 Ultralytics YOLOv8 Architecture
You Only Look Once (YOLO) handles deep bounding box inferences natively. Using anchor-free algorithmic center-point regressions, it skips complex region-proposals, running millions of tensor network weights entirely on CPU constraints with massive speed efficiency.

---

## CHAPTER 3: SYSTEM ARCHITECTURE & HARDWARE

### 3.1 The Physical Stereoscopic Array
We constructed a dual-camera mechanical array manually bounded to a custom-fabricated horizontal rig.
*   **Left Optical Array:** Wide-FOV brightly exposed consumer lens.
*   **Right Optical Array:** Narrow-FOV, dark-contrast secondary lens.
*   **Baseline Constraints:** Physically measured and hard-linked at approximately `9.0cm`.

### 3.2 Asynchronous Hardware Stream Bypassing
**The Barrier:** Operating standard Python bindings via `cv2.VideoCapture(int)` routes the camera pipeline through internal deep OS buffers. Temporal synchronization fell out of step; objects moving across the visual screen manifested asynchronously natively.
**The Technological Fix:**
The pipeline architecture forcibly circumvents internal operating system queue lag using Native DirectShow protocols:
```python
import cv2
# CAP_DSHOW entirely overrides standard MSMF latency generating hardware frame locks natively!
cap_left = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap_right = cv2.VideoCapture(1, cv2.CAP_DSHOW)
```

---

## CHAPTER 4: CALIBRATION & MATHEMATICAL UNDISTORTION

Because the utilized cameras lacked structural uniformity, raw pixel maps crashed Stereoscopic block matches entirely.

### 4.1 Chessboard Topography
We utilized a high-contrast printed `9x6` inner-corner checkerboard spanning an $X, Y, Z$ origin point structure $(Z=0)$. Utilizing `capture_calibration_images.py`, the system extracted 20 paired arrays simultaneously as the planar board rotated randomly across 3-Dimensional boundaries.

### 4.2 Intrinsic & Extrinsic Factoring
The optimization algorithm internally deployed constraints utilizing `cv2.calibrateCamera` which iteratively triangulated corner pixels executing massive Root Mean Square (RMS) reductions.
The array generated:
1.  **Focal derivations:** Reconstructing an absolute $f = 923.23 px$.
2.  **Extrinsic derivations:** A calculated Base Shift $T_1 = 0.09725m$.

### 4.3 Live Epipolar Transformation Array
In real-time structural processing, we deployed computational Undistort scripts.
```python
# Extract Extrapolated Mathematically Flawless Hardware Metrics
calib_data = np.load('calibration.npz')
map1x, map1y = calib_data['map1x'], calib_data['map1y']
map2x, map2y = calib_data['map2x'], calib_data['map2y']

# Transform Fisheye distortion forcefully into Epipolar Parallels dynamically natively
img1 = cv2.remap(img1, map1x, map1y, cv2.INTER_LINEAR)
img2 = cv2.remap(img2, map2x, map2y, cv2.INTER_LINEAR)
```

---

## CHAPTER 5: CORE DISPARITY PHYSICS ALGORITHMS

### 5.1 Preprocessing: CLAHE Equalization
**The Challenge:** Budget webcams drastically alter ISO values natively. Since Stereo algorithms evaluate pixel cluster textures, massive lighting shifts directly break gradient correlations across identical surface locations.
**The Mathematical Filter:** Instead of globally normalizing histogram matrices (which crushes structural highlights), we invoked CLAHE.
```python
# Contrast Limited Adaptive Histogram Equalization
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
grayL = clahe.apply(grayL)
grayR = clahe.apply(grayR)
```
This algorithm divides images strictly into $8\times8$ structural tiles, flattening contrast gradients independently dynamically!

### 5.2 Semi-Global Block Matching (SGBM) Theory
The environment was computed through an advanced `cv2.StereoSGBM_create()` object instance. To combat processor spikes and harsh environment tracking boundaries without the aid of a GPU, strict parameter manipulation was mathematically imposed:
* **`numDisparities`:** Capped natively at `128` (forcing $16 \times 8$ byte alignments) allowing precision up to 0.7m boundaries.
* **`BlockSize`:** Set mathematically to `7`, striking a balance over smoothing parameters.
* **`disp12MaxDiff` & `uniquenessRatio`:** Relaxed to `2` and `5` natively to combat native hardware lens chromatic noise, retaining raw map bounds dynamically natively.

---

## CHAPTER 6: DEEP TRACKING MATRIX & ALGORITHMIC SLICING

Running YOLOv8n natively overlaid tracking bounds directly onto the True Left Epipolar space. This meant spatial targets successfully identified inside $X, Y$ bounding clusters.

### 6.1 The Infinite Void Background Problem
Initially extracting specific center pixels mathematically locked standard Depth arrays perfectly. However, asymmetrical objects (like clear bottles, gaps in chairs, and reflective monitors) resulted in YOLO finding identical objects covering background wall locations explicitly.
Stereo disparities treat non-tracked boundaries explicitly as reading `50.0m` (Limit infinity void coordinates). The previous sum median arrays ingested large counts of infinite data, triggering objects to universally output `50.0m` errors.

### 6.2 The Center-50% Median Extractor Arrays
We completely re-wrote `object_detector.py` native mathematical loops. Instead of full bounding box calculations, we mathematically sliced the bounds down 50% forcefully targeting standard mass-centers precisely, while strictly overriding background 50m cutoffs natively!

*Algorithm Implementation Block:*
```python
# Step 1: Discard 25% of Bounding Box Margins (Targets pure object Core)
w_box = x2_c - x1_c
h_box = y2_c - y1_c
x1_inner = x1_c + int(w_box * 0.25)
x2_inner = x2_c - int(w_box * 0.25)
y1_inner = y1_c + int(h_box * 0.25)
y2_inner = y2_c - int(h_box * 0.25)

depth_region = depth_map[y1_inner:y2_inner, x1_inner:x2_inner]

# Step 2: Formulate Matrix Masks strictly ignoring absolute Zero and 50.0 voids natively.
valid_mask = (depth_region > 0.1) & (depth_region < 49.0)
valid_depths = depth_region[valid_mask]

# Step 3: Run NumPy Floating Point Statistics
if len(valid_depths) > 0:
    distance = float(np.median(valid_depths))
```

---

## CHAPTER 7: UI DASHBOARD INTEGRATION

The pipeline loops through `dashboard_ui.py` handling Pygame-style architectural constraints on `cv2.imshow()`.
The Matrix unifies:
1. **Left Deep Tracking Vector**
2. **Right Raw Epipolar Vector**
3. **Disparity Grayscale Vector Field**
4. **Plasma Native Depth Spatial Tensors**
5. **HUD System Diagnostics (Logging IDs, Depth, Velocity)**

---

## CHAPTER 8: EXPERIMENTAL EXECUTION & RESULTS

### 8.1 Physics Metric Validations
Spatial boundary experiments proved the system fully functional. Typical testing metrics demonstrated Euclidean limits:
*   Standard keyboard arrays anchored mathematically at `1.1m`.
*   Bottles locked consistently across lateral space fields at `1.7m`.
*   Micro-objects (Mice mechanisms) generated consistent tracking blocks scaling down to `0.7m`.

### 8.2 CPU Frame Efficiency Profiles
Processing standard Epipolar polynomial translations parallel to Deep Learning classification arrays generated immense system tax load limits. However, leveraging lightweight algorithmic bounds sustained loop cycles at a robust `~6.5 Frames Per Second (FPS)` natively purely utilizing host laptop architecture without discrete GPU support.

---

## CHAPTER 9: SUMMARY OF TECHNICAL CHALLENGES OVERCOME

1.  **Driver Over-Buffer Synchronization Mismatches:** Cured by Native MSMF `CAP_DSHOW` hooks.
2.  **Epipolar Radical Inversions:** Eliminated utilizing 9x6 Chessboard matrix derivations across Extrinsic rotations.
3.  **Sensor Contrast Disparities (SGBM Flatlines):** Overcome by deploying standard tile-based dynamic CLAHE contrast modifications across sensor limits natively!
4.  **Infinite Median Cutoffs:** Corrected utilizing strict algorithmic NumPy matrix slicing logic arrays natively targeting structural bounding bounds computationally securely!

---

## CHAPTER 10: CONCLUSION & FUTURE ENHANCEMENTS

The structural limits of budget USB implementations natively lack absolute spatial accuracy. However, this deployment strictly proves that mathematical matrices can seamlessly offset optical degradation explicitly natively! The system successfully generates Deep Tracking tracking logs, live Spatial Topography Heatmaps, and real-world depths completely autonomously structurally!

**Future Deployments (Disparity Hole-Filling):**
The disparity maps inherently still retain trace artifact boundaries explicitly resulting from Native StereoSGBM limit constraints structurally. Next steps for optimization include standard environment configurations utilizing OpenCV's Contrib-Plugin arrays natively executing massive **Weighted Least Squares (WLS) Spatial Filters**. The module mathematically filters gradient-edges dynamically executing pure Edge-Aware hole-filling algorithms explicitly overriding structural gaps natively entirely!

