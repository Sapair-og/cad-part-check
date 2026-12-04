# Problem 2: checking location and dimensions against the CAD

The current pipeline answers *"is something that looks like the part at its CAD location?"* using a 2D homography. That only holds for one plane. In the samples, the side bolts that stick out of the box face already land a few pixels off. Checking **location** and **dimensions** needs real 3D geometry and metric scale.

```mermaid
flowchart LR
  A[Camera image<br/>calibrated K, distortion] --> B[Assembly 6-DoF pose<br/>PnP on 2D-3D matches<br/>+ render-and-compare refine]
  CAD[(CAD: meshes, part tree,<br/>nominal dims + tolerances)] --> B
  F[ArUco / ChArUco<br/>or known CAD edge] --> B
  B --> C[Render expected view<br/>per-part masks, depth, edges]
  A --> D[Part segmenter<br/>fine-tuned on synthetic CAD renders]
  C --> E[Per-part pose / centroid<br/>local ICP or edge alignment]
  D --> E
  E --> G[Location check<br/>Δt, ΔR, mask IoU vs tolerance]
  E --> H[Dimension check<br/>edges, lines, circles in mm<br/>or depth / stereo]
  G --> R[Pass/fail report per part<br/>+ deviation heat-map]
  H --> R
  R --> O[Operator feedback] --> T[Active-learning queue<br/>→ retrain segmenter]
```

## 1. Global pose: from homography to 6-DoF
- **Calibrate the camera once** (intrinsics K and lens distortion) with a ChArUco board. Without K there is no metric geometry.
- **Initial pose by PnP.** Get 2D–3D correspondences by matching image features to features rendered from the CAD at a few canonical views, or from a fiducial at a known CAD position. Then run `solvePnPRansac` + Levenberg–Marquardt refinement.
- **Refine with render-and-compare** (FoundationPose / MegaPose style). Render the CAD at the current pose, compare edges or features with the photo, and update the pose. This copes with the CAD/photo domain gap better than raw descriptor matching, which found under 15 matches on these samples.
- **Output:** the assembly pose T_cam←cad. With it, every CAD part can be projected exactly, including parts off the main plane, and a depth/visibility map comes for free, so parts are never judged where they are occluded.

## 2. Per-part location check
- **Segment the parts** in the real image. Use a segmenter fine-tuned on synthetic renders (Mask2Former/SAM-HQ head), or SAM prompted with the projected CAD box.
- **Estimate each part's own pose.** Run a local refinement (edge-based ICP in the image, or point-to-plane ICP on depth) seeded with the CAD pose of that part.
- **Compare with the CAD** and apply per-part tolerances taken from the CAD/PMI:
  - translation error Δt (mm) and rotation error ΔR (deg)
  - centroid offset (px → mm)
  - mask IoU between the observed and projected part
- **Classify each part** as PRESENT-OK, PRESENT-MISPLACED or ABSENT. The moved bolt in `TestImage2` is exactly the PRESENT-MISPLACED case: today it is either "absent at the CAD location" or "present" depending on overlap.

## 3. Dimension check
- **Pixel to mm.** Use calibrated K plus the estimated pose, which gives a mm-per-pixel scale on each part's plane. A ChArUco/ArUco fiducial near the part, or a known CAD dimension (box edge length), provides an independent scale check.
- **Measure 2D features** with sub-pixel edges:
  - fitted lines → lengths, gaps, flatness
  - fitted circles/ellipses → hole and washer diameters, corrected for perspective with the part plane's homography
  - hex across-flats → bolt size (M8 vs M10)
- **Measure depth** (stereo or RGB-D) for heights and protrusions, such as how far a bolt sticks out: fit planes and cylinders to the point cloud and compare with the CAD.
- **Compare with CAD nominal ± tolerance,** and report the measurement uncertainty from the calibration residual and the pose covariance. Flag a part as "cannot verify" when the uncertainty is larger than the tolerance.

## 4. Data and training
- **Synthetic data from the CAD.** Use BlenderProc or Isaac Replicator with domain randomisation over:
  - materials (painted, zinc, worn)
  - lighting and HDRI backgrounds
  - camera poses
  - sensor noise and blur
  - **missing or moved parts injected on purpose**

  The labels (masks, poses, depth, presence) come for free.
- **Fine-tuning.** Start from DINOv2/SAM backbones. Fine-tune the segmenter and a small per-part presence head. Keep a held-out set of real photos; the current thresholds were tuned on only 5 images.
- **Active learning.** Operators confirm or correct UNCERTAIN and failed parts in the UI. Those images are queued for labelling, and the model is retrained on a schedule. Per-part thresholds are recalibrated with isotonic or Platt scaling on the confirmed set.

## 5. Output, latency and deployment
- **Report:** JSON per assembly with, per part, status, Δt/ΔR, measured vs. nominal dimensions, confidence and evidence crops. Add a deviation heat-map (projected CAD coloured by error in mm), and an overall PASS/FAIL that respects part criticality.
- **Latency budget** on an edge GPU (Jetson Orin / RTX A2000):

  | Step | Time |
  |---|---|
  | Segmentation | ~30 ms |
  | Pose refinement (3–5 render iterations) | ~100 ms |
  | Per-part checks | ~20 ms |

  That is about 0.2 s per view. Export the models to ONNX → TensorRT (FP16). Cache the CAD renders per product variant.
- **Deployment.** Fixed station with a fixed camera, controlled diffuse lighting and a fiducial on the fixture. Version the models and thresholds per product, and log every decision with its images for audit.

## 6. Failure modes and mitigations
| Failure | Mitigation |
|---|---|
| Occlusion (hands, other parts) | Visibility from the rendered depth; "not verifiable" instead of ABSENT; multi-view capture |
| Reflective or bare metal (washers, bolt heads) | Cross-polarised or diffuse lighting; train on specular renders; rely on edge and shape cues rather than colour |
| Symmetric parts (hex nuts, square plates) | Evaluate pose error modulo the symmetry group (ADD-S); orientation is checked only where it matters |
| Similar-looking variants (M8 vs M10) | Dimension check on across-flats or diameter, not appearance |
| Domain gap between CAD render and photo | Render-and-compare on edges; synthetic training with randomised textures |
| Wrong global pose | Check the reprojection residual and fiducial consistency; fall back to manual points (already in v1 via `--manual`) |
