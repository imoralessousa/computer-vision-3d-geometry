# Classical Computer Vision, Multiview Geometry & 3D Reconstruction

A comprehensive implementation of foundational **Computer Vision** and **3D Multiview Geometry** algorithms built from scratch in **Python** and **NumPy** during my exchange semester at the **University of Ljubljana (Faculty of Computer and Information Science)**.

The repository progresses from low-level pixel operations and frequency/spatial filtering to projective geometry, RANSAC homography estimation, video stabilization, stereo depth estimation, and 3D triangulation.

---

## Modules & Mathematical Foundations

### 1. Morphology & Image Segmentation (`01_morphology_and_segmentation/`)
* **Histogram Analysis & Thresholding:** Automated global thresholding (Otsu's method) and illumination-invariant segmentation across varying exposure conditions.
* **Mathematical Morphology:** Custom binary erosion, dilation, opening, and closing operations for noise suppression and mask refinement[cite: 6].
* **Connected Components:** Region labeling and geometric property extraction for object counting and isolation[cite: 6].

### 2. Spatial Filtering & Content-Based Image Retrieval (`02_filtering_and_image_retrieval/`)
* **1D & 2D Convolution:** Implementation of Gaussian smoothing kernels, separable filtering, and median filtering for impulse noise removal[cite: 6].
* **Color Histograms & CBIR:** 3D RGB/HSV histogram extraction and similarity ranking across a 30-object multi-view dataset (`120` images) using L2 Euclidean distance, Chi-Square ($\chi^2$), Intersection, and Hellinger metrics[cite: 6]:
  $$d_H(H_1, H_2) = \frac{1}{\sqrt{2}} \left\Vert{} \sqrt{H_1} - \sqrt{H_2} \right\Vert{}_2$$

### 3. Edge Detection & Hough Transform (`03_edge_detection_and_hough_transform/`)
* **Image Gradients & Canny Detector:** First-order Gaussian derivatives ($I_x, I_y$), gradient magnitude/orientation, non-maximum suppression, and hysteresis thresholding[cite: 6].
* **Parametric Hough Transform:** Accumulator-space voting in polar coordinates $(\rho, \theta)$ for robust line and circle detection[cite: 6]:
  $$\rho = x \cos\theta + y \sin\theta$$

### 4. Local Features, RANSAC Homography & Video Stabilization (`04_feature_matching_ransac_stabilization/`)
* **Keypoint Detection & Matching:** Hessian and Harris corner detectors paired with local descriptor matching and Lowe's ratio test[cite: 6].
* **Robust Homography Estimation:** Direct Linear Transformation (DLT) wrapped in a **RANSAC** loop to estimate projective transformations $\mathbf{x}' \sim \mathbf{H}\mathbf{x}$ under heavy outlier contamination[cite: 6].
* **Video Stabilization:** Frame-to-frame feature tracking and cumulative homography smoothing to stabilize handheld camera footage (`stabilized_video.mp4`)[cite: 6].

### 5. Epipolar Geometry, Stereo Disparity & 3D Triangulation (`05_epipolar_geometry_stereo_3d/`)
* **Fundamental Matrix & Epipolar Lines:** Normalized 8-point algorithm with RANSAC to solve $\mathbf{x}'^\top \mathbf{F} \mathbf{x} = 0$ and visualize epipolar constraints across stereo pairs[cite: 6].
* **Stereo Disparity Mapping:** Dense block-matching (SAD/SSD/NCC) along rectified scanlines to recover depth maps (`disparity/`)[cite: 6].
* **3D Linear Triangulation:** Multi-view 3D point cloud and wireframe reconstruction from calibrated camera projection matrices $\mathbf{P}_i$ via Singular Value Decomposition (SVD)[cite: 6].

---

## Project Structure

```text
├── 01_morphology_and_segmentation/          # Thresholding, morphological ops & connected components
├── 02_filtering_and_image_retrieval/        # Gaussian kernels, convolution & CBIR histogram engine
├── 03_edge_detection_and_hough_transform/   # Canny edge pipeline & Hough accumulator voting
├── 04_feature_matching_ransac_stabilization/# Harris/Hessian keypoints, DLT+RANSAC & video stabilization
├── 05_epipolar_geometry_stereo_3d/          # 8-point Fundamental matrix, stereo disparity & 3D reconstruction
├── requirements.txt                         # Python dependencies
└── README.md                                # Technical documentation