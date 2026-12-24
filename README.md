# Panorama Stitching — Final Project (Computer Vision, Fall 2026)

**Meng Shengyu (2452272), Tongji University**

A panorama stitching system in Python: SIFT interest points and local
descriptors, ratio-test matching, RANSAC homography estimation, warping,
exposure compensation and Laplacian multi-band blending. The pipeline follows
the five steps of the project brief:

1. detect interest points (SIFT, Difference-of-Gaussians),
2. build local descriptors (SIFT, 128-D),
3. match correspondences (L2 nearest neighbour + Lowe ratio + mutual check),
4. estimate the homography with RANSAC (normalised DLT + LM refinement),
5. align the images and blend them (gain compensation + multi-band blending).

---

## Quick start

```bash
pip install -r requirements.txt

# stitch the two course images
python scripts/run_panorama.py --images data/sse1.png data/sse2.png --out results --tag sse

# ablation + robustness experiments (writes results/experiments/)
python scripts/run_experiments.py

# charts and pipeline diagram (uses matplotlib)
python scripts/make_figures.py

# rebuild the PPT report (needs python-pptx)
python scripts/make_report.py
```

The stitched panorama is written to `results/sse/panorama.png`; the report is
`report/Panorama_Stitching_Report.pptx`.

## Results on the course test pair (sse1 / sse2, 658 x 368)

| item | value |
|---|---|
| keypoints | 1127 / 1039 |
| ratio-test matches | 294 |
| RANSAC inliers | 257 (87.4 %) |
| mean reprojection error (inliers) | 0.678 px |
| RANSAC iterations | 50 |
| runtime (CPU, single thread) | 0.25 s |
| panorama size | 1030 x 591 |

## Method

* **SIFT** (`src/sift_features.py`) — OpenCV `SIFT_create` (Lowe's algorithm):
  DoG scale-space extrema, sub-pixel localisation, 128-D gradient-histogram
  descriptor. An optional RootSIFT normalisation is implemented and evaluated.
* **Matching** (`src/matching.py`) — brute-force L2 nearest neighbour, Lowe's
  ratio test (0.75) and a mutual nearest-neighbour check.
* **Homography** (`src/homography.py`) — Hartley-normalised DLT, RANSAC with
  the bidirectional transfer error (`||Hx1-x2||^2 + ||H^-1 x2-x1||^2 < t^2`,
  t = 2 px, adaptive iteration count, degeneracy check), then
  Levenberg–Marquardt refinement on all inliers.
* **Warp and blend** (`src/warp_blend.py`) — canvas from the warped image
  corners, per-channel gain compensation solved by least squares over the
  overlaps, feather and Laplacian multi-band blending, automatic cropping.
* **Pipeline** (`src/panorama.py`) — `stitch_pair()` and `stitch_many()`; the
  multi-image mode chains pairwise homographies to a common reference frame.

## Experiments (see `results/experiments/experiments.json`)

* **Ratio threshold** 0.60 → 0.90: matches grow from 226 to 361 while the
  number of inliers peaks near 0.85; 0.75 is used by default.
* **RANSAC threshold** 1 → 8 px: 166 → 283 inliers, mean error 0.42 → 0.85 px.
* **Noise robustness**: Gaussian noise on image 2 (σ = 0, 5, 10, 20, 30) leaves
  257, 246, 232, 164, 151 inliers.
* **Exposure compensation**: darkening image 2 to 60 % gives a mean
  |I1 − I2| of 53.5 in the overlap; after gain compensation it drops to 4.6.
* **Blending**: feather vs multi-band compared without gain compensation.
* **Multi-image**: three overlapping views (from the panorama) are stitched
  back with 98.8 % / 85.0 % inlier ratios.

## Repository layout

```
src/         implementation
  imageio_utils.py   unicode-safe image I/O
  sift_features.py   SIFT detection / descriptors
  matching.py        descriptor matching + visualisation
  homography.py      DLT, RANSAC, LM refinement
  warp_blend.py      warp, gain compensation, blending, cropping
  panorama.py        stitch_pair / stitch_many
scripts/     run_panorama.py, run_experiments.py, make_figures.py, make_report.py
data/        sse1.png, sse2.png (course test pair), image1.png, image2.png
results/     sse/, imagepair/, experiments/, figures/
report/      Panorama_Stitching_Report.pptx
```

## Report

`report/Panorama_Stitching_Report.pptx` (15 slides, English) contains the
background, system structure, key algorithms, experimental results,
discussion / limitations and references. A Chinese deck with the same
structure is available at `report/Panorama_Stitching_Report_zh.pptx`
(`python scripts/make_report_zh.py`).

## Limitations and future work

A single homography assumes a planar scene or pure camera rotation, so close
objects produce parallax ghosting; the gain compensation is global (no
vignetting model); there is no bundle adjustment for long sequences. Future
work: cylindrical/spherical projection, seam-driven (graph-cut) blending and
learned features.

## References

1. D. G. Lowe, *Distinctive image features from scale-invariant keypoints*, IJCV 2004.
2. M. Brown, D. G. Lowe, *Automatic panoramic image stitching using invariant features*, IJCV 2007.
3. R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2004.
4. R. Szeliski, *Image alignment and stitching: a tutorial*, 2006.
5. P. Burt, E. Adelson, *A multiresolution spline with application to image mosaics*, TOG 1983.
