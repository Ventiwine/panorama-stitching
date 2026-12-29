#!/usr/bin/env python
"""Build the project report (PPTX, English) from the result files.

Run with a Python that has python-pptx installed, e.g. the bundled runtime:

    <python> scripts/make_report.py

The deck follows the course's required parts: background introduction,
system structure design, key algorithms, experimental results, references.
"""
import json
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
OUT_PPTX = os.path.join(ROOT, "report", "Panorama_Stitching_Report.pptx")

DARK = RGBColor(0x1F, 0x38, 0x64)
GRAY = RGBColor(0x30, 0x30, 0x30)
ACCENT = RGBColor(0x2E, 0x75, 0xB6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def add_slide(title=None, title_size=28, stripe=True):
    slide = prs.slides.add_slide(BLANK)
    if stripe:
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), prs.slide_width, Inches(0.16))
        bar.fill.solid()
        bar.fill.fore_color.rgb = ACCENT
        bar.line.fill.background()
    if title:
        tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.28),
                                      Inches(12.2), Inches(0.75))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.size = Pt(title_size)
        r.font.bold = True
        r.font.color.rgb = DARK
    return slide


def add_bullets(slide, items, left=0.65, top=1.25, width=5.6, height=5.6,
                size=16, color=GRAY, line_spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        level = 0
        text = item
        if isinstance(item, tuple):
            level, text = item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(7)
        p.line_spacing = line_spacing
        prefix = "• " if level == 0 else "   – "
        # "**bold**" segments are rendered as bold runs
        segments = str(text).split("**")
        first_seg = True
        for k, seg in enumerate(segments):
            if seg == "":
                continue
            r = p.add_run()
            r.text = (prefix if first_seg else "") + seg
            first_seg = False
            r.font.size = Pt(size if level == 0 else size - 2)
            r.font.color.rgb = color if level == 0 else RGBColor(0x59, 0x59, 0x59)
            r.font.bold = (k % 2 == 1)
    return tb


def add_image(slide, path, left, top, max_w, max_h, caption=None):
    """Fit an image inside the box (left, top, max_w, max_h), keep aspect ratio."""
    if not os.path.exists(path):
        return None
    with Image.open(path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)
    w, h = max_w, max_h
    if w / h > aspect:
        w = h * aspect
    else:
        h = w / aspect
    w_in, h_in = Inches(w), Inches(h)
    x = Inches(left) + (Inches(max_w) - w_in) / 2
    y = Inches(top) + (Inches(max_h) - h_in) / 2
    slide.shapes.add_picture(path, x, y, width=w_in, height=h_in)
    if caption:
        tb = slide.shapes.add_textbox(Inches(left), Inches(top + max_h + 0.02),
                                      Inches(max_w), Inches(0.35))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = caption
        r.font.size = Pt(11)
        r.font.italic = True
        r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
    return (x, y, w_in, h_in)


def add_table(slide, rows, left, top, width, height, header=True,
              size=11, col_widths=None):
    table = slide.shapes.add_table(len(rows), len(rows[0]),
                                   Inches(left), Inches(top),
                                   Inches(width), Inches(height)).table
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            if header and i == 0:
                r.font.bold = True
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xDC, 0xE8, 0xF5)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if col_widths:
        for j, w in enumerate(col_widths):
            table.columns[j].width = Inches(w)
    return table


def add_note(slide, text, left=0.65, top=6.55, width=12.0, height=0.6, size=12):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.italic = True
    r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
metrics = json.load(open(os.path.join(RES, "sse", "metrics.json"), encoding="utf-8"))
exp = json.load(open(os.path.join(RES, "experiments", "experiments.json"), encoding="utf-8"))
kp = metrics["n_keypoints"]
H = metrics["homography"]
times = metrics["times_s"]

# ======================================================================
# 1. title
# ======================================================================
slide = prs.slides.add_slide(BLANK)
bar = slide.shapes.add_shape(1, Inches(0), Inches(2.15), prs.slide_width, Inches(0.18))
bar.fill.solid()
bar.fill.fore_color.rgb = ACCENT
bar.line.fill.background()
tb = slide.shapes.add_textbox(Inches(0.8), Inches(1.1), Inches(11.8), Inches(1.0))
p = tb.text_frame.paragraphs[0]
r = p.add_run()
r.text = "Panorama Stitching"
r.font.size = Pt(48)
r.font.bold = True
r.font.color.rgb = DARK
tb = slide.shapes.add_textbox(Inches(0.8), Inches(2.6), Inches(11.8), Inches(1.4))
tf = tb.text_frame
p = tf.paragraphs[0]
r = p.add_run()
r.text = "SIFT features · robust homography estimation · multi-band blending"
r.font.size = Pt(21)
r.font.color.rgb = ACCENT
p2 = tf.add_paragraph()
r = p2.add_run()
r.text = "Final Project  |  Computer Vision (Fall 2026)"
r.font.size = Pt(16)
r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
tb = slide.shapes.add_textbox(Inches(0.8), Inches(5.4), Inches(11.8), Inches(1.2))
tf = tb.text_frame
p = tf.paragraphs[0]
r = p.add_run()
r.text = "Meng Shengyu  (Student ID 2452272)"
r.font.size = Pt(20)
r.font.bold = True
r.font.color.rgb = GRAY
p2 = tf.add_paragraph()
r = p2.add_run()
r.text = "Tongji University  ·  December 2026"
r.font.size = Pt(14)
r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)

# ======================================================================
# 2. outline
# ======================================================================
slide = add_slide("Outline")
add_bullets(slide, [
    "1. Background and objective",
    "2. System structure",
    "3. Key algorithms",
    (1, "SIFT keypoint detection and local descriptors"),
    (1, "Descriptor matching (ratio test, mutual check)"),
    (1, "Homography estimation: normalised DLT + RANSAC + LM"),
    (1, "Warping, gain compensation and multi-band blending"),
    "4. Experimental results",
    (1, "Course test pair: quality, speed, ablation study"),
    (1, "Robustness and multi-image stitching"),
    "5. Discussion, limitations and future work",
    "6. References",
], width=8.0, size=19)

# ======================================================================
# 3. background
# ======================================================================
slide = add_slide("1. Background and Objective")
add_bullets(slide, [
    "When a scene is wider than the field of view of the camera, one image is not enough.",
    "If two (or more) images share an overlapping region, they can be mapped into a common "
    "coordinate system with a planar homography and merged into a panorama.",
    "**Task (from the project brief):**",
    (1, "detect interest points and build local descriptors with SIFT"),
    (1, "establish point correspondences between images"),
    (1, "estimate the homography with RANSAC"),
    (1, "align the images and handle lighting differences when stitching"),
    "**What was done:** a complete pipeline implemented in Python/OpenCV with our own "
    "DLT, RANSAC and LM refinement, gain compensation and Laplacian-pyramid blending, "
    "plus a CLI and an experiment suite.",
], left=0.65, top=1.15, width=6.2, height=5.9, size=16)
add_image(slide, os.path.join(ROOT, "data", "sse1.png"), 7.0, 1.25, 2.9, 1.8,
          "Image 1 (left view)")
add_image(slide, os.path.join(ROOT, "data", "sse2.png"), 9.9, 1.25, 2.9, 1.8,
          "Image 2 (right view)")
add_note(slide, "Test data: SSE building of Tongji University (provided with the course). "
                "658 x 368 pixels, two views with a large overlap.", top=3.55, left=7.0, width=5.8)

# ======================================================================
# 4. system structure
# ======================================================================
slide = add_slide("2. System Structure")
add_image(slide, os.path.join(FIG, "fig_pipeline_diagram.png"), 0.4, 1.0, 12.5, 3.1)
add_bullets(slide, [
    "Python 3.13, OpenCV 4.12 (SIFT detector/descriptor), NumPy, SciPy, Matplotlib.",
    "src/sift_features.py — SIFT detection and 128-D descriptors (optional RootSIFT).",
    "src/matching.py — brute-force L2 matching, Lowe ratio test, mutual check.",
    "src/homography.py — Hartley normalised DLT, RANSAC with bidirectional transfer "
    "error, Levenberg–Marquardt refinement.",
    "src/warp_blend.py — canvas estimation, warping, gain compensation, feather and "
    "Laplacian multi-band blending, automatic cropping.",
    "src/panorama.py — stitch_pair() and stitch_many(); scripts/ — CLI, experiments, report.",
], left=0.65, top=3.95, width=12.0, height=3.0, size=14, line_spacing=1.05)

# ======================================================================
# 5. SIFT
# ======================================================================
slide = add_slide("3.1 SIFT Keypoint Detection and Descriptors")
add_bullets(slide, [
    "**Detection:** scale-space extrema of the Difference-of-Gaussians (DoG) pyramid; "
    "keypoints are localised with sub-pixel accuracy and low-contrast / edge responses "
    "are rejected.",
    "**Descriptor:** 4 x 4 spatial bins x 8 orientation bins = 128-dimensional vector, "
    "normalised for illumination invariance.",
    "Implemented with OpenCV SIFT_create (Lowe's algorithm); an optional RootSIFT "
    "normalisation is available.",
    "Result on the course pair: %d and %d keypoints (no cap on the number of features)."
    % (kp[0], kp[1]),
], left=0.45, top=1.05, width=12.4, height=2.5, size=14, line_spacing=1.05)
add_image(slide, os.path.join(RES, "sse", "fig_keypoints.png"), 0.5, 3.25, 12.3, 3.6,
          "SIFT keypoints (circle radius = keypoint scale, yellow = strongest 400 per image)")
rows = [["Image", "keypoints", "mean scale", "median scale", "near border"],
        ["sse1", kp[0], "%.2f" % metrics["keypoint_stats"][0]["scale_mean"],
         "%.2f" % metrics["keypoint_stats"][0]["scale_median"],
         metrics["keypoint_stats"][0]["near_border"]],
        ["sse2", kp[1], "%.2f" % metrics["keypoint_stats"][1]["scale_mean"],
         "%.2f" % metrics["keypoint_stats"][1]["scale_median"],
         metrics["keypoint_stats"][1]["near_border"]]]
# (table is small, put it as a note line instead of a full table to save space)

# ======================================================================
# 6. matching
# ======================================================================
slide = add_slide("3.2 Descriptor Matching")
add_bullets(slide, [
    "Brute-force nearest neighbour search with the L2 distance (exact, 128-D SIFT).",
    "**Lowe's ratio test:** keep a match only if d1 < 0.75 x d2 (first vs second best).",
    "**Mutual check:** a match i <-> j is kept only if j is also the nearest neighbour "
    "of i in the opposite image.",
    "Result: %d matches, %d RANSAC inliers (%.1f %%)."
    % (metrics["n_matches"], metrics["n_inliers"], 100 * metrics["inlier_ratio"]),
], left=0.45, top=1.05, width=12.4, height=2.1, size=14, line_spacing=1.05)
add_image(slide, os.path.join(RES, "sse", "fig_matches.png"), 0.5, 3.05, 12.3, 3.9,
          "Ratio-test matches between the two images (all matches, before RANSAC)")
rows = [["Configuration", "matches", "inliers", "inlier ratio"],
        ["ratio 0.75 + mutual (default)", metrics["n_matches"], metrics["n_inliers"],
         "%.1f %%" % (100 * metrics["inlier_ratio"])],
        ["ratio 0.75, no mutual",
         exp["mutual_check"][1]["n_matches"], exp["mutual_check"][1]["n_inliers"],
         "%.1f %%" % (100 * exp["mutual_check"][1]["inlier_ratio"])],
        ["RootSIFT", exp["rootsift"][1]["n_matches"], exp["rootsift"][1]["n_inliers"],
         "%.1f %%" % (100 * exp["rootsift"][1]["inlier_ratio"])]]

# ======================================================================
# 7. homography
# ======================================================================
slide = add_slide("3.3 Robust Homography Estimation")
add_bullets(slide, [
    "**Normalised DLT:** Hartley normalisation of both point sets, then the 8-DOF "
    "homography is the null vector of the 2N x 9 system (SVD).",
    "**RANSAC:** 4-point minimal samples, degeneracy check, inlier criterion = "
    "bidirectional transfer error  ||H x1 - x2||^2 + ||H^-1 x2 - x1||^2 < t^2 "
    "(t = 2 px), adaptive number of iterations.",
    "**Refinement:** Levenberg–Marquardt on all inliers (minimises pixel reprojection error).",
    "Result: %d / %d inliers (%.1f %%), mean reprojection error %.3f px, "
    "RANSAC converged in %d iterations."
    % (metrics["n_inliers"], metrics["n_matches"], 100 * metrics["inlier_ratio"],
       metrics["error"]["forward_inlier_mean_px"], metrics["ransac_iterations"]),
], left=0.45, top=1.05, width=6.6, height=3.4, size=13.5, line_spacing=1.05)
add_image(slide, os.path.join(RES, "sse", "fig_inliers.png"), 0.45, 4.35, 12.4, 2.6,
          "RANSAC inliers: coloured lines connect the matched keypoint pairs (80 shown)")

# ======================================================================
# 8. warping + blending
# ======================================================================
slide = add_slide("3.4 Warping, Exposure Compensation and Blending")
add_bullets(slide, [
    "**Warping:** image 1 is warped into the frame of image 2 with H; the canvas is the "
    "bounding box of all warped corners.",
    "**Gain compensation** (Brown & Lowe, 2007): one gain per image and channel, "
    "solved by least squares on the overlapping regions.",
    "**Blending:** feather blending with distance-transform weights, or multi-band "
    "blending (Laplacian pyramid, 5 levels).",
    "Controlled experiment (image 2 darkened to 60 %%): mean |I1 - I2| in the overlap "
    "drops from %.1f to %.1f after gain compensation."
    % (exp["exposure_compensation"][0]["overlap_diff_before"],
       exp["exposure_compensation"][0]["overlap_diff_after"]),
], left=0.45, top=1.05, width=6.6, height=3.4, size=13.5, line_spacing=1.05)
add_image(slide, os.path.join(RES, "sse", "fig_warped.png"), 0.45, 4.35, 12.4, 2.6,
          "The two warped images in the common frame (before blending)")

# ======================================================================
# 9. results
# ======================================================================
slide = add_slide("4.1 Result: Stitched Panorama")
add_image(slide, os.path.join(RES, "sse", "panorama.png"), 0.4, 1.05, 8.8, 4.6,
          "Panorama of the course test pair (1030 x 591), multi-band blending")
rows = [["Stage", "time (s)"],
        ["SIFT detection + description", "%.3f" % times["detect"]],
        ["descriptor matching", "%.3f" % times["match"]],
        ["RANSAC + LM", "%.3f" % times["ransac"]],
        ["warping + blending", "%.3f" % times["warp_blend"]],
        ["total", "%.2f" % times["total"]]]
add_table(slide, rows, 9.45, 1.35, 3.4, 1.85, size=10)
add_note(slide, "CPU (Intel Core Ultra 5 125H), single thread; panorama size 1030 x 591 px. "
                "The black regions are canvas areas outside both images.",
         top=6.75, left=0.4, width=12.2, size=11)

# ======================================================================
# 10. ablation
# ======================================================================
slide = add_slide("4.2 Ablation: Ratio Threshold and RANSAC Threshold")
add_image(slide, os.path.join(FIG, "fig_chart_ratio.png"), 0.4, 0.95, 6.2, 3.1)
add_image(slide, os.path.join(FIG, "fig_chart_ransac.png"), 6.7, 0.95, 6.2, 3.1)
add_bullets(slide, [
    "Higher ratio threshold -> more raw matches but more outliers; 0.75 gives the best "
    "balance (257 inliers, 87.4 % inlier ratio).",
    "RANSAC threshold 2 px keeps 257 inliers with 0.68 px mean error; larger thresholds "
    "add noisy points and slightly increase the error.",
    "Mutual check removes 13 suspicious matches without changing the inlier set; "
    "RootSIFT slightly lowers the inlier count on this pair (248 vs 257).",
], left=0.45, top=4.15, width=12.4, height=2.4, size=14, line_spacing=1.05)

# ======================================================================
# 11. robustness
# ======================================================================
slide = add_slide("4.3 Robustness to Noise")
add_image(slide, os.path.join(FIG, "fig_chart_noise.png"), 0.5, 1.0, 7.6, 4.0)
add_bullets(slide, [
    "Gaussian noise is added to the second image only.",
    "Inliers: 257 (sigma 0) -> 246 (5) -> 232 (10) -> 164 (20) -> 151 (30).",
    "The pipeline still returns a valid homography at sigma = 30, which shows the "
    "RANSAC stage is doing its job.",
], left=8.3, top=1.3, width=4.6, height=3.6, size=14, line_spacing=1.05)

# ======================================================================
# 12. blending comparison + multi image
# ======================================================================
slide = add_slide("4.4 Blending and Multi-Image Stitching")
add_bullets(slide, [
    "Blending comparison (image 2 darkened, gain compensation disabled to expose the seam): "
    "feather vs multi-band.",
    "Multi-image support: pairwise homographies are chained to a common reference frame; "
    "a synthetic 3-view test reconstructed %d x %d panorama with %.1f %% / %.1f %% "
    "inlier ratios for the two pairs."
    % (exp["multi_image"]["panorama_size"][0], exp["multi_image"]["panorama_size"][1],
       100 * exp["multi_image"]["pairs"][0]["inlier_ratio"],
       100 * exp["multi_image"]["pairs"][1]["inlier_ratio"]),
], left=0.45, top=0.95, width=12.4, height=1.6, size=14, line_spacing=1.05)
add_image(slide, os.path.join(RES, "experiments", "blend_feather.png"),
          0.45, 2.7, 6.1, 3.1, "Feather blending (no gain compensation)")
add_image(slide, os.path.join(RES, "experiments", "blend_multiband.png"),
          6.85, 2.7, 6.1, 3.1, "Multi-band blending (no gain compensation)")

# ======================================================================
# 13. discussion
# ======================================================================
slide = add_slide("5. Discussion, Limitations and Future Work")
add_bullets(slide, [
    "**What works well:** 87.4 % of the ratio-test matches survive RANSAC; "
    "the panorama is seamless and the reprojection error is 0.68 px.",
    "**Limitations:**",
    (1, "a single homography assumes a planar scene or pure camera rotation; parallax "
        "causes ghosting for close objects"),
    (1, "exposure compensation is a global gain, it does not model vignetting"),
    (1, "the camera intrinsics are not estimated, so the panorama is not metric"),
    (1, "no global bundle adjustment for long image sequences (drift accumulates)"),
    "**Future work:**",
    (1, "cylindrical / spherical projection for wide-angle panoramas"),
    (1, "bundle adjustment and seam-driven (graph-cut) blending"),
    (1, "learned features (SuperPoint) or deep stitching for difficult pairs"),
], left=0.45, top=1.05, width=12.4, height=4.9, size=14, line_spacing=1.05)

# ======================================================================
# 14. references
# ======================================================================
slide = add_slide("6. References")
add_bullets(slide, [
    "D. G. Lowe, \"Distinctive image features from scale-invariant keypoints\", "
    "International Journal of Computer Vision, 60(2): 91–110, 2004.",
    "M. Brown and D. G. Lowe, \"Automatic panoramic image stitching using invariant "
    "features\", International Journal of Computer Vision, 74(1): 59–73, 2007.",
    "R. Hartley and A. Zisserman, Multiple View Geometry in Computer Vision, "
    "2nd ed., Cambridge University Press, 2004.",
    "R. Szeliski, \"Image alignment and stitching: a tutorial\", Foundations and "
    "Trends in Computer Graphics and Vision, 2(1): 1–104, 2006.",
    "P. E. Debevec and J. Malik, \"Recovering high dynamic range radiance maps from "
    "photographs\", SIGGRAPH 1997.",
    "P. J. Burt and E. H. Adelson, \"A multiresolution spline with application to image "
    "mosaics\", ACM Transactions on Graphics, 2(4): 217–236, 1983.",
    "Course material: Lin Zhang, Chapter 04 (feature detection and matching), "
    "Chapter 06 (homography estimation), CVBook, Tongji University.",
], left=0.45, top=1.05, width=12.4, height=5.2, size=14, line_spacing=1.05)

# ======================================================================
# 15. how to reproduce
# ======================================================================
slide = add_slide("Reproducibility")
add_bullets(slide, [
    "python scripts/run_panorama.py --images data/sse1.png data/sse2.png "
    "--out results --tag sse",
    "python scripts/run_experiments.py",
    "python scripts/make_figures.py",
    "python scripts/make_report.py",
    "Dependencies: python 3.13, numpy, opencv-python, scipy, matplotlib, python-pptx.",
], left=0.45, top=1.05, width=12.4, height=2.5, size=14, line_spacing=1.05)
add_bullets(slide, [
    "Repository layout:",
    (1, "src/ — implementation"),
    (1, "scripts/ — CLI, experiments, figures, report"),
    (1, "data/ — test images"),
    (1, "results/ — panoramas, figures, metrics, experiment logs"),
    (1, "report/Panorama_Stitching_Report.pptx"),
], left=0.45, top=3.7, width=12.4, height=3.0, size=14)

os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True)
prs.save(OUT_PPTX)
print("saved", OUT_PPTX, "slides:", len(prs.slides))
