#!/usr/bin/env python
"""Interactive parameter demo for the panorama pipeline.

Two windows:

* ``Controls``      -- sliders for Lowe ratio, RANSAC threshold, blending
                       method (feather / multi-band), gain compensation,
                       mutual check and RootSIFT;
* ``Panorama Demo`` -- live preview: ratio-test matches (green = RANSAC
                       inlier, red = outlier) on top, the stitched panorama
                       below, with the live numbers in a banner.

Every slider change re-runs ``stitch_pair`` (about 0.25 s on CPU), so the
effect of each parameter is visible immediately.  Keys: ``s`` saves the
current panorama and preview into ``results/demo/``, ``q`` / ``Esc`` quits.

Non-interactive modes (useful for generating slide assets):

    python scripts/demo_gui.py --preview results/demo/gui_preview.png
    python scripts/demo_gui.py --contact-sheet results/demo/blend_exposure_matrix.png
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from imageio_utils import read_image, write_image      # noqa: E402
from panorama import StitchConfig, stitch_pair         # noqa: E402

VIEW_W = 1030
C_INLIER = (70, 220, 70)
C_OUTLIER = (70, 70, 225)
DIVIDER = 4


def _put(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thick, cv2.LINE_AA)


def _resize_to_width(img, width):
    h, w = img.shape[:2]
    s = width / float(w)
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(img, (width, max(1, int(round(h * s)))), interpolation=interp)


def render_view(images, cfg):
    """Run the pipeline for *cfg* and build the composite preview image."""
    img1, img2 = images[0], images[1]
    t0 = time.time()
    try:
        res = stitch_pair(img1, img2, cfg)
    except Exception as exc:                    # e.g. too few matches at ratio 0.5
        panel = np.full((720, VIEW_W, 3), 32, np.uint8)
        _put(panel, "No valid panorama for these parameters:", (30, 300),
             scale=0.8, color=(120, 200, 255))
        _put(panel, str(exc)[:110], (30, 345), scale=0.65)
        _put(panel, "(try a larger ratio threshold or a smaller RANSAC threshold)",
             (30, 385), scale=0.55, color=(180, 180, 180))
        return panel, None

    p1, p2 = res["match_points1"], res["match_points2"]
    mask = res["inlier_mask"]
    base = np.hstack([img1, img2]).copy()
    w = img1.shape[1]
    for i in range(len(p1)):
        a, b = p1[i], p2[i]
        col = C_INLIER if mask[i] else C_OUTLIER
        cv2.line(base, (int(round(a[0])), int(round(a[1]))),
                 (int(round(b[0])) + w, int(round(b[1]))), col, 1, cv2.LINE_AA)
    match_panel = _resize_to_width(base, VIEW_W)

    pano_panel = _resize_to_width(res["panorama"], VIEW_W)
    m = res["metrics"]
    elapsed = time.time() - t0

    overlay = pano_panel.copy()
    cv2.rectangle(overlay, (0, 0), (VIEW_W, 62), (0, 0, 0), -1)
    pano_show = cv2.addWeighted(overlay, 0.6, pano_panel, 0.4, 0)
    line1 = ("ratio %.2f  |  RANSAC %.1f px  |  blend %s  |  gain %s  |  "
             "mutual %s  |  RootSIFT %s"
             % (cfg.ratio, cfg.ransac_threshold, cfg.blend,
                "on" if cfg.gain_compensation else "off",
                "on" if cfg.mutual_check else "off",
                "on" if cfg.use_rootsift else "off"))
    line2 = ("keypoints %d / %d   |   matches %d   |   inliers %d (%.1f %%)   |   "
             "err %.2f px   |   RANSAC iters %d   |   %.2f s"
             % (m["n_keypoints"][0], m["n_keypoints"][1], m["n_matches"],
                m["n_inliers"], 100.0 * m["inlier_ratio"],
                m["error"]["forward_inlier_mean_px"] or 0.0,
                m["ransac_iterations"], elapsed))
    _put(pano_show, line1, (12, 22), scale=0.5, color=(230, 230, 230))
    _put(pano_show, line2, (12, 48), scale=0.58, color=(80, 235, 255), thick=1)

    divider = np.full((DIVIDER, VIEW_W, 3), (46, 54, 68), np.uint8)
    view = np.vstack([match_panel, divider, pano_show])
    return view, res


def build_contact_sheet(images, out_path):
    """2x2 matrix: gain compensation x blending method on a darkened image 2."""
    img1, img2 = images[0], images[1]
    dark = np.clip(img2.astype(np.float32) * 0.60, 0, 255).astype(np.uint8)
    variants = [
        ("no gain  +  feather blend", dict(gain_compensation=False, blend="feather")),
        ("gain compensation  +  feather blend", dict(gain_compensation=True, blend="feather")),
        ("no gain  +  multi-band blend", dict(gain_compensation=False, blend="multiband")),
        ("gain compensation  +  multi-band blend", dict(gain_compensation=True, blend="multiband")),
    ]
    tiles = []
    for label, kw in variants:
        res = stitch_pair(img1, dark, StitchConfig(**kw))
        pano = res["panorama"]
        m = res["metrics"]
        w = res["warped_compensated"]
        ov = res["masks"][0] & res["masks"][1]
        diff = float(np.abs(w[0][ov].astype(np.float64) -
                            w[1][ov].astype(np.float64)).mean())
        thumb = _resize_to_width(pano, 480)
        bar = np.full((46, 480, 3), (30, 36, 48), np.uint8)
        _put(bar, label, (10, 19), scale=0.5, color=(255, 255, 255))
        _put(bar, "overlap |I1-I2| after = %.1f   |   %d x %d"
             % (diff, pano.shape[1], pano.shape[0]), (10, 38),
             scale=0.42, color=(170, 220, 255))
        tiles.append(np.vstack([bar, thumb]))
    # pad tiles to the same size
    th = max(t.shape[0] for t in tiles)
    tw = max(t.shape[1] for t in tiles)
    padded = []
    for t in tiles:
        pad = np.full((th, tw, 3), (16, 20, 27), np.uint8)
        pad[:t.shape[0], :t.shape[1]] = t
        padded.append(pad)
    gap = np.full((th, 6, 3), (16, 20, 27), np.uint8)
    row1 = np.hstack([padded[0], gap, padded[1]])
    row2 = np.hstack([padded[2], gap, padded[3]])
    hgap = np.full((6, row1.shape[1], 3), (16, 20, 27), np.uint8)
    sheet = np.vstack([row1, hgap, row2])
    write_image(out_path, sheet)
    print("contact sheet saved to", out_path, sheet.shape[1], "x", sheet.shape[0])


def make_config(ratio, thr, blend, gain, mutual, rootsift):
    return StitchConfig(
        ratio=float(max(50, ratio)) / 100.0,
        ransac_threshold=float(thr),
        blend="multiband" if blend else "feather",
        gain_compensation=bool(gain),
        mutual_check=bool(mutual),
        use_rootsift=bool(rootsift))


def run_gui(images):
    cv2.namedWindow("Controls", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Controls", 420, 260)
    cv2.createTrackbar("Lowe ratio x100", "Controls", 75, 95, lambda v: None)
    cv2.createTrackbar("RANSAC thr (px)", "Controls", 2, 10, lambda v: None)
    cv2.createTrackbar("blend 0=feather 1=multiband", "Controls", 1, 1, lambda v: None)
    cv2.createTrackbar("gain compensation", "Controls", 1, 1, lambda v: None)
    cv2.createTrackbar("mutual check", "Controls", 1, 1, lambda v: None)
    cv2.createTrackbar("RootSIFT", "Controls", 0, 1, lambda v: None)
    cv2.namedWindow("Panorama Demo", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Panorama Demo", 1030, 640)

    last = None
    view = None
    res = None
    demo_dir = os.path.join(ROOT, "results", "demo")
    print("Interactive demo ready. Drag sliders; press 's' to save, 'q' to quit.")
    while True:
        ratio = cv2.getTrackbarPos("Lowe ratio x100", "Controls")
        thr = max(1, cv2.getTrackbarPos("RANSAC thr (px)", "Controls"))
        blend = cv2.getTrackbarPos("blend 0=feather 1=multiband", "Controls")
        gain = cv2.getTrackbarPos("gain compensation", "Controls")
        mutual = cv2.getTrackbarPos("mutual check", "Controls")
        rootsift = cv2.getTrackbarPos("RootSIFT", "Controls")
        params = (ratio, thr, blend, gain, mutual, rootsift)
        if params != last:
            cfg = make_config(*params)
            view, res = render_view(images, cfg)
            last = params
            if res is not None:
                m = res["metrics"]
                print("ratio %.2f  ransac %.1f  %s  gain=%s  mutual=%s  rootsift=%s "
                      "-> %d matches, %d inliers (%.1f %%), %.2f px"
                      % (cfg.ratio, cfg.ransac_threshold, cfg.blend,
                         cfg.gain_compensation, cfg.mutual_check, cfg.use_rootsift,
                         m["n_matches"], m["n_inliers"], 100 * m["inlier_ratio"],
                         m["error"]["forward_inlier_mean_px"]))
            else:
                print("no valid homography for", params)
        if view is not None:
            cv2.imshow("Panorama Demo", view)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("s") and res is not None:
            os.makedirs(demo_dir, exist_ok=True)
            write_image(os.path.join(demo_dir, "snapshot_preview.png"), view)
            write_image(os.path.join(demo_dir, "snapshot_panorama.png"), res["panorama"])
            print("saved snapshot to", demo_dir)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs=2,
                    default=[os.path.join(ROOT, "data", "sse1.png"),
                             os.path.join(ROOT, "data", "sse2.png")])
    ap.add_argument("--preview", default=None,
                    help="render one preview image with default parameters and exit")
    ap.add_argument("--contact-sheet", default=None,
                    help="save the 2x2 gain x blending comparison sheet and exit")
    args = ap.parse_args()

    images = [read_image(args.images[0]), read_image(args.images[1])]

    if args.preview:
        cfg = StitchConfig()
        view, res = render_view(images, cfg)
        write_image(args.preview, view)
        print("preview saved to", args.preview)
        if res is not None:
            m = res["metrics"]
            print("keypoints %s  matches %d  inliers %d (%.1f %%)  err %.2f px"
                  % (m["n_keypoints"], m["n_matches"], m["n_inliers"],
                     100 * m["inlier_ratio"], m["error"]["forward_inlier_mean_px"]))
        return

    if args.contact_sheet:
        build_contact_sheet(images, args.contact_sheet)
        return

    run_gui(images)


if __name__ == "__main__":
    main()
