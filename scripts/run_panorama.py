#!/usr/bin/env python
"""Command line entry point: stitch two (or more) images into a panorama.

Examples
--------
    python scripts/run_panorama.py --images data/sse1.png data/sse2.png \\
        --out results/sse --tag sse

    python scripts/run_panorama.py --images a.png b.png c.png --out results/campus
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from imageio_utils import read_image, write_image          # noqa: E402
from matching import draw_matches                          # noqa: E402
from panorama import StitchConfig, stitch_many, stitch_pair  # noqa: E402
from sift_features import draw_keypoints                   # noqa: E402


def save_pair_figures(result, out_dir):
    """Save the keypoint / match / inlier / warped figures of a two-image stitch."""
    img1, img2 = result["_images"]
    os.makedirs(out_dir, exist_ok=True)

    k1 = draw_keypoints(img1, result["kp1"])
    k2 = draw_keypoints(img2, result["kp2"])
    write_image(os.path.join(out_dir, "fig_keypoints.png"), np.hstack([k1, k2]))

    write_image(os.path.join(out_dir, "fig_matches.png"),
                draw_matches(img1, result["kp1"], img2, result["kp2"],
                             result["matches"], max_draw=150))

    inl = [m for m, keep in zip(result["matches"], result["inlier_mask"]) if keep]
    write_image(os.path.join(out_dir, "fig_inliers.png"),
                draw_matches(img1, result["kp1"], img2, result["kp2"],
                             inl, max_draw=80))

    # the two warped images before blending (image 1 already aligned to image 2)
    warped = result["warped"]
    if len(warped) >= 2:
        write_image(os.path.join(out_dir, "fig_warped.png"),
                    np.hstack([warped[0], warped[1]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--tag", default=None)
    # SIFT / matching
    ap.add_argument("--n-features", type=int, default=0)
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--rootsift", action="store_true")
    ap.add_argument("--no-mutual", action="store_true")
    # RANSAC
    ap.add_argument("--ransac-threshold", type=float, default=2.0)
    ap.add_argument("--ransac-iters", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    # blending
    ap.add_argument("--blend", choices=["multiband", "feather"], default="multiband")
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--no-gain", action="store_true")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--crop-mode", choices=["bbox", "inscribed"], default="bbox",
                    help="bbox: bounding box of the valid region (default); "
                         "inscribed: largest rectangle without black corners")
    args = ap.parse_args()

    cfg = StitchConfig(
        n_features=args.n_features, ratio=args.ratio,
        use_rootsift=args.rootsift, mutual_check=not args.no_mutual,
        ransac_threshold=args.ransac_threshold, ransac_max_iters=args.ransac_iters,
        seed=args.seed, blend=args.blend, levels=args.levels,
        gain_compensation=not args.no_gain, crop=not args.no_crop,
        crop_mode=args.crop_mode)

    images = [read_image(p) for p in args.images]
    tag = args.tag or os.path.splitext(os.path.basename(args.images[0]))[0]
    out_dir = os.path.join(args.out, tag)

    if len(images) == 2:
        result = stitch_pair(images[0], images[1], cfg)
        result["_images"] = images
        save_pair_figures(result, out_dir)
    else:
        result = stitch_many(images, cfg)
        for i, feat in enumerate(result["features"]):
            write_image(os.path.join(out_dir, "fig_keypoints_%d.png" % i),
                        draw_keypoints(images[i], feat["keypoints"]))
        for i, (m, r) in enumerate(result["pairs"]):
            inl = [mm for mm, keep in zip(m["matches"], r["inlier_mask"]) if keep]
            write_image(os.path.join(out_dir, "fig_inliers_%d_%d.png" % (i, i + 1)),
                        draw_matches(images[i], result["features"][i]["keypoints"],
                                     images[i + 1], result["features"][i + 1]["keypoints"],
                                     inl, max_draw=80))

    write_image(os.path.join(out_dir, "panorama.png"), result["panorama"])
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result["metrics"], f, ensure_ascii=False, indent=2)

    m = result["metrics"]
    print("images      :", len(images))
    if len(images) == 2:
        print("keypoints   :", m["n_keypoints"])
        print("matches     :", m["n_matches"])
        print("inliers     : %d / %d (%.1f %%)"
              % (m["n_inliers"], m["n_matches"], 100 * m["inlier_ratio"]))
        print("reproj err  : mean %.3f px (forward, inliers)"
              % m["error"]["forward_inlier_mean_px"])
        print("ransac iters:", m["ransac_iterations"])
        print("time        : %.2f s" % m["times_s"]["total"])
    else:
        for p in m["pairs"]:
            print("pair %d-%d   : %d matches, %d inliers (%.1f %%)"
                  % (p["i"], p["i"] + 1, p["n_matches"], p["n_inliers"],
                     100 * p["inlier_ratio"]))
    print("panorama    :", m["panorama_size"])
    print("saved to    :", out_dir)


if __name__ == "__main__":
    main()
