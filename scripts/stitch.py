#!/usr/bin/env python
"""One-command panorama tool for arbitrary photos.

Examples
--------
    # two photos
    python scripts/stitch.py left.jpg right.jpg -o panorama.png

    # several photos, any order (automatically ordered by the match graph)
    python scripts/stitch.py photos/*.jpg -o panorama.png

    # phone photos are downscaled to 1600 px for speed; keep full resolution
    # with --max-width 0, and crop away the black borders with --crop-mode inscribed
    python scripts/stitch.py a.jpg b.jpg c.jpg -o out.png --max-width 0 --crop-mode inscribed

The script applies EXIF orientation, resizes very large images (default max
side 1600 px), stitches two images with ``stitch_pair`` and three or more
images with ``stitch_auto`` (unordered input supported).  Errors are printed
as a one-line explanation instead of a traceback.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from imageio_utils import read_image, write_image           # noqa: E402
from panorama import (StitchConfig, stitch_auto, stitch_many, stitch_pair)  # noqa: E402


def resize_max_dim(img, max_dim):
    """Downscale so that the longer side is at most *max_dim* (0 = keep)."""
    if not max_dim or max_dim <= 0:
        return img
    h, w = img.shape[:2]
    scale = max_dim / float(max(h, w))
    if scale >= 1.0:
        return img
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser(
        description="Stitch arbitrary overlapping photos into a panorama.")
    ap.add_argument("images", nargs="+", help="two or more input photos")
    ap.add_argument("-o", "--output", default="panorama.png",
                    help="output image path (png/jpg, default panorama.png)")
    ap.add_argument("--auto-order", dest="auto_order", action="store_true",
                    default=None,
                    help="for 3+ images, find the order automatically (default)")
    ap.add_argument("--no-auto-order", dest="auto_order", action="store_false",
                    help="for 3+ images, assume the given order is left-to-right")
    ap.add_argument("--max-width", type=int, default=1600,
                    help="downscale input so the longer side is <= this "
                         "(0 = original resolution, default 1600)")
    ap.add_argument("--no-exif", action="store_true",
                    help="ignore the EXIF orientation tag of phone photos")
    # pipeline options (same meaning as in run_panorama.py)
    ap.add_argument("--crop-mode", choices=["bbox", "inscribed"], default="bbox")
    ap.add_argument("--blend", choices=["multiband", "feather"], default="multiband")
    ap.add_argument("--no-gain", action="store_true")
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--ransac-threshold", type=float, default=2.0)
    ap.add_argument("--no-mutual", action="store_true")
    ap.add_argument("--rootsift", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-metrics", default=None,
                    help="optional path for the metrics JSON")
    args = ap.parse_args()

    if len(args.images) < 2:
        ap.error("need at least two input images")

    t0 = time.time()
    try:
        images = [resize_max_dim(read_image(p, apply_exif=not args.no_exif),
                                 args.max_width)
                  for p in args.images]
    except Exception as exc:
        print("error: cannot read input image: %s" % exc, file=sys.stderr)
        return 1

    cfg = StitchConfig(
        ratio=args.ratio, ransac_threshold=args.ransac_threshold,
        mutual_check=not args.no_mutual, use_rootsift=args.rootsift,
        blend=args.blend, gain_compensation=not args.no_gain,
        crop_mode=args.crop_mode, seed=args.seed)

    n = len(images)
    order = None
    try:
        if n == 2:
            result = stitch_pair(images[0], images[1], cfg)
        elif args.auto_order is False:
            result = stitch_many(images, cfg)
        else:
            result = stitch_auto(images, cfg)
            order = result.get("auto_order")
    except Exception as exc:
        print("error: stitching failed: %s" % exc, file=sys.stderr)
        print("hint: photos must share enough overlap (about 30% or more) and "
              "show a mostly planar scene; try --ratio 0.8 or a larger "
              "--ransac-threshold.", file=sys.stderr)
        return 1

    try:
        write_image(args.output, result["panorama"])
    except Exception as exc:
        print("error: cannot write output: %s" % exc, file=sys.stderr)
        return 1

    m = result["metrics"]
    print("images      : %d" % n)
    if n == 2:
        print("keypoints   : %s" % m["n_keypoints"])
        print("matches     : %d" % m["n_matches"])
        print("inliers     : %d / %d (%.1f %%)"
              % (m["n_inliers"], m["n_matches"], 100 * m["inlier_ratio"]))
        print("reproj err  : %.3f px" % m["error"]["forward_inlier_mean_px"])
    else:
        if order is not None:
            print("auto order  : %s  (input indices, 1-based: %s)"
                  % (order, [k + 1 for k in order]))
        for p in m["pairs"]:
            print("pair %d-%d   : %d matches, %d inliers (%.1f %%)"
                  % (p["i"], p["i"] + 1, p["n_matches"], p["n_inliers"],
                     100 * p["inlier_ratio"]))
    print("panorama    : %d x %d" % (m["panorama_size"][0], m["panorama_size"][1]))
    print("time        : %.2f s" % (time.time() - t0))
    print("saved to    : %s" % args.output)

    if args.save_metrics:
        with open(args.save_metrics, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2, default=_json_default)
        print("metrics     : %s" % args.save_metrics)
    return 0


def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


if __name__ == "__main__":
    sys.exit(main())
