#!/usr/bin/env python
"""Ablation / robustness experiments used in the report.

All results are written to results/experiments/*.json and a few figures to
results/experiments/*.png.

Experiments
-----------
1. ratio sweep          : Lowe ratio 0.60 ... 0.90
2. mutual check         : on / off
3. RootSIFT             : on / off
4. RANSAC threshold     : 1 ... 8 px
5. noise robustness     : Gaussian noise added to image 2
6. exposure compensation: image 2 darkened by 0.6, with / without gain comp.
7. blending             : feather vs. multi-band (same darkened pair)
8. multi-image chain    : three overlapping crops taken from the panorama
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from imageio_utils import read_image, write_image            # noqa: E402
from panorama import StitchConfig, stitch_many, stitch_pair  # noqa: E402

DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results", "experiments")


def run_pair(img1, img2, **kwargs):
    """Run the two-view pipeline and return a compact dict of numbers."""
    cfg = StitchConfig(**kwargs)
    try:
        res = stitch_pair(img1, img2, cfg)
    except Exception as e:                      # e.g. too few matches
        return {"error": str(e)}
    m = res["metrics"]
    return {
        "n_keypoints": m["n_keypoints"],
        "n_matches": m["n_matches"],
        "n_inliers": m["n_inliers"],
        "inlier_ratio": round(m["inlier_ratio"], 4),
        "reproj_mean_px": round(m["error"]["forward_inlier_mean_px"], 4)
        if m["error"]["forward_inlier_mean_px"] is not None else None,
        "ransac_iters": m["ransac_iterations"],
        "time_s": round(m["times_s"]["total"], 3),
        "panorama_size": m["panorama_size"],
    }, res


def main():
    os.makedirs(OUT, exist_ok=True)
    img1 = read_image(os.path.join(DATA, "sse1.png"))
    img2 = read_image(os.path.join(DATA, "sse2.png"))
    summary = {}

    # ---------------- 1. ratio sweep ----------------
    print("[1] ratio sweep ...")
    rows = []
    for r in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        m, _ = run_pair(img1, img2, ratio=r)
        m["ratio"] = r
        rows.append(m)
        print("   ratio %.2f -> %s matches, %s inliers" %
              (r, m.get("n_matches"), m.get("n_inliers")))
    summary["ratio_sweep"] = rows

    # ---------------- 2. mutual check ----------------
    print("[2] mutual check ...")
    rows = []
    for mutual in (True, False):
        m, _ = run_pair(img1, img2, mutual_check=mutual)
        m["mutual_check"] = mutual
        rows.append(m)
        print("   mutual=%s -> %s matches, %s inliers" % (mutual, m.get("n_matches"),
                                                          m.get("n_inliers")))
    summary["mutual_check"] = rows

    # ---------------- 3. RootSIFT ----------------
    print("[3] RootSIFT ...")
    rows = []
    for root in (False, True):
        m, _ = run_pair(img1, img2, use_rootsift=root)
        m["rootsift"] = root
        rows.append(m)
        print("   rootsift=%s -> %s matches, %s inliers" % (root, m.get("n_matches"),
                                                            m.get("n_inliers")))
    summary["rootsift"] = rows

    # ---------------- 4. RANSAC threshold ----------------
    print("[4] RANSAC threshold ...")
    rows = []
    for t in [1.0, 2.0, 3.0, 5.0, 8.0]:
        m, _ = run_pair(img1, img2, ransac_threshold=t)
        m["threshold_px"] = t
        rows.append(m)
        print("   threshold %.1f -> %s inliers, err %s" %
              (t, m.get("n_inliers"), m.get("reproj_mean_px")))
    summary["ransac_threshold"] = rows

    # ---------------- 5. noise robustness ----------------
    print("[5] noise robustness ...")
    rng = np.random.default_rng(0)
    rows = []
    for sigma in [0, 5, 10, 20, 30]:
        noisy = img2.astype(np.float32) + rng.normal(0, sigma, img2.shape)
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        m, _ = run_pair(img1, noisy)
        m["noise_sigma"] = sigma
        rows.append(m)
        print("   sigma %2d -> %s inliers" % (sigma, m.get("n_inliers")))
    summary["noise"] = rows

    # ---------------- 6. exposure compensation ----------------
    print("[6] exposure compensation ...")
    dark = np.clip(img2.astype(np.float32) * 0.60, 0, 255).astype(np.uint8)
    rows = []
    for gain in (True, False):
        m, res = run_pair(img1, dark, gain_compensation=gain)
        # how well do the two warped images agree inside the overlap?
        w = res["warped"]
        mask = res["masks"][0] & res["masks"][1]
        diff_before = np.abs(w[0][mask].astype(np.float64) - w[1][mask].astype(np.float64)).mean()
        wc = res["warped_compensated"]
        diff_after = np.abs(wc[0][mask].astype(np.float64) - wc[1][mask].astype(np.float64)).mean()
        m["gain_compensation"] = gain
        m["overlap_diff_before"] = round(float(diff_before), 2)
        m["overlap_diff_after"] = round(float(diff_after), 2)
        m["gains"] = res["metrics"]["gains"]
        rows.append(m)
        print("   gain=%s -> mean |I1-I2| in overlap: before %.2f, after %.2f"
              % (gain, diff_before, diff_after))
        write_image(os.path.join(OUT, "exposure_gain_%s.png" % gain),
                    res["panorama"])
    summary["exposure_compensation"] = rows

    # ---------------- 7. blending method ----------------
    print("[7] blending (no gain compensation, so the seam is visible) ...")
    for method in ("feather", "multiband"):
        _, res = run_pair(img1, dark, blend=method, gain_compensation=False)
        write_image(os.path.join(OUT, "blend_%s.png" % method), res["panorama"])
        # seam score: horizontal-gradient energy (lower = smoother transition)
        pano = res["panorama"].astype(np.float32)
        gx = np.abs(np.diff(pano, axis=1)).mean()
        summary.setdefault("blend", []).append(
            {"method": method, "gradient_energy": round(float(gx), 3)})
        print("   %s: gradient energy %.3f" % (method, gx))

    # ---------------- 8. multi-image chain (synthetic 3 views) ----------------
    print("[8] multi-image chain ...")
    pano = read_image(os.path.join(ROOT, "results", "sse", "panorama.png"))
    h, w = pano.shape[:2]
    third = w // 3
    crops = [pano[:, 0:2 * third],
             pano[:, third:2 * third + 60],
             pano[:, 2 * third: w]]
    res3 = stitch_many(crops, StitchConfig())
    write_image(os.path.join(OUT, "chain3_panorama.png"), res3["panorama"])
    summary["multi_image"] = {
        "n_images": 3,
        "crop_sizes": [[c.shape[1], c.shape[0]] for c in crops],
        "pairs": res3["metrics"]["pairs"],
        "panorama_size": res3["metrics"]["panorama_size"],
        "time_s": round(res3["metrics"]["times_s"]["total"], 2),
    }
    print("   3-view chain ->", res3["metrics"]["panorama_size"])

    with open(os.path.join(OUT, "experiments.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nSaved", os.path.join(OUT, "experiments.json"))


if __name__ == "__main__":
    main()
