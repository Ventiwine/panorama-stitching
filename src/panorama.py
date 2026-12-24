"""End-to-end panorama stitching pipeline (steps 1-5 in one place).

Two public entry points:
    stitch_pair(img1, img2, cfg)      -- classic two-image stitching
    stitch_many(images, cfg)          -- chain of pairwise homographies

Both return a dictionary with the panorama, the intermediate products
(keypoints, matches, homography, inlier mask, warped images) and a ``metrics``
dictionary that the report / experiment scripts consume.
"""
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import cv2
import numpy as np

from homography import (apply_homography, ransac_homography, transform_summary)
from matching import match_descriptors, matches_to_arrays
from sift_features import detect_and_describe, keypoint_statistics
from warp_blend import (apply_gains, blend, compute_canvas, crop_to_content,
                        gain_compensation, warp_perspective, warp_valid_mask)


@dataclass
class StitchConfig:
    """All tunable parameters of the pipeline."""
    # --- SIFT ---
    n_features: int = 0
    contrast_threshold: float = 0.04
    edge_threshold: float = 10.0
    sigma: float = 1.6
    use_rootsift: bool = False
    # --- matching ---
    ratio: float = 0.75
    mutual_check: bool = True
    # --- RANSAC ---
    ransac_threshold: float = 2.0
    ransac_max_iters: int = 5000
    ransac_confidence: float = 0.999
    seed: int = 0
    # --- blending ---
    gain_compensation: bool = True
    blend: str = "multiband"          # "multiband" or "feather"
    levels: int = 5
    crop: bool = True


def _detect(image, cfg):
    t0 = time.time()
    kp, pts, des = detect_and_describe(
        image, n_features=cfg.n_features,
        contrast_threshold=cfg.contrast_threshold,
        edge_threshold=cfg.edge_threshold, sigma=cfg.sigma,
        use_rootsift=cfg.use_rootsift)
    return {"keypoints": kp, "points": pts, "descriptors": des,
            "stats": keypoint_statistics(kp, image.shape),
            "seconds": time.time() - t0}


def _match_pair(feats1, feats2, cfg):
    t0 = time.time()
    matches = match_descriptors(feats1["descriptors"], feats2["descriptors"],
                                ratio=cfg.ratio, mutual_check=cfg.mutual_check)
    p1, p2 = matches_to_arrays(feats1["points"], feats2["points"], matches)
    return {"matches": matches, "points1": p1, "points2": p2,
            "seconds": time.time() - t0}


def _estimate_homography(match_res, cfg):
    t0 = time.time()
    res = ransac_homography(match_res["points1"], match_res["points2"],
                            threshold=cfg.ransac_threshold,
                            max_iters=cfg.ransac_max_iters,
                            confidence=cfg.ransac_confidence, seed=cfg.seed)
    stats = transform_summary(res["H"], match_res["points1"], match_res["points2"],
                              res["inlier_mask"])
    res["stats"] = stats
    res["seconds"] = time.time() - t0
    return res


def _warp_and_blend(images, homographies, cfg):
    """Warp all images into the common frame, compensate exposure and blend."""
    t0 = time.time()
    sizes = [(im.shape[1], im.shape[0]) for im in images]
    T, canvas = compute_canvas(homographies, sizes)
    globals_H = [T @ H for H in homographies]

    warped, masks = [], []
    for img, H in zip(images, globals_H):
        warped.append(warp_perspective(img, H, canvas))
        masks.append(warp_valid_mask(img.shape, H, canvas))

    gains_used = [np.ones(3)] * len(images)
    images_used = warped
    if cfg.gain_compensation and len(images) > 1:
        gains_used = gain_compensation(warped, masks)
        images_used = apply_gains(warped, gains_used)

    valid = np.zeros(canvas[::-1], dtype=bool)
    for m in masks:
        valid |= m

    blended, _ = blend(images_used, masks, method=cfg.blend, levels=cfg.levels)
    offset = (0, 0)
    if cfg.crop:
        blended, offset = crop_to_content(blended, valid, margin=2)
        valid = valid[offset[1]:offset[1] + blended.shape[0],
                      offset[0]:offset[0] + blended.shape[1]]

    return {
        "panorama": blended,
        "warped": warped,
        "warped_compensated": images_used,
        "masks": masks,
        "gains": gains_used,
        "canvas": canvas,
        "translation": T,
        "homographies_global": globals_H,
        "offset": offset,
        "valid_mask": valid,
        "seconds": time.time() - t0,
    }


def stitch_pair(img1, img2, cfg: Optional[StitchConfig] = None):
    """Stitch two images; image 1 is warped into the coordinate frame of image 2."""
    cfg = cfg or StitchConfig()
    t_start = time.time()

    f1 = _detect(img1, cfg)
    f2 = _detect(img2, cfg)
    m = _match_pair(f1, f2, cfg)
    if len(m["matches"]) < 4:
        raise RuntimeError("too few matches (%d)" % len(m["matches"]))
    r = _estimate_homography(m, cfg)
    H = r["H"]

    # image 2 defines the reference frame: H2 = I, H1 = H (1 -> 2)
    wb = _warp_and_blend([img1, img2], [H, np.eye(3)], cfg)

    metrics = {
        "n_keypoints": [f1["stats"]["count"], f2["stats"]["count"]],
        "keypoint_stats": [f1["stats"], f2["stats"]],
        "n_matches": len(m["matches"]),
        "n_inliers": int(r["n_inliers"]),
        "inlier_ratio": float(r["n_inliers"]) / max(1, len(m["matches"])),
        "ransac_threshold_px": cfg.ransac_threshold,
        "ransac_iterations": int(r["iterations"]),
        "error": r["stats"],
        "homography": H.tolist(),
        "canvas": list(wb["canvas"]),
        "panorama_size": [wb["panorama"].shape[1], wb["panorama"].shape[0]],
        "gains": [g.tolist() for g in wb["gains"]],
        "times_s": {
            "detect": f1["seconds"] + f2["seconds"],
            "match": m["seconds"],
            "ransac": r["seconds"],
            "warp_blend": wb["seconds"],
            "total": time.time() - t_start,
        },
    }
    return {
        "cfg": asdict(cfg),
        "kp1": f1["keypoints"], "kp2": f2["keypoints"],
        "points1": f1["points"], "points2": f2["points"],
        "matches": m["matches"], "match_points1": m["points1"],
        "match_points2": m["points2"],
        "inlier_mask": r["inlier_mask"],
        "H": H,
        "panorama": wb["panorama"],
        "warped": wb["warped"],
        "warped_compensated": wb["warped_compensated"],
        "masks": wb["masks"],
        "metrics": metrics,
    }


def stitch_many(images, cfg: Optional[StitchConfig] = None, reference=None):
    """Stitch a sequence of images (left to right) with a chain of homographies.

    ``reference`` is the index of the image whose coordinate frame is used
    (default: the middle one, which keeps the projective distortion small).
    """
    cfg = cfg or StitchConfig()
    t_start = time.time()
    n = len(images)
    if n < 2:
        raise ValueError("need at least two images")
    if reference is None:
        reference = n // 2

    feats = [_detect(im, cfg) for im in images]
    pairs = []
    for i in range(n - 1):
        m = _match_pair(feats[i], feats[i + 1], cfg)
        r = _estimate_homography(m, cfg)
        pairs.append((m, r))

    # H_{i -> i+1} is r["H"]; chain them to the reference frame
    H_global = [np.eye(3) for _ in range(n)]
    for i in range(reference - 1, -1, -1):
        H_global[i] = H_global[i + 1] @ pairs[i][1]["H"]
    for i in range(reference, n - 1):
        H_global[i + 1] = H_global[i] @ np.linalg.inv(pairs[i][1]["H"])

    wb = _warp_and_blend(images, H_global, cfg)

    metrics = {
        "n_images": n,
        "reference_index": reference,
        "n_keypoints": [f["stats"]["count"] for f in feats],
        "pairs": [
            {"i": i, "n_matches": len(m["matches"]),
             "n_inliers": int(r["n_inliers"]),
             "inlier_ratio": float(r["n_inliers"]) / max(1, len(m["matches"])),
             "error": r["stats"],
             "ransac_iterations": int(r["iterations"])}
            for i, (m, r) in enumerate(pairs)],
        "canvas": list(wb["canvas"]),
        "panorama_size": [wb["panorama"].shape[1], wb["panorama"].shape[0]],
        "gains": [g.tolist() for g in wb["gains"]],
        "times_s": {"total": time.time() - t_start},
    }
    return {
        "cfg": asdict(cfg), "features": feats, "pairs": pairs,
        "H_global": H_global, "panorama": wb["panorama"],
        "warped": wb["warped"], "metrics": metrics,
    }
