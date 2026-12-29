"""End-to-end panorama stitching pipeline (steps 1-5 in one place).

Two public entry points:
    stitch_pair(img1, img2, cfg)      -- classic two-image stitching
    stitch_many(images, cfg)          -- chain of pairwise homographies

Both return a dictionary with the panorama, the intermediate products
(keypoints, matches, homography, inlier mask, warped images) and a ``metrics``
dictionary that the report / experiment scripts consume.
"""
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import cv2
import numpy as np

from homography import (apply_homography, ransac_homography, transform_summary)
from matching import match_descriptors, matches_to_arrays
from sift_features import detect_and_describe, keypoint_statistics
from warp_blend import (apply_gains, blend, compute_canvas, crop_to_content,
                        crop_to_inscribed, gain_compensation, warp_perspective,
                        warp_valid_mask)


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
    record_history: bool = False      # keep per-iteration RANSAC records
    # --- blending ---
    gain_compensation: bool = True
    blend: str = "multiband"          # "multiband" or "feather"
    levels: int = 5
    crop: bool = True
    crop_mode: str = "bbox"           # "bbox" or "inscribed" (no black corners)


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
                            confidence=cfg.ransac_confidence, seed=cfg.seed,
                            record_history=cfg.record_history)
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
        if cfg.crop_mode == "inscribed":
            blended, offset = crop_to_inscribed(blended, valid, margin=2)
        else:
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
        "ransac_history": r.get("history"),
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


# --------------------------------------------------------------------------
# Automatic ordering for an unordered set of photos
# --------------------------------------------------------------------------
def _pairwise_edges(feats, cfg, min_matches=8, min_inliers=8):
    """Match every pair of images and keep the geometrically verified pairs."""
    n = len(feats)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            m = _match_pair(feats[i], feats[j], cfg)
            if len(m["matches"]) < min_matches:
                continue
            try:
                r = _estimate_homography(m, cfg)
            except Exception:
                continue
            if r["n_inliers"] < min_inliers:
                continue
            edges.append({
                "i": i, "j": j,
                "n_matches": len(m["matches"]),
                "n_inliers": int(r["n_inliers"]),
                "inlier_ratio": float(r["n_inliers"]) / max(1, len(m["matches"])),
                "H": r["H"],
            })
    return edges


def _maximum_spanning_tree(n, edges):
    """Kruskal maximum spanning tree with edge weight = number of inliers."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree = []
    for e in sorted(edges, key=lambda e: e["n_inliers"], reverse=True):
        ra, rb = find(e["i"]), find(e["j"])
        if ra != rb:
            parent[ra] = rb
            tree.append(e)
            if len(tree) == n - 1:
                break
    return tree


def _tree_adjacency(n, tree):
    adj = {k: [] for k in range(n)}
    for e in tree:
        adj[e["i"]].append(e["j"])
        adj[e["j"]].append(e["i"])
    return adj


def _tree_diameter_path(n, tree):
    """Order the nodes along the longest path of the (tree) match graph."""
    adj = _tree_adjacency(n, tree)

    def farthest(start):
        dist = [-1] * n
        prev = [-1] * n
        dist[start] = 0
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    prev[v] = u
                    q.append(v)
        far = max(range(n), key=lambda k: dist[k])
        return far, prev

    a, _ = farthest(0)
    b, prev = farthest(a)
    path = []
    cur = b
    while cur != -1:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


def stitch_auto(images, cfg: Optional[StitchConfig] = None,
                min_matches=8, min_inliers=8):
    """Stitch an unordered set of overlapping photos into one panorama.

    1. SIFT features are computed for every image;
    2. every pair of images is matched and verified with RANSAC (an edge is
       kept when it has at least *min_inliers* inliers);
    3. a maximum spanning tree (weight = inliers) gives the adjacency, and the
       longest path of the tree gives the left-to-right image order;
    4. the ordered images are stitched with :func:`stitch_many`.

    The returned metrics contain ``auto_order`` (input indices in stitching
    order) and ``auto_order_edges`` (the verified pairwise links).  Errors are
    raised with an explanatory message when the images cannot be linked into
    a single chain (e.g. not enough overlap, or the match graph branches).
    """
    cfg = cfg or StitchConfig()
    n = len(images)
    if n < 2:
        raise ValueError("need at least two images")
    if n == 2:
        res = stitch_pair(images[0], images[1], cfg)
        res["auto_order"] = [0, 1]
        res["metrics"]["auto_order"] = [0, 1]
        res["metrics"]["auto_order_edges"] = [{
            "i": 0, "j": 1,
            "n_matches": res["metrics"]["n_matches"],
            "n_inliers": res["metrics"]["n_inliers"],
            "inlier_ratio": res["metrics"]["inlier_ratio"],
        }]
        return res

    feats = [_detect(im, cfg) for im in images]
    edges = _pairwise_edges(feats, cfg, min_matches=min_matches,
                            min_inliers=min_inliers)
    tree = _maximum_spanning_tree(n, edges)
    if len(tree) != n - 1:
        adj = _tree_adjacency(n, tree)
        seen = {0}
        q = deque([0])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        raise RuntimeError(
            "not enough overlap to link all images: %d of %d images form one "
            "group (each image should overlap its neighbour by roughly 30%% or "
            "more, with no disconnected picture)" % (len(seen), n))

    path = _tree_diameter_path(n, tree)
    if len(path) != n:
        raise RuntimeError(
            "the match graph branches instead of forming a chain (a central "
            "image matches several others): please pass the photos in capture "
            "order or select a linear subset")

    ordered = [images[k] for k in path]
    res = stitch_many(ordered, cfg)
    res["auto_order"] = path
    res["metrics"]["auto_order"] = path
    res["metrics"]["auto_chain"] = [[path[k], path[k + 1]]
                                    for k in range(len(path) - 1)]
    res["metrics"]["auto_order_edges"] = [{
        "i": e["i"], "j": e["j"],
        "n_matches": e["n_matches"],
        "n_inliers": e["n_inliers"],
        "inlier_ratio": e["inlier_ratio"],
    } for e in tree]
    return res
