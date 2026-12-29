"""Robust homography estimation (step 4 of the panorama pipeline).

The homography H maps points of image 1 to image 2:  x2 ~ H x1.

Implementation follows the lectures:
  1. Hartley normalisation of the point sets;
  2. normalised DLT (SVD of the 2N x 9 system) for the 8-DOF homography;
  3. RANSAC with the *bidirectional* transfer error as the inlier criterion
     (the same criterion as the course's ``ransacfithomography.m``);
  4. Levenberg-Marquardt refinement of H on all inliers.
"""
import numpy as np
from scipy.optimize import least_squares


# --------------------------------------------------------------------------
# Projective geometry helpers
# --------------------------------------------------------------------------
def homogeneous(points):
    pts = np.asarray(points, dtype=np.float64)
    return np.hstack([pts, np.ones((len(pts), 1))])


def apply_homography(H, points):
    """Apply H to (N, 2) points and return (N, 2) cartesian coordinates."""
    pts = homogeneous(points) @ np.asarray(H, dtype=np.float64).T
    return pts[:, :2] / pts[:, 2:3]


def normalise_points(points):
    """Hartley normalisation: centroid -> origin, mean distance -> sqrt(2)."""
    pts = np.asarray(points, dtype=np.float64)
    centroid = pts.mean(axis=0)
    mean_dist = np.sqrt(((pts - centroid) ** 2).sum(axis=1)).mean()
    scale = np.sqrt(2.0) / max(mean_dist, 1e-12)
    T = np.array([[scale, 0.0, -scale * centroid[0]],
                  [0.0, scale, -scale * centroid[1]],
                  [0.0, 0.0, 1.0]])
    return T, (pts - centroid) * scale


def dlt_homography(src, dst):
    """Normalised direct linear transform: dst ~ H * src."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4:
        raise ValueError("at least 4 point pairs are required")

    T1, s = normalise_points(src)
    T2, d = normalise_points(dst)
    n = len(src)
    A = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = s[i]
        u, v = d[i]
        A[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]
        A[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]
    _, _, vt = np.linalg.svd(A)
    h = vt[-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ h @ T1
    if abs(H[2, 2]) < 1e-12:
        raise np.linalg.LinAlgError("degenerate homography")
    return H / H[2, 2]


def forward_error(H, src, dst):
    """Euclidean reprojection error ||H x1 - x2|| in pixels."""
    proj = apply_homography(H, src)
    return np.linalg.norm(proj - np.asarray(dst, dtype=np.float64), axis=1)


def bidirectional_error(H, src, dst):
    """Bidirectional transfer error: ||Hx1 - x2||^2 + ||H^-1 x2 - x1||^2."""
    H = np.asarray(H, dtype=np.float64)
    e1 = apply_homography(H, src) - np.asarray(dst, dtype=np.float64)
    e2 = apply_homography(np.linalg.inv(H), dst) - np.asarray(src, dtype=np.float64)
    return (e1 ** 2).sum(axis=1) + (e2 ** 2).sum(axis=1)


def refine_homography(H, src, dst, loss="linear"):
    """Levenberg-Marquardt refinement of H (8 parameters, h33 fixed to 1)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    p0 = np.asarray(H, dtype=np.float64).ravel()[:8] / H[2, 2]

    def unpack(p):
        return np.array([[p[0], p[1], p[2]],
                         [p[3], p[4], p[5]],
                         [p[6], p[7], 1.0]])

    def residuals(p):
        return (apply_homography(unpack(p), src) - dst).ravel()

    method = "lm" if loss == "linear" else "trf"
    sol = least_squares(residuals, p0, method=method, loss=loss,
                        xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=3000)
    return unpack(sol.x)


def _is_degenerate(pts):
    """True when three of the four sampled points are (almost) collinear."""
    if len(pts) < 4:
        return True
    area = 0.0
    for i in range(4):
        a = pts[i]
        b = pts[(i + 1) % 4]
        c = pts[(i + 2) % 4]
        area = max(area, abs((b[0] - a[0]) * (c[1] - a[1]) -
                             (c[0] - a[0]) * (b[1] - a[1])) * 0.5)
    return area < 1e-3


def ransac_homography(src, dst, threshold=2.0, max_iters=5000,
                      confidence=0.999, seed=0, min_inliers=8,
                      record_history=False):
    """Estimate H with RANSAC using the bidirectional transfer error.

    Parameters
    ----------
    threshold : float
        Inlier threshold in pixels *per direction*, i.e. a pair is an inlier
        when the bidirectional squared error is below threshold^2 (sum of the
        two squared distances).  ``threshold=2.0`` matches the course's
        ``ransacfithomography(pp1Homo, pp2Homo, 2.0)``.
    record_history : bool
        If True, also return a ``history`` list with one entry per RANSAC
        iteration (sampled indices, candidate homography, inlier count).  It
        is only used for visualisation (see ``scripts/make_animation.py``) and
        does not change the estimation itself.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < 4:
        raise ValueError("not enough matches for RANSAC (%d)" % n)

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(n, dtype=bool)
    best_h = None
    best_count = 0
    iterations = 0
    needed = max_iters
    history = []

    while iterations < needed and iterations < max_iters:
        iterations += 1
        idx = rng.choice(n, 4, replace=False)
        if _is_degenerate(src[idx]):
            continue
        try:
            h = dlt_homography(src[idx], dst[idx])
        except (np.linalg.LinAlgError, ValueError):
            continue
        if not np.all(np.isfinite(h)):
            continue
        err = bidirectional_error(h, src, dst)
        mask = err < threshold ** 2
        count = int(mask.sum())
        if record_history:
            history.append({
                "iteration": iterations,
                "sample": idx.tolist(),
                "n_inliers": count,
                "is_best": bool(count > best_count),
                "H": h.tolist(),
            })
        if count > best_count:
            best_count, best_mask, best_h = count, mask, h
            w = count / float(n)
            if w > 0.0:
                # adaptive number of iterations
                prob = 1.0 - w ** 4
                if prob > 1e-12:
                    need = np.log(1.0 - confidence) / np.log(max(prob, 1e-12))
                    needed = int(min(max(need, 50), max_iters))

    if best_h is None or best_count < min_inliers:
        raise RuntimeError("RANSAC failed to find a valid homography "
                           "(best inliers: %d / %d)" % (best_count, n))

    # final least-squares fit on all inliers + LM refinement
    H = dlt_homography(src[best_mask], dst[best_mask])
    H = refine_homography(H, src[best_mask], dst[best_mask])
    err = bidirectional_error(H, src, dst)
    mask = err < threshold ** 2
    result = {
        "H": H,
        "inlier_mask": mask,
        "n_inliers": int(mask.sum()),
        "n_matches": n,
        "iterations": iterations,
        "threshold_px": threshold,
    }
    if record_history:
        result["history"] = history
    return result


def transform_summary(H, src, dst, inlier_mask=None):
    """Report forward and bidirectional errors for a fitted H."""
    info = {
        "forward_inlier_mean_px": None,
        "forward_inlier_median_px": None,
        "bidirectional_inlier_mean_px": None,
    }
    if inlier_mask is not None and inlier_mask.sum() > 0:
        src_i = np.asarray(src)[inlier_mask]
        dst_i = np.asarray(dst)[inlier_mask]
        err = forward_error(H, src_i, dst_i)
        info["forward_inlier_mean_px"] = float(err.mean())
        info["forward_inlier_median_px"] = float(np.median(err))
        err_b = np.sqrt(bidirectional_error(H, src_i, dst_i))
        info["bidirectional_inlier_mean_px"] = float(err_b.mean())
    return info
