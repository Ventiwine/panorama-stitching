"""Warping, exposure compensation and blending (step 5 of the panorama pipeline).

After the homographies are known, every image is warped into a common
(panorama) coordinate frame and the pieces are blended:

* gain compensation  : per-image, per-channel multiplicative gain, estimated
                       from the overlapping regions (Brown & Lowe, 2007);
* feather blending   : distance-transform weights, good and fast baseline;
* multi-band blending: Laplacian-pyramid weights, removes visible seams and
                       handles small residual misalignment / exposure steps.
"""
import cv2
import numpy as np

from homography import apply_homography


# --------------------------------------------------------------------------
# Canvas / warping
# --------------------------------------------------------------------------
def compute_canvas(homographies, image_sizes, margin=0):
    """Find a canvas that contains every warped image.

    Returns
    -------
    T : (3, 3) translation that maps current panorama coordinates into the
        shifted canvas (so that all coordinates are >= 0);
    size : (width, height) of the canvas.
    """
    corners = []
    order = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for H, (w, h) in zip(homographies, image_sizes):
        pts = np.array([[x * w, y * h] for x, y in order], dtype=np.float64)
        corners.append(apply_homography(H, pts))
    all_pts = np.vstack(corners)
    x_min = int(np.floor(all_pts[:, 0].min())) - margin
    y_min = int(np.floor(all_pts[:, 1].min())) - margin
    x_max = int(np.ceil(all_pts[:, 0].max())) + margin
    y_max = int(np.ceil(all_pts[:, 1].max())) + margin
    T = np.array([[1.0, 0.0, -x_min],
                  [0.0, 1.0, -y_min],
                  [0.0, 0.0, 1.0]])
    return T, (max(1, x_max - x_min), max(1, y_max - y_min))


def warp_perspective(img, H, size):
    """Warp *img* with H into an image of *size* = (width, height)."""
    return cv2.warpPerspective(img, H, size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def warp_valid_mask(shape, H, size):
    """Boolean mask of the pixels of the warped image that are inside the source."""
    mask = np.full((shape[0], shape[1]), 255, dtype=np.uint8)
    warped = cv2.warpPerspective(mask, H, size, flags=cv2.INTER_NEAREST)
    return warped > 127


# --------------------------------------------------------------------------
# Exposure / gain compensation
# --------------------------------------------------------------------------
def gain_compensation(images, valid_masks, prior_weight=1.0):
    """Estimate one gain per image and per channel from the overlaps.

    For every pair (i, j) with overlap we minimise
        sum_p (g_i I_i(p) - g_j I_j(p))^2
    which gives the linear constraints  g_i * sum(I_i^2) - g_j * sum(I_i I_j) = 0
    and the mirrored one.  A weak prior g_i ~ 1 keeps the system well posed.
    """
    n = len(images)
    if n < 2:
        return [np.ones(3, dtype=np.float64) for _ in images]

    H, W = images[0].shape[:2]
    gains = []
    for c in range(3):
        rows = []
        rhs = []
        for i in range(n):
            for j in range(i + 1, n):
                ov = valid_masks[i] & valid_masks[j]
                if not ov.any():
                    continue
                a = images[i][..., c][ov].astype(np.float64)
                b = images[j][..., c][ov].astype(np.float64)
                s_ii, s_ij, s_jj = (a * a).sum(), (a * b).sum(), (b * b).sum()
                if abs(s_ii) < 1e-9 or abs(s_jj) < 1e-9:
                    continue
                row = np.zeros(n)
                row[i] = s_ii
                row[j] = -s_ij
                rows.append(row)
                rhs.append(0.0)
                row = np.zeros(n)
                row[i] = -s_ij
                row[j] = s_jj
                rows.append(row)
                rhs.append(0.0)
        # prior: g_i ~ 1
        for i in range(n):
            row = np.zeros(n)
            row[i] = prior_weight * 255.0
            rows.append(row)
            rhs.append(prior_weight * 255.0)

        A = np.array(rows, dtype=np.float64)
        b = np.array(rhs, dtype=np.float64)
        g, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        g[g <= 0] = 1.0
        # Overall scale is arbitrary: fix the geometric mean of the gains to 1
        # so the bright and the dark image are adjusted symmetrically (dividing
        # by the maximum instead would dim the bright image down to the dark
        # one and make the whole panorama unnecessarily dark).
        g = g / np.exp(np.mean(np.log(g)))
        gains.append(g)
    gains = np.array(gains)                  # (3, n): one row per colour channel
    return [gains[:, i] for i in range(n)]   # per image: (R, G, B) gains


def apply_gains(images, gains):
    """Multiply each image by its per-channel gain (clipped to 0..255)."""
    out = []
    for img, g in zip(images, gains):
        f = img.astype(np.float32) * np.asarray(g, dtype=np.float32)[None, None, :]
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    return out


# --------------------------------------------------------------------------
# Blending
# --------------------------------------------------------------------------
def feather_weights(valid_masks):
    """Distance-transform based weights: 1 in the image centre, 0 at its border."""
    weights = []
    for m in valid_masks:
        dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        weights.append(dist.astype(np.float32))
    total = np.sum(weights, axis=0)
    total[total <= 1e-6] = 1.0
    return [w / total for w in weights]


def blend_feather(images, weights):
    """Linear (feathered) blend."""
    out = np.zeros(images[0].shape, dtype=np.float32)
    for img, w in zip(images, weights):
        out += img.astype(np.float32) * w[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _gaussian_pyramid(img, levels):
    pyr = [img.astype(np.float32)]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def blend_multiband(images, weights, levels=5):
    """Laplacian-pyramid blending (Burt & Adelson), with normalised weights."""
    h, w = images[0].shape[:2]
    max_levels = int(np.floor(np.log2(min(h, w)))) - 1
    levels = int(max(2, min(levels, max_levels)))

    gp_img = [_gaussian_pyramid(im, levels) for im in images]
    gp_w = [_gaussian_pyramid(w, levels) for w in weights]

    # Laplacian pyramids (last level is the residual Gaussian)
    lap = []
    for gp in gp_img:
        L = []
        for l in range(levels - 1):
            up = cv2.pyrUp(gp[l + 1], dstsize=(gp[l].shape[1], gp[l].shape[0]))
            L.append(gp[l] - up)
        L.append(gp[-1])
        lap.append(L)

    # blend every level
    blended = []
    for l in range(levels):
        num = np.zeros_like(lap[0][l])
        den = np.zeros(lap[0][l].shape[:2], dtype=np.float32)
        for i in range(len(images)):
            wi = gp_w[i][l]
            num += lap[i][l] * wi[..., None]
            den += wi
        den[den <= 1e-6] = 1.0
        blended.append(num / den[..., None])

    # reconstruct
    out = blended[-1]
    for l in range(levels - 2, -1, -1):
        out = blended[l] + cv2.pyrUp(out, dstsize=(blended[l].shape[1],
                                                   blended[l].shape[0]))
    return np.clip(out, 0, 255).astype(np.uint8)


def blend(images, valid_masks, method="multiband", levels=5):
    """Blend warped images with the requested method."""
    weights = feather_weights(valid_masks)
    if method == "feather":
        out = blend_feather(images, weights)
    else:
        out = blend_multiband(images, weights, levels=levels)
    return out, weights


# --------------------------------------------------------------------------
# Cropping
# --------------------------------------------------------------------------
def crop_to_content(image, valid_mask, margin=2):
    """Crop black borders: keep the bounding box of the valid (blended) region."""
    ys, xs = np.where(valid_mask)
    if len(xs) == 0:
        return image, (0, 0)
    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(image.shape[1], int(xs.max()) + 1 + margin)
    y1 = min(image.shape[0], int(ys.max()) + 1 + margin)
    return image[y0:y1, x0:x1], (x0, y0)


def largest_inscribed_rectangle(mask):
    """Largest axis-aligned rectangle fully inside a boolean mask.

    Classic "maximal rectangle in a binary matrix" algorithm: for every row
    the consecutive run heights are updated and the largest rectangle in the
    histogram is found with a monotonic stack.  Runs in O(H * W).

    Returns
    -------
    (x0, y0, x1, y1) in pixel coordinates (x1 / y1 exclusive), or None if
    the mask is empty.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        return None
    h, w = mask.shape
    heights = np.zeros(w, dtype=np.int32)
    best_area = 0
    best_box = None
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        # largest rectangle in the current histogram
        stack = []          # (start_x, height)
        for x in range(w + 1):
            cur = int(heights[x]) if x < w else 0
            start = x
            while stack and stack[-1][1] > cur:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best_area:
                    best_area = area
                    best_box = (sx, y - sh + 1, x, y + 1)
                start = sx
            if not stack or stack[-1][1] < cur:
                stack.append((start, cur))
    if best_box is None:
        return None
    # tighten the box to the exact non-empty extent (the last row/column may
    # extend past the rectangle when the histogram was flushed)
    x0, y0, x1, y1 = best_box
    x1 = min(x1, w)
    y1 = min(y1, h)
    return int(x0), int(y0), int(x1), int(y1)


def crop_to_inscribed(image, valid_mask, margin=0):
    """Crop to the largest rectangle that contains no black border pixels.

    Unlike ``crop_to_content`` (bounding box, which keeps the black wedges
    left by the perspective warp inside the rectangle), every pixel of the
    returned crop is covered by at least one image.  The price is that some
    content near the corners is discarded, so it is an option
    (``crop_mode="inscribed"``) rather than the default.
    """
    box = largest_inscribed_rectangle(valid_mask)
    if box is None:
        return image, (0, 0)
    x0, y0, x1, y1 = box
    x0 = max(0, x0 + margin)
    y0 = max(0, y0 + margin)
    x1 = min(image.shape[1], x1 - margin)
    y1 = min(image.shape[0], y1 - margin)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return image, (0, 0)
    return image[y0:y1, x0:x1], (x0, y0)
