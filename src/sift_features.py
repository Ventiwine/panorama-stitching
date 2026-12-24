"""SIFT keypoint detection and local descriptor construction.

The project brief asks for the SIFT method for both interest-point detection
and descriptor construction (step 1 and step 2 of the classic panorama
pipeline).  OpenCV's implementation of Lowe's SIFT is used here:

* detection  : scale-space extrema of the Difference-of-Gaussians (DoG)
* descriptor : 128-dimensional histogram of oriented gradients, organised in
               4x4 location bins x 8 orientation bins, L2-normalised.
"""
import cv2
import numpy as np


def detect_and_describe(image,
                        n_features=0,
                        contrast_threshold=0.04,
                        edge_threshold=10.0,
                        sigma=1.6,
                        use_rootsift=False):
    """Detect SIFT keypoints and compute their descriptors.

    Parameters
    ----------
    image : np.ndarray
        Colour (BGR) or single-channel image.
    n_features : int
        Keep at most this many strongest keypoints (0 = keep all).
    contrast_threshold, edge_threshold, sigma : float
        SIFT parameters (Lowe's defaults).
    use_rootsift : bool
        If True, apply the RootSIFT normalisation (L1 then square-root) to the
        descriptors; this keeps the SIFT detector/descriptor but usually
        improves the matching score.

    Returns
    -------
    keypoints : list[cv2.KeyPoint]
    points : (N, 2) float32 array, keypoint coordinates (x, y)
    descriptors : (N, 128) float32 array
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    sift = cv2.SIFT_create(nfeatures=int(n_features),
                           contrastThreshold=contrast_threshold,
                           edgeThreshold=edge_threshold,
                           sigma=sigma)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) == 0:
        return [], np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)

    descriptors = descriptors.astype(np.float32)
    if use_rootsift:
        # RootSIFT: L1 normalise, then take the square root, then L2 normalise.
        descriptors /= (descriptors.sum(axis=1, keepdims=True) + 1e-7)
        descriptors = np.sqrt(descriptors)
        descriptors /= (np.linalg.norm(descriptors, axis=1, keepdims=True) + 1e-7)

    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    return keypoints, points, descriptors


def keypoint_statistics(keypoints, image_shape):
    """Report the distribution of keypoints (scale, near-border count).

    Returns a dictionary used in the report; it makes the "experiment" section
    a little more quantitative than just the number of keypoints.
    """
    if len(keypoints) == 0:
        return {"count": 0, "scale_mean": 0.0, "scale_median": 0.0,
                "scale_min": 0.0, "scale_max": 0.0, "near_border": 0}
    scales = np.array([kp.size for kp in keypoints], dtype=np.float64)
    h, w = image_shape[:2]
    xs = np.array([kp.pt[0] for kp in keypoints])
    ys = np.array([kp.pt[1] for kp in keypoints])
    near_border = int(np.sum((xs < 5) | (ys < 5) | (xs > w - 5) | (ys > h - 5)))
    return {
        "count": int(len(keypoints)),
        "scale_mean": float(scales.mean()),
        "scale_median": float(np.median(scales)),
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
        "near_border": near_border,
    }


def draw_keypoints(image, keypoints, max_draw=300, max_scale=30.0):
    """Draw keypoints (circle radius = keypoint scale, orientation shown).

    Keypoint scales can be very large (the largest SIFT blob on a 658x368
    image can exceed 100 px); the drawn radius is clipped to *max_scale* so
    that the figure stays readable.
    """
    kps = keypoints
    if len(kps) > max_draw:
        # keep the strongest ones so the figure stays readable
        order = np.argsort([kp.response for kp in kps])[::-1][:max_draw]
        kps = [kps[i] for i in order]
    kps = [cv2.KeyPoint(kp.pt[0], kp.pt[1], min(kp.size, max_scale),
                        kp.angle, kp.response, kp.octave, kp.class_id)
           for kp in kps]
    return cv2.drawKeypoints(image, kps, None,
                             color=(0, 255, 255),
                             flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
