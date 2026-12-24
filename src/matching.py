"""Descriptor matching (step 3 of the panorama pipeline).

Two images are linked through their SIFT descriptors:

* nearest neighbour search with the L2 distance (brute force, exact);
* Lowe's ratio test to reject ambiguous matches;
* optional mutual (cross-check) test: a match i <-> j is kept only if j is also
  the nearest neighbour of i in the other direction.
"""
import cv2
import numpy as np


def match_descriptors(desc1, desc2, ratio=0.75, mutual_check=True):
    """Match two descriptor sets and return (queryIdx, trainIdx, distance) triples."""
    if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
        return []

    bf = cv2.BFMatcher(cv2.NORM_L2)
    if len(desc1) < 2 or len(desc2) < 2:
        return []

    knn = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)

    if not good:
        return []

    if mutual_check:
        # best match from 2 -> 1
        rev = bf.match(desc2, desc1)
        best_rev = {m.queryIdx: m.trainIdx for m in rev}
        good = [m for m in good if best_rev.get(m.trainIdx, -1) == m.queryIdx]

    good.sort(key=lambda m: m.distance)
    return [(int(m.queryIdx), int(m.trainIdx), float(m.distance)) for m in good]


def matches_to_arrays(points1, points2, matches):
    """Convert match triples into two (N, 2) coordinate arrays."""
    if not matches:
        return (np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32))
    idx1 = np.array([m[0] for m in matches], dtype=np.int64)
    idx2 = np.array([m[1] for m in matches], dtype=np.int64)
    return points1[idx1], points2[idx2]


def draw_matches(img1, kp1, img2, kp2, matches, max_draw=200):
    """Draw matches between two images (side by side)."""
    if not matches:
        return np.hstack([img1, img2])
    dm = []
    for m in matches[:max_draw]:
        dm.append(cv2.DMatch(m[0], m[1], 0, m[2]))
    return cv2.drawMatches(img1, kp1, img2, kp2, dm, None,
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
