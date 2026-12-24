"""Unicode-safe image I/O helpers.

OpenCV's ``cv2.imread`` / ``cv2.imwrite`` do not accept non-ASCII paths on
Windows, so all reads and writes go through ``np.fromfile`` / ``np.tofile``.
"""
import os

import cv2
import numpy as np


def read_image(path, flags=cv2.IMREAD_COLOR):
    """Read an image from *path* (supports Chinese / non-ASCII paths)."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(path)
    return cv2.imdecode(data, flags)


def write_image(path, img):
    """Write an image to *path* (creates parent directories when needed)."""
    ext = os.path.splitext(path)[1] or ".png"
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError("cannot encode %s" % path)
    buf.tofile(path)
