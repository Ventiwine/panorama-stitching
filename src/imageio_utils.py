"""Unicode-safe image I/O helpers.

OpenCV's ``cv2.imread`` / ``cv2.imwrite`` do not accept non-ASCII paths on
Windows, so all reads and writes go through ``np.fromfile`` / ``np.tofile``.

``read_image`` also applies the EXIF orientation tag of phone photos (so a
portrait JPEG comes in upright instead of rotated), and ``decode_image_bytes``
decodes uploaded/encoded bytes the same way for the web app.
"""
import io
import os

import cv2
import numpy as np


def _exif_orientation(path_or_stream):
    """Return the EXIF orientation tag (1 = normal) or 1 on any failure."""
    try:
        from PIL import Image
        with Image.open(path_or_stream) as pil:
            exif = pil.getexif()
            if exif:
                return int(exif.get(0x0112, 1))
    except Exception:
        pass
    return 1


def apply_exif_orientation(img, orientation):
    """Apply an EXIF orientation tag (2..8) to a decoded BGR image."""
    if orientation == 2:
        return cv2.flip(img, 1)
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(img, 0)
    if orientation == 5:
        return cv2.transpose(img)
    if orientation == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.transpose(img), -1)
    if orientation == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def read_image(path, flags=cv2.IMREAD_COLOR, apply_exif=True):
    """Read an image from *path* (supports Chinese / non-ASCII paths).

    With ``apply_exif=True`` (default) the EXIF orientation of JPEG / TIFF
    photos is applied, which matters for photos taken with a phone.
    """
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(path)
    decode_flags = flags
    if flags == cv2.IMREAD_COLOR:
        # Newer OpenCV (5.x) applies EXIF orientation inside imdecode, older
        # versions do not.  Ignore it there and apply the tag ourselves so the
        # behaviour is identical on every OpenCV version.
        decode_flags = flags | cv2.IMREAD_IGNORE_ORIENTATION
    img = cv2.imdecode(data, decode_flags)
    if img is None:
        raise ValueError("cannot decode image: %s" % path)
    if apply_exif and flags == cv2.IMREAD_COLOR:
        orientation = _exif_orientation(path)
        if orientation != 1:
            img = apply_exif_orientation(img, orientation)
    return img


def decode_image_bytes(data, apply_exif=True):
    """Decode an uploaded/encoded image (bytes) into a BGR array.

    Pillow is used first because it applies the EXIF orientation of phone
    photos; OpenCV is the fallback for anything Pillow cannot open.
    """
    try:
        from PIL import Image, ImageOps
        pil = Image.open(io.BytesIO(data))
        if apply_exif:
            pil = ImageOps.exif_transpose(pil)
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cannot decode image data")
        return img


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
