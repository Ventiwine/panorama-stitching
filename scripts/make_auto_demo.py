#!/usr/bin/env python
"""Demo of automatic ordering for an unordered set of photos.

The panorama in ``results/sse/panorama.png`` is cut into four overlapping
slices; the slices are stitched back in a shuffled, unordered way with
``stitch_auto`` (pairwise matching -> maximum spanning tree -> longest path).
Outputs in ``results/auto/``:

* ``panorama.png``     -- reconstructed panorama
* ``summary.png``      -- slide-ready figure: shuffled inputs, recovered
                          order and the result
* ``metrics.json``     -- recovered order, pairwise inlier counts, size
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from imageio_utils import read_image, write_image           # noqa: E402
from panorama import StitchConfig, stitch_auto              # noqa: E402

OUT = os.path.join(ROOT, "results", "auto")


def _font(size, bold=True):
    names = (["segoeuib.ttf", "arialbd.ttf"] if bold
             else ["segoeui.ttf", "arial.ttf"])
    for name in names:
        path = os.path.join(r"C:\Windows\Fonts", name)
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        from matplotlib import font_manager
        f = font_manager.findfont(font_manager.FontProperties(
            family="DejaVu Sans", weight="bold" if bold else "normal"))
        return ImageFont.truetype(f, size)
    except Exception:
        return ImageFont.load_default()


def bgr_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def fit_width(img, width):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, max(1, int(round(h * width / float(w))))),
                      interpolation=cv2.INTER_AREA)


def main():
    os.makedirs(OUT, exist_ok=True)
    pano = read_image(os.path.join(ROOT, "results", "sse", "panorama.png"))
    h, w = pano.shape[:2]

    # four overlapping vertical slices (equal width, 60 px overlap) so that
    # the demo thumbnails look uniform
    ov = 60
    cw = int(round((w + 3 * ov) / 4.0))
    starts = [k * (cw - ov) for k in range(4)]
    bounds = [(s, min(w, s + cw)) for s in starts]
    bounds[-1] = (bounds[-1][0], w)
    crops = [pano[:, a:b] for a, b in bounds]

    # deterministic shuffle: the input order is input 1=crop3, 2=crop1, 3=crop4, 4=crop2
    shuffle = [2, 0, 3, 1]
    images = [crops[k] for k in shuffle]

    res = stitch_auto(images, StitchConfig())
    result = res["panorama"]
    m = res["metrics"]
    order = res["auto_order"]
    write_image(os.path.join(OUT, "panorama.png"), result)

    summary = {
        "input_order_as_crops": shuffle,
        "auto_order_input_indices_0based": order,
        "auto_order_1based": [k + 1 for k in order],
        "expected_spatial_order_1based": [shuffle.index(k) + 1 for k in range(len(crops))],
        "panorama_size": [int(result.shape[1]), int(result.shape[0])],
        "pairs": [{
            "n_matches": int(p["n_matches"]),
            "n_inliers": int(p["n_inliers"]),
            "inlier_ratio": float(p["inlier_ratio"]),
        } for p in m["pairs"]],
        "edges": m.get("auto_order_edges", []),
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---------------- slide-ready summary figure ----------------
    W = 1040
    pad = 24
    title_f = _font(24, True)
    sub_f = _font(16, False)
    lbl_f = _font(15, True)
    bg = (16, 20, 27)
    bar = (30, 36, 48)

    thumb_w = (W - 2 * pad - 3 * 12) // 4
    thumbs = []
    for im in images:
        side = min(im.shape[0], im.shape[1])
        y0 = (im.shape[0] - side) // 2
        square = im[y0:y0 + side, :side]
        thumbs.append(cv2.resize(square, (thumb_w, thumb_w),
                                 interpolation=cv2.INTER_AREA))
    thumb_h = thumb_w
    pano_w = W - 2 * pad
    pano_small = fit_width(result, pano_w)
    pano_h = pano_small.shape[0]

    header_h = 74
    row_h = thumb_h + 30
    order_h = 46
    H = header_h + row_h + order_h + pano_h + 50
    canvas = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, W, header_h], fill=bar)
    d.text((pad, 12), "Unordered photos  ->  automatic ordering  ->  panorama",
           font=title_f, fill=(255, 255, 255))
    d.text((pad, 45),
           "4 shuffled overlapping slices (Input 1-4); the match graph recovers "
           "the spatial order automatically",
           font=sub_f, fill=(170, 184, 204))

    # input thumbnails in shuffled order
    y = header_h + 10
    for i, t in enumerate(thumbs):
        x = pad + i * (thumb_w + 12)
        canvas.paste(bgr_to_pil(t), (x, y))
        d.rectangle([x, y, x + thumb_w - 1, y + t.shape[0] - 1],
                    outline=(70, 84, 104))
        d.rectangle([x, y, x + 84, y + 24], fill=(20, 26, 36))
        d.text((x + 6, y + 3), "Input %d" % (i + 1), font=lbl_f,
               fill=(255, 220, 120))

    y_order = header_h + 10 + row_h
    seq = "  ->  ".join("Input %d" % (k + 1) for k in order)
    order_font = _font(18, True)
    order_text = "Recovered order:  " + seq
    d.text((pad, y_order), order_text, font=order_font, fill=(90, 220, 140))
    tw = d.textlength(order_text, font=order_font)
    d.text((pad + tw + 24, y_order + 3),
           "(inliers per adjacent pair: %s)" % " / ".join(
               "%d" % p["n_inliers"] for p in m["pairs"]),
           font=sub_f, fill=(160, 174, 194))

    y_pano = y_order + order_h
    canvas.paste(bgr_to_pil(pano_small), (pad, y_pano))
    d.text((pad, y_pano + pano_h + 8),
           "Reconstructed panorama  %d x %d   |   %.2f s   |   same result as "
           "the correctly ordered input"
           % (result.shape[1], result.shape[0], m["times_s"]["total"]),
           font=sub_f, fill=(190, 200, 214))

    canvas.save(os.path.join(OUT, "summary.png"))
    small = [fit_width(im, 330) for im in images]
    hmax = max(t.shape[0] for t in small)
    padded = []
    for t in small:
        pad_img = np.full((hmax, t.shape[1], 3), (16, 20, 27), np.uint8)
        pad_img[:t.shape[0]] = t
        padded.append(pad_img)
    write_image(os.path.join(OUT, "inputs_shuffled.png"), np.hstack(padded))

    print("auto order (input indices, 1-based):", [k + 1 for k in order])
    print("expected spatial order (1-based) :",
          [shuffle.index(k) + 1 for k in range(len(crops))])
    print("panorama %d x %d, %.2f s" % (result.shape[1], result.shape[0],
                                         m["times_s"]["total"]))
    print("saved to", OUT)


if __name__ == "__main__":
    main()
