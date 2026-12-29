#!/usr/bin/env python
"""Build presentation animations of the whole stitching pipeline.

Outputs (all in ``results/animation/`` by default):

* ``pipeline_demo.gif``       -- animated walk-through of steps 1-5
* ``pipeline_demo.mp4``       -- the same animation as MP4 (for PowerPoint)
* ``pipeline_storyboard.png`` -- 6 key frames as a static storyboard

The animation is generated from real results of the pipeline (no hand-made
numbers): SIFT keypoints, ratio-test matches, the recorded RANSAC iterations,
the homography warp morph, gain compensation on a darkened image and the
final multi-band panorama.
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from homography import bidirectional_error                      # noqa: E402
from imageio_utils import read_image, write_image               # noqa: E402
from panorama import StitchConfig, stitch_pair                  # noqa: E402
from sift_features import draw_keypoints                        # noqa: E402
from warp_blend import compute_canvas, warp_perspective, warp_valid_mask  # noqa: E402

# --------------------------------------------------------------------------
# frame layout constants
# --------------------------------------------------------------------------
W, H = 960, 600
TOP = 46          # caption bar height
BOTTOM = 566      # content ends here; bottom bar below
BG = (16, 20, 27)
BAR = (30, 36, 48)

# BGR colours (OpenCV)
C_INLIER = (70, 220, 70)
C_OUTLIER = (70, 70, 225)
C_MATCH = (0, 200, 255)
C_SAMPLE = (0, 220, 255)


def _font(size, bold=True):
    names = (["segoeuib.ttf", "arialbd.ttf"] if bold
             else ["segoeui.ttf", "arial.ttf"])
    for name in names:
        for base in (r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu"):
            path = os.path.join(base, name)
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
    # last resort: DejaVu bundled with matplotlib (works everywhere)
    try:
        from matplotlib import font_manager
        f = font_manager.findfont(font_manager.FontProperties(
            family="DejaVu Sans", weight="bold" if bold else "normal"))
        return ImageFont.truetype(f, size)
    except Exception:
        return ImageFont.load_default()


F_TITLE = _font(21, bold=True)
F_SUB = _font(15, bold=False)


def bgr_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def compose(content_bgr, caption, sub=None):
    """Letterbox *content_bgr* onto the fixed-size frame with caption bars."""
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, TOP], fill=BAR)
    draw.text((18, (TOP - F_TITLE.size) // 2 - 2), caption, font=F_TITLE,
              fill=(255, 255, 255))
    draw.rectangle([0, BOTTOM, W, H], fill=BAR)
    if sub:
        draw.text((18, BOTTOM + 7), sub, font=F_SUB, fill=(200, 208, 220))

    ch, cw = content_bgr.shape[:2]
    avail_w, avail_h = W - 16, BOTTOM - TOP - 8
    scale = min(1.0, avail_w / float(cw), avail_h / float(ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    small = cv2.resize(content_bgr, (nw, nh), interpolation=interp)
    x = (W - nw) // 2
    y = TOP + (BOTTOM - TOP - nh) // 2
    canvas.paste(bgr_to_pil(small), (x, y))
    return canvas


# --------------------------------------------------------------------------
# drawing helpers
# --------------------------------------------------------------------------
def draw_match_lines(img1, img2, p1, p2, inlier_mask=None,
                     colors=(C_MATCH,), thickness=1, sample_idx=None):
    """Side-by-side match visualisation with per-match colour control."""
    base = np.hstack([img1, img2]).copy()
    w = img1.shape[1]
    for i in range(len(p1)):
        x1, y1 = p1[i]
        x2, y2 = p2[i]
        if inlier_mask is None:
            col = colors[0]
        else:
            col = C_INLIER if inlier_mask[i] else C_OUTLIER
        t = thickness if (inlier_mask is None or inlier_mask[i]) else 1
        cv2.line(base, (int(round(x1)), int(round(y1))),
                 (int(round(x2)) + w, int(round(y2))), col, t, cv2.LINE_AA)
    if sample_idx is not None:
        for i in sample_idx:
            for (x, y), off in ((p1[i], 0), (p2[i], w)):
                cv2.circle(base, (int(round(x)) + off, int(round(y))), 8,
                           C_SAMPLE, 2, cv2.LINE_AA)
    return base


def select_history(history, max_frames=12):
    """Pick a readable subset of RANSAC iterations for the animation."""
    chosen = []
    # first iteration, every new-best iteration, and the last iteration
    idx = [0]
    idx += [k for k, h in enumerate(history) if h["is_best"]]
    idx.append(len(history) - 1)
    seen = set()
    for k in idx:
        if k not in seen:
            seen.add(k)
            chosen.append(history[k])
    if len(chosen) > max_frames:
        # keep every best-improvement frame, thin the rest is not needed since
        # improvements are few; just drop from the front
        chosen = chosen[:max_frames]
    return chosen


# --------------------------------------------------------------------------
# animation building blocks
# --------------------------------------------------------------------------
def build_frames(img1, img2):
    res = stitch_pair(img1, img2, StitchConfig(record_history=True))
    m = res["metrics"]
    kp_stats = m["n_keypoints"]
    p1, p2 = res["match_points1"], res["match_points2"]
    matches = res["matches"]
    n_matches = len(matches)
    inlier_mask = res["inlier_mask"]
    n_inliers = int(inlier_mask.sum())
    err_px = m["error"]["forward_inlier_mean_px"]

    frames = []   # list of (PIL.Image, duration_ms)
    story = []    # (caption, PIL.Image) for the static storyboard

    def add(img, caption, sub, duration, story_key=None):
        frame = compose(img, caption, sub)
        frames.append((frame, duration))
        if story_key:
            story.append((story_key, frame))

    # ---------------- Steps 1-2: inputs -> SIFT keypoints ----------------
    plain = np.hstack([img1, img2])
    kp_vis = np.hstack([draw_keypoints(img1, res["kp1"], max_draw=500),
                        draw_keypoints(img2, res["kp2"], max_draw=500)])
    cap12 = "Steps 1-2: SIFT keypoints and 128-D descriptors"
    sub12 = ("keypoints: %d / %d   |   DoG extrema, sub-pixel localisation, "
             "4x4x8 gradient histogram" % (kp_stats[0], kp_stats[1]))
    add(plain, cap12, sub12, 650)
    n_fade = 8
    for k in range(1, n_fade + 1):
        a = k / float(n_fade)
        faded = cv2.addWeighted(plain, 1.0 - a, kp_vis, a, 0)
        if k == n_fade:
            add(faded, cap12, sub12, 1300, story_key="keypoints")
        else:
            add(faded, cap12, sub12, 85)

    # ---------------- Step 3: descriptor matching (grows) ----------------
    cap3 = "Step 3: descriptor matching (L2 + Lowe ratio 0.75 + mutual check)"
    sub3 = "%d matches between the two images (before RANSAC)" % n_matches
    counts = [0]
    for frac in (0.2, 0.45, 0.7, 0.9, 1.0):
        c = int(round(frac * n_matches))
        if c > counts[-1]:
            counts.append(c)
    for c in counts:
        if c == n_matches:
            dur = 1100
        elif c == 0:
            dur = 450
        else:
            dur = 300
        vis = draw_match_lines(img1, img2, p1[:c], p2[:c],
                               colors=(C_MATCH,), thickness=1)
        key = "matches" if c == n_matches else None
        add(vis, cap3, sub3, dur, story_key=key)

    # ---------------- Step 4: RANSAC iterations ----------------
    hist = res["ransac_history"] or []
    best_so_far = 0
    thr = float(res["cfg"]["ransac_threshold"])
    selected = select_history(hist, max_frames=12)
    cap4 = "Step 4: RANSAC - sample 4 matches, fit H, count inliers"
    for h in selected:
        Hc = np.asarray(h["H"], dtype=np.float64)
        err = bidirectional_error(Hc, p1, p2)
        mask = err < thr ** 2
        n_c = int(mask.sum())
        best_so_far = max(best_so_far, n_c)
        sub4 = ("iteration %d / %d   |   candidate inliers: %d   |   best so far: %d / %d"
                % (h["iteration"], hist[-1]["iteration"], n_c, best_so_far, n_matches))
        vis = draw_match_lines(img1, img2, p1, p2, inlier_mask=mask,
                               thickness=1, sample_idx=h["sample"])
        add(vis, cap4, sub4, 340)

    # final inliers
    sub4f = ("RANSAC converged after %d iterations  |  %d / %d inliers (%.1f %%)  |  "
             "mean error %.2f px after LM refinement"
             % (m["ransac_iterations"], n_inliers, n_matches,
                100.0 * m["inlier_ratio"], err_px))
    vis = draw_match_lines(img1, img2, p1, p2, inlier_mask=inlier_mask, thickness=1)
    add(vis, "Step 4: RANSAC inliers (green) and outliers (red)",
        sub4f, 1500, story_key="ransac")

    # ---------------- Step 5a: warp morph (I -> H) ----------------
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    H = res["H"]
    T, canvas = compute_canvas([H, np.eye(3)], [(w1, h1), (w2, h2)])
    base = warp_perspective(img2, T, canvas)
    cap5w = "Step 5: warp image 1 into the reference frame of image 2"
    sub5w = "homography H mapped into the panorama canvas (%d x %d)" % (canvas[0], canvas[1])
    ts = [0.0, 0.08, 0.18, 0.30, 0.45, 0.60, 0.75, 0.88, 1.0]
    for i, t in enumerate(ts):
        Ht = (1.0 - t) * np.eye(3) + t * H
        M = T @ Ht
        warped = warp_perspective(img1, M, canvas)
        wmask = warp_valid_mask(img1.shape, M, canvas)
        frame = base.copy()
        frame[wmask] = warped[wmask]
        dur = 320 if i == len(ts) - 1 else 115
        key = "warp" if i == len(ts) - 1 else None
        add(frame, cap5w, sub5w, dur, story_key=key)

    # ---------------- Step 5b: gain compensation (darkened image 2) ----------------
    dark = np.clip(img2.astype(np.float32) * 0.60, 0, 255).astype(np.uint8)
    r_no = stitch_pair(img1, dark, StitchConfig(gain_compensation=False,
                                                blend="feather"))
    r_yes = stitch_pair(img1, dark, StitchConfig(gain_compensation=True,
                                                 blend="feather"))
    w_no = r_no["warped"]
    ov = r_no["masks"][0] & r_no["masks"][1]
    diff_before = float(np.abs(w_no[0][ov].astype(np.float64) -
                               w_no[1][ov].astype(np.float64)).mean())
    w_yes = r_yes["warped_compensated"]
    diff_after = float(np.abs(w_yes[0][ov].astype(np.float64) -
                              w_yes[1][ov].astype(np.float64)).mean())
    pano_no = r_no["panorama"]
    pano_yes = r_yes["panorama"]
    # make shapes equal for the cross-fade
    if pano_no.shape[:2] != pano_yes.shape[:2]:
        pano_yes = cv2.resize(pano_yes, (pano_no.shape[1], pano_no.shape[0]))
    cap5g = "Step 5: exposure compensation (image 2 darkened to 60 %)"
    sub5g = ("overlap mean |I1 - I2|:  %.1f  without gain  ->  %.1f  with gain compensation"
             % (diff_before, diff_after))
    add(pano_no, cap5g, sub5g + "   [before]", 900)
    nb = 6
    for k in range(1, nb + 1):
        a = k / float(nb)
        mix = cv2.addWeighted(pano_no, 1.0 - a, pano_yes, a, 0)
        key = "gain" if k == nb else None
        add(mix, cap5g, sub5g, 130 if k < nb else 1000, story_key=key)

    # ---------------- Step 5c: multi-band blending -> final ----------------
    final = res["panorama"]
    src = cv2.resize(pano_yes, (final.shape[1], final.shape[0]))
    cap5b = "Step 5: multi-band blending -> final panorama"
    sub5b = ("Laplacian pyramid (5 levels) + distance-transform feather weights  |  "
             "%d x %d px" % (final.shape[1], final.shape[0]))
    nb = 6
    for k in range(1, nb + 1):
        a = k / float(nb)
        mix = cv2.addWeighted(src, 1.0 - a, final, a, 0)
        key = "final" if k == nb else None
        add(mix, cap5b, sub5b, 140 if k < nb else 2200, story_key=key)

    summary = {
        "n_keypoints": kp_stats,
        "n_matches": n_matches,
        "n_inliers": n_inliers,
        "inlier_ratio": m["inlier_ratio"],
        "error_px": err_px,
        "n_ransac_history": len(hist),
        "diff_before": diff_before,
        "diff_after": diff_after,
        "panorama_size": [final.shape[1], final.shape[0]],
    }
    return frames, story, summary


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def save_gif(frames, path):
    """Save frames with per-frame durations (Pillow)."""
    imgs = [f for f, _ in frames]
    durations = [int(d) for _, d in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0, optimize=True,
                 disposal=2)


def save_mp4(frames, path, fps=10):
    """Save frames as MP4, duplicating frames according to their duration."""
    h, w = frames[0][0].size[1], frames[0][0].size[0]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        return False
    step = 1000.0 / fps
    for img, dur in frames:
        arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        reps = max(1, int(round(dur / step)))
        for _ in range(reps):
            vw.write(arr)
    vw.release()
    return os.path.exists(path) and os.path.getsize(path) > 0


def save_storyboard(story, path):
    """Save selected frames as a 3x2 contact sheet."""
    keys = ["keypoints", "matches", "ransac", "warp", "gain", "final"]
    chosen = []
    lookup = dict(story)
    for k in keys:
        if k in lookup:
            chosen.append(lookup[k])
    if not chosen:
        return
    tw, th = 640, 400
    cols, rows = 3, 2
    sheet = Image.new("RGB", (cols * tw, rows * th), BG)
    for i, im in enumerate(chosen[:cols * rows]):
        tile = im.resize((tw, th), Image.LANCZOS)
        sheet.paste(tile, ((i % cols) * tw, (i // cols) * th))
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs=2,
                    default=[os.path.join(ROOT, "data", "sse1.png"),
                             os.path.join(ROOT, "data", "sse2.png")])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "animation"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    img1 = read_image(args.images[0])
    img2 = read_image(args.images[1])

    print("building animation frames ...")
    frames, story, summary = build_frames(img1, img2)
    print("  %d frames, %.1f s total" % (len(frames),
                                          sum(d for _, d in frames) / 1000.0))

    gif_path = os.path.join(args.out, "pipeline_demo.gif")
    save_gif(frames, gif_path)
    print("  saved", gif_path, "(%.1f MB)" % (os.path.getsize(gif_path) / 1e6))

    mp4_path = os.path.join(args.out, "pipeline_demo.mp4")
    if save_mp4(frames, mp4_path):
        print("  saved", mp4_path, "(%.1f MB)" % (os.path.getsize(mp4_path) / 1e6))

    board_path = os.path.join(args.out, "pipeline_storyboard.png")
    save_storyboard(story, board_path)
    print("  saved", board_path)

    # first / last frame stills (useful as slide covers)
    frames[0][0].save(os.path.join(args.out, "frame_title.png"))
    frames[-1][0].save(os.path.join(args.out, "frame_final.png"))

    print("summary:", {k: (round(v, 3) if isinstance(v, float) else v)
                       for k, v in summary.items()})


if __name__ == "__main__":
    main()
