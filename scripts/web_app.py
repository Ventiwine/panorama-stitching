#!/usr/bin/env python
"""Local browser-based panorama tool (zero extra dependencies).

Run::

    python scripts/web_app.py                # http://127.0.0.1:8000
    python scripts/web_app.py --host 0.0.0.0 # share on the local network
    python scripts/web_app.py --port 8080

Then open the printed URL in a browser: drag in 2-10 overlapping photos, tune
a few options if you like, and download the stitched panorama.  Everything
runs locally on this machine (no upload to the internet); the only packages
needed are those already in requirements.txt.
"""
import argparse
import base64
import json
import os
import socket
import sys
import threading
import time
import traceback
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from imageio_utils import decode_image_bytes                    # noqa: E402
from panorama import (StitchConfig, stitch_auto, stitch_many,  # noqa: E402
                      stitch_pair)

MAX_FILES = 10
MAX_UPLOAD_BYTES = 120 * 1024 * 1024
_STITCH_LOCK = threading.Lock()


# --------------------------------------------------------------------------
# stitching helpers (shared by the HTTP handler)
# --------------------------------------------------------------------------
def resize_max_dim(img, max_dim):
    if not max_dim or max_dim <= 0:
        return img
    h, w = img.shape[:2]
    scale = max_dim / float(max(h, w))
    if scale >= 1.0:
        return img
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def png_data_url(img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("cannot encode the result image")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def matches_preview(img1, img2, res, max_width=1200):
    """Side-by-side matches: green = RANSAC inlier, red = outlier."""
    p1, p2 = res["match_points1"], res["match_points2"]
    mask = res["inlier_mask"]
    base = np.hstack([img1, img2]).copy()
    w = img1.shape[1]
    for i in range(len(p1)):
        a, b = p1[i], p2[i]
        col = (70, 220, 70) if mask[i] else (70, 70, 225)
        cv2.line(base, (int(round(a[0])), int(round(a[1]))),
                 (int(round(b[0])) + w, int(round(b[1]))), col, 1, cv2.LINE_AA)
    if base.shape[1] > max_width:
        s = max_width / float(base.shape[1])
        base = cv2.resize(base, (max_width, max(1, int(round(base.shape[0] * s)))),
                          interpolation=cv2.INTER_AREA)
    return base


def parse_multipart(content_type, body):
    """Parse a multipart/form-data body with the standard library.

    Returns ``(files, fields)`` where *files* is a list of
    ``(field_name, filename, bytes)`` and *fields* maps field names to str.
    Using the email parser keeps this compatible with Python 3.13+ (where the
    old ``cgi`` module has been removed).
    """
    header = b"Content-Type: " + content_type.encode("latin-1") + \
             b"\r\nMIME-Version: 1.0\r\n\r\n"
    msg = BytesParser(policy=policy.default).parsebytes(header + body)
    files, fields = [], {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        data = part.get_payload(decode=True)
        if data is None:
            continue
        filename = part.get_filename()
        if filename is not None or name == "images":
            files.append((name, filename or "", data))
        else:
            fields[str(name)] = data.decode("utf-8", "replace")
    return files, fields


def parse_params(fields):
    def get(name, default):
        v = fields.get(name, default)
        return default if v is None else v

    def flag(name, default=True):
        v = str(get(name, "1" if default else "0")).lower()
        return v not in ("0", "false", "off", "no", "")

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def as_float(name, default, lo, hi):
        try:
            return clamp(float(get(name, default)), lo, hi)
        except Exception:
            return default

    def as_int(name, default, lo, hi):
        try:
            return clamp(int(float(get(name, default))), lo, hi)
        except Exception:
            return default

    blend = str(get("blend", "multiband")).lower()
    raw_crop = str(get("crop_mode", "bbox")).lower()
    crop = raw_crop != "none"
    return {
        "ratio": as_float("ratio", 0.75, 0.5, 0.95),
        "ransac": as_float("ransac", 2.0, 0.5, 20.0),
        "blend": blend if blend in ("multiband", "feather") else "multiband",
        "crop": crop,
        "crop_mode": raw_crop if raw_crop in ("bbox", "inscribed") else "bbox",
        "gain": flag("gain", True),
        "mutual": flag("mutual", True),
        "rootsift": flag("rootsift", False),
        "auto_order": flag("auto_order", True),
        "max_width": as_int("max_width", 1600, 0, 8000),
    }


def run_stitch(file_bytes, params):
    """Decode uploads, run the pipeline and return a JSON-ready dict."""
    images = []
    for data in file_bytes:
        img = decode_image_bytes(data)
        img = resize_max_dim(img, params["max_width"])
        images.append(img)
    if len(images) < 2:
        raise ValueError("need at least two images")

    cfg = StitchConfig(
        ratio=params["ratio"], ransac_threshold=params["ransac"],
        blend=params["blend"], gain_compensation=params["gain"],
        mutual_check=params["mutual"], use_rootsift=params["rootsift"],
        crop=params.get("crop", True), crop_mode=params["crop_mode"])

    t0 = time.time()
    n = len(images)
    if n == 2:
        res = stitch_pair(images[0], images[1], cfg)
    elif params["auto_order"]:
        res = stitch_auto(images, cfg)
    else:
        res = stitch_many(images, cfg)
    elapsed = time.time() - t0

    m = res["metrics"]
    info = {
        "n_images": n,
        "panorama_size": [int(res["panorama"].shape[1]), int(res["panorama"].shape[0])],
        "time_s": round(elapsed, 2),
        "input_sizes": [[int(im.shape[1]), int(im.shape[0])] for im in images],
        "params": params,
    }
    if n == 2:
        info.update({
            "keypoints": [int(k) for k in m["n_keypoints"]],
            "matches": int(m["n_matches"]),
            "inliers": int(m["n_inliers"]),
            "inlier_ratio": float(m["inlier_ratio"]),
            "error_px": float(m["error"]["forward_inlier_mean_px"]),
            "ransac_iters": int(m["ransac_iterations"]),
        })
        preview = matches_preview(images[0], images[1], res)
    else:
        info["pairs"] = [{
            "n_matches": int(p["n_matches"]),
            "n_inliers": int(p["n_inliers"]),
            "inlier_ratio": float(p["inlier_ratio"]),
            "error_px": float(p["error"]["forward_inlier_mean_px"] or 0.0),
        } for p in m["pairs"]]
        if "auto_order" in m:
            info["auto_order"] = [int(k) for k in m["auto_order"]]
        preview = None

    payload = {
        "ok": True,
        "image": png_data_url(res["panorama"]),
        "width": info["panorama_size"][0],
        "height": info["panorama_size"][1],
        "metrics": info,
    }
    if preview is not None:
        payload["preview"] = png_data_url(preview)
    return payload


# --------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "PanoStitch/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[web] " + (fmt % args) + "\n")

    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")
        elif path == "/api/health":
            self._send_json(200, {"ok": True})
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self):
        path = self.path.split("?")[0]
        if path != "/api/stitch":
            self._send_json(404, {"ok": False, "error": "not found"})
            return
        try:
            ctype = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in ctype:
                self._send_json(400, {"ok": False,
                                      "error": "expected multipart/form-data"})
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                self._send_json(400, {"ok": False, "error": "empty upload"})
                return
            if length > MAX_UPLOAD_BYTES:
                self._send_json(413, {"ok": False,
                                      "error": "upload too large (max 120 MB)"})
                return

            body = self.rfile.read(length)
            uploaded, fields = parse_multipart(ctype, body)
            datas = [data for (name, _fn, data) in uploaded
                     if name == "images" and data]
            if len(datas) < 2:
                self._send_json(200, {"ok": False,
                                      "error": "请至少上传 2 张图片"})
                return
            if len(datas) > MAX_FILES:
                self._send_json(200, {"ok": False,
                                      "error": "一次最多支持 %d 张图片" % MAX_FILES})
                return

            params = parse_params(fields)
            with _STITCH_LOCK:
                payload = run_stitch(datas, params)
            self._send_json(200, payload)
        except Exception as exc:
            if not isinstance(exc, (ValueError, RuntimeError)):
                traceback.print_exc()
            msg = str(exc) or exc.__class__.__name__
            self._send_json(200, {"ok": False, "error": msg})


# --------------------------------------------------------------------------
# embedded single-page UI (no external CSS/JS, works offline)
# --------------------------------------------------------------------------
HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>全景拼接 · Panorama Stitching</title>
<style>
  :root {
    --bg: #0f141b; --card: #18212d; --card2: #1f2a38; --line: #2b394b;
    --txt: #e8eef6; --muted: #93a3b8; --accent: #4ea1ff; --ok: #4fd18b;
    --warn: #ffb454; --err: #ff6b6b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: radial-gradient(1200px 600px at 20% -10%, #1c2c44 0%, var(--bg) 55%);
    color: var(--txt); font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
    min-height: 100vh;
  }
  header { max-width: 1100px; margin: 0 auto; padding: 28px 20px 8px; }
  header h1 { margin: 0; font-size: 28px; letter-spacing: .5px; }
  header h1 span { color: var(--accent); font-weight: 500; font-size: 18px; margin-left: 8px; }
  header p { color: var(--muted); margin: 8px 0 0; }
  main { max-width: 1100px; margin: 0 auto; padding: 16px 20px 60px; display: grid; gap: 18px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 18px; }
  .dropzone {
    border: 2px dashed #3c5068; border-radius: 12px; padding: 30px 20px; text-align: center;
    cursor: pointer; transition: all .15s ease; background: rgba(78,161,255,.03);
  }
  .dropzone.drag { border-color: var(--accent); background: rgba(78,161,255,.12); }
  .dz-icon {
    width: 46px; height: 46px; line-height: 42px; border-radius: 50%; margin: 0 auto 10px;
    background: rgba(78,161,255,.15); color: var(--accent); font-size: 28px; font-weight: 300;
  }
  .dropzone p { margin: 4px 0; }
  .hint { color: var(--muted); font-size: 13px; }
  .link { background: none; border: none; color: var(--accent); cursor: pointer; font-size: inherit; text-decoration: underline; padding: 0; }
  .file-list { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; margin-top: 14px; }
  .file-item { position: relative; background: var(--card2); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
  .file-item img { width: 100%; height: 92px; object-fit: cover; display: block; background: #000; }
  .file-meta { padding: 6px 8px; font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .file-idx { position: absolute; top: 6px; left: 6px; background: rgba(0,0,0,.65); color: #fff; font-size: 12px; border-radius: 6px; padding: 1px 7px; }
  .file-rm { position: absolute; top: 6px; right: 6px; background: rgba(0,0,0,.65); color: #fff; border: none; border-radius: 50%; width: 22px; height: 22px; cursor: pointer; line-height: 20px; }
  .file-rm:hover { background: var(--err); }
  details.options { margin-top: 14px; border-top: 1px solid var(--line); padding-top: 12px; }
  details.options summary { cursor: pointer; color: var(--muted); user-select: none; }
  .opt-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 12px 22px; margin-top: 12px; }
  .opt { display: flex; flex-direction: column; gap: 6px; font-size: 14px; }
  .opt label, .opt .lbl { color: var(--muted); font-size: 13px; }
  .opt .row { display: flex; align-items: center; gap: 10px; }
  .opt input[type=range] { flex: 1; accent-color: var(--accent); }
  .opt select { background: var(--card2); color: var(--txt); border: 1px solid var(--line); border-radius: 8px; padding: 6px 8px; }
  .opt .val { min-width: 40px; color: var(--txt); font-variant-numeric: tabular-nums; }
  .checks { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 12px; font-size: 14px; }
  .checks label { display: flex; align-items: center; gap: 6px; cursor: pointer; }
  .checks input { accent-color: var(--accent); }
  .actions { display: flex; align-items: center; gap: 14px; margin-top: 16px; }
  button.primary {
    background: linear-gradient(180deg, #5aadff, #3b8ae6); color: #fff; border: none;
    border-radius: 10px; padding: 11px 26px; font-size: 16px; font-weight: 600; cursor: pointer;
  }
  button.primary:disabled { opacity: .45; cursor: not-allowed; }
  button.primary:not(:disabled):hover { filter: brightness(1.08); }
  .status { color: var(--muted); font-size: 14px; }
  .error { margin-top: 14px; background: rgba(255,107,107,.1); border: 1px solid rgba(255,107,107,.45);
           color: #ffc9c9; padding: 12px 14px; border-radius: 10px; font-size: 14px; line-height: 1.6; }
  .result-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .result-head h2 { margin: 0 0 4px; font-size: 20px; }
  .btn-small { background: var(--ok); color: #06240f; text-decoration: none; font-weight: 600;
               padding: 8px 16px; border-radius: 9px; font-size: 14px; }
  #resultImg { width: 100%; height: auto; border-radius: 10px; margin-top: 12px; background: #000; display: block; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 14px; }
  .metric { background: var(--card2); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
  .metric .k { color: var(--muted); font-size: 12px; }
  .metric .v { font-size: 18px; margin-top: 3px; font-variant-numeric: tabular-nums; }
  .metric .v.small { font-size: 14px; }
  details.preview { margin-top: 14px; }
  details.preview summary { cursor: pointer; color: var(--muted); }
  details.preview img { width: 100%; border-radius: 10px; margin-top: 10px; display: block; }
  .foot { color: var(--muted); font-size: 12px; text-align: center; margin-top: 6px; }
</style>
</head>
<body>
<header>
  <h1>全景拼接 <span>Panorama Stitching</span></h1>
  <p>拖入 2 张或更多有重叠的照片 —— 自动特征匹配、RANSAC 对齐、曝光补偿与多频带融合。</p>
</header>
<main>
  <section class="card">
    <div class="dropzone" id="dropzone">
      <input type="file" id="fileInput" accept="image/*" multiple hidden>
      <div class="dz-icon">+</div>
      <p><strong>把照片拖到这里</strong>，或 <button type="button" class="link" id="browseBtn">点击选择文件</button></p>
      <p class="hint">支持 JPG / PNG / WebP，一次 2–10 张；多张照片无需排序；手机照片自动按 EXIF 方向校正</p>
    </div>
    <div class="file-list" id="fileList"></div>

    <details class="options">
      <summary>高级选项</summary>
      <div class="opt-grid">
        <div class="opt">
          <div class="row"><span class="lbl">Lowe ratio 阈值</span><span class="val" id="ratioVal">0.75</span></div>
          <input type="range" id="ratio" min="50" max="95" value="75">
        </div>
        <div class="opt">
          <div class="row"><span class="lbl">RANSAC 阈值 (px)</span><span class="val" id="ransacVal">2.0</span></div>
          <input type="range" id="ransac" min="1" max="10" step="0.5" value="2">
        </div>
        <div class="opt">
          <span class="lbl">融合方式</span>
          <select id="blend">
            <option value="multiband">多频带融合（质量更好）</option>
            <option value="feather">羽化融合（更快）</option>
          </select>
        </div>
        <div class="opt">
          <span class="lbl">裁剪方式</span>
          <select id="crop_mode">
            <option value="bbox">去掉外部黑边（默认）</option>
            <option value="inscribed">裁到无黑角的最大矩形</option>
            <option value="none">不裁剪</option>
          </select>
        </div>
        <div class="opt">
          <span class="lbl">输入最大边长</span>
          <select id="max_width">
            <option value="1200">1200 px（更快）</option>
            <option value="1600" selected>1600 px（推荐）</option>
            <option value="2400">2400 px</option>
            <option value="0">原始分辨率（最慢）</option>
          </select>
        </div>
      </div>
      <div class="checks">
        <label><input type="checkbox" id="gain" checked> 曝光补偿</label>
        <label><input type="checkbox" id="mutual" checked> 双向互检</label>
        <label><input type="checkbox" id="rootsift"> RootSIFT</label>
        <label><input type="checkbox" id="auto_order" checked> 多图自动排序</label>
      </div>
    </details>

    <div class="actions">
      <button class="primary" id="stitchBtn" disabled>开始拼接</button>
      <span class="status" id="status"></span>
    </div>
    <div class="error" id="errorBox" hidden></div>
  </section>

  <section class="card" id="resultCard" hidden>
    <div class="result-head">
      <h2>拼接结果</h2>
      <a class="btn-small" id="downloadLink" download="panorama.png">下载全景图</a>
    </div>
    <img id="resultImg" alt="拼接结果">
    <div class="metrics" id="metrics"></div>
    <details class="preview" id="previewWrap" hidden>
      <summary>查看匹配与内点（绿 = 内点，红 = 外点）</summary>
      <img id="previewImg" alt="matches preview">
    </details>
    <p class="foot">图片只在本机处理，不会上传到网络。</p>
  </section>
</main>

<script>
(function () {
  "use strict";
  var MAX_FILES = 10;
  var files = [];
  var fileList = document.getElementById("fileList");
  var fileInput = document.getElementById("fileInput");
  var dropzone = document.getElementById("dropzone");
  var stitchBtn = document.getElementById("stitchBtn");
  var statusEl = document.getElementById("status");
  var errorBox = document.getElementById("errorBox");
  var resultCard = document.getElementById("resultCard");
  var resultImg = document.getElementById("resultImg");
  var previewWrap = document.getElementById("previewWrap");
  var previewImg = document.getElementById("previewImg");
  var downloadLink = document.getElementById("downloadLink");
  var metricsEl = document.getElementById("metrics");
  var ratio = document.getElementById("ratio");
  var ransac = document.getElementById("ransac");

  ratio.addEventListener("input", function () {
    document.getElementById("ratioVal").textContent = (ratio.value / 100).toFixed(2);
  });
  ransac.addEventListener("input", function () {
    document.getElementById("ransacVal").textContent = Number(ransac.value).toFixed(1);
  });

  function fmtBytes(n) {
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(0) + " KB";
    return (n / 1024 / 1024).toFixed(1) + " MB";
  }

  function renderFiles() {
    fileList.innerHTML = "";
    files.forEach(function (f, idx) {
      var item = document.createElement("div");
      item.className = "file-item";
      var img = document.createElement("img");
      var url = URL.createObjectURL(f);
      img.src = url;
      img.onload = function () { URL.revokeObjectURL(url); };
      var idxEl = document.createElement("span");
      idxEl.className = "file-idx";
      idxEl.textContent = String(idx + 1);
      var rm = document.createElement("button");
      rm.className = "file-rm";
      rm.textContent = "×";
      rm.title = "移除";
      rm.addEventListener("click", function () {
        files.splice(idx, 1);
        renderFiles();
      });
      var meta = document.createElement("div");
      meta.className = "file-meta";
      meta.textContent = f.name + " · " + fmtBytes(f.size);
      item.appendChild(img);
      item.appendChild(idxEl);
      item.appendChild(rm);
      item.appendChild(meta);
      fileList.appendChild(item);
    });
    stitchBtn.disabled = files.length < 2;
    if (files.length >= 2) {
      statusEl.textContent = "已选择 " + files.length + " 张照片";
    } else if (files.length === 1) {
      statusEl.textContent = "再添加至少 1 张有重叠的照片";
    } else {
      statusEl.textContent = "";
    }
  }

  function addFiles(list) {
    var added = 0;
    for (var i = 0; i < list.length; i++) {
      var f = list[i];
      if (!f || !f.type || f.type.indexOf("image/") !== 0) continue;
      var dup = files.some(function (g) {
        return g.name === f.name && g.size === f.size;
      });
      if (dup) continue;
      if (files.length >= MAX_FILES) break;
      files.push(f);
      added++;
    }
    if (added === 0 && list.length > 0) {
      showError("没有添加新的图片（仅支持图片格式，最多 " + MAX_FILES + " 张，重复文件会被忽略）。");
    } else {
      hideError();
    }
    renderFiles();
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = false;
  }
  function hideError() {
    errorBox.hidden = true;
    errorBox.textContent = "";
  }

  document.getElementById("browseBtn").addEventListener("click", function (e) {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener("click", function () { fileInput.click(); });
  fileInput.addEventListener("change", function () {
    addFiles(fileInput.files);
    fileInput.value = "";
  });
  ["dragenter", "dragover"].forEach(function (ev) {
    dropzone.addEventListener(ev, function (e) {
      e.preventDefault(); e.stopPropagation();
      dropzone.classList.add("drag");
    });
  });
  ["dragleave", "drop"].forEach(function (ev) {
    dropzone.addEventListener(ev, function (e) {
      e.preventDefault(); e.stopPropagation();
      dropzone.classList.remove("drag");
    });
  });
  dropzone.addEventListener("drop", function (e) {
    if (e.dataTransfer && e.dataTransfer.files) addFiles(e.dataTransfer.files);
  });
  document.addEventListener("dragover", function (e) { e.preventDefault(); });
  document.addEventListener("drop", function (e) { e.preventDefault(); });

  function metricCard(k, v, small) {
    var d = document.createElement("div");
    d.className = "metric";
    var kd = document.createElement("div");
    kd.className = "k";
    kd.textContent = k;
    var vd = document.createElement("div");
    vd.className = "v" + (small ? " small" : "");
    vd.textContent = v;
    d.appendChild(kd);
    d.appendChild(vd);
    return d;
  }

  function renderResult(data) {
    var m = data.metrics;
    resultImg.src = data.image;
    downloadLink.href = data.image;
    downloadLink.download = "panorama_" + Date.now() + ".png";
    metricsEl.innerHTML = "";
    metricsEl.appendChild(metricCard("输入图片", m.n_images + " 张"));
    metricsEl.appendChild(metricCard("输出尺寸", data.width + " × " + data.height));
    metricsEl.appendChild(metricCard("耗时", m.time_s.toFixed(2) + " s"));
    if (m.n_images === 2) {
      metricsEl.appendChild(metricCard("特征点", m.keypoints[0] + " / " + m.keypoints[1]));
      metricsEl.appendChild(metricCard("匹配数", String(m.matches)));
      metricsEl.appendChild(metricCard("RANSAC 内点",
        m.inliers + " / " + m.matches + "（" + (m.inlier_ratio * 100).toFixed(1) + "%）"));
      metricsEl.appendChild(metricCard("平均重投影误差", m.error_px.toFixed(2) + " px"));
    } else {
      if (m.auto_order) {
        metricsEl.appendChild(metricCard("自动排序结果",
          m.auto_order.map(function (k) { return k + 1; }).join(" → "), true));
      }
      (m.pairs || []).forEach(function (p, i) {
        metricsEl.appendChild(metricCard("第 " + (i + 1) + " 对图像",
          p.n_inliers + " / " + p.n_matches + "（" + (p.inlier_ratio * 100).toFixed(1) + "%）", true));
      });
    }
    if (data.preview) {
      previewImg.src = data.preview;
      previewWrap.hidden = false;
    } else {
      previewWrap.hidden = true;
      previewImg.removeAttribute("src");
    }
    resultCard.hidden = false;
    resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  stitchBtn.addEventListener("click", function () {
    if (files.length < 2) return;
    hideError();
    stitchBtn.disabled = true;
    statusEl.textContent = "正在拼接… 首次运行约需几秒，请稍候";
    var fd = new FormData();
    files.forEach(function (f) { fd.append("images", f, f.name); });
    fd.append("ratio", (ratio.value / 100).toFixed(2));
    fd.append("ransac", ransac.value);
    fd.append("blend", document.getElementById("blend").value);
    fd.append("crop_mode", document.getElementById("crop_mode").value);
    fd.append("max_width", document.getElementById("max_width").value);
    fd.append("gain", document.getElementById("gain").checked ? "1" : "0");
    fd.append("mutual", document.getElementById("mutual").checked ? "1" : "0");
    fd.append("rootsift", document.getElementById("rootsift").checked ? "1" : "0");
    fd.append("auto_order", document.getElementById("auto_order").checked ? "1" : "0");

    fetch("/api/stitch", { method: "POST", body: fd })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        statusEl.textContent = "";
        stitchBtn.disabled = files.length < 2;
        if (!data.ok) {
          showError("拼接失败：" + (data.error || "未知错误") +
            "\n建议：确认照片之间有 30% 以上的重叠、避免运动物体或大视差场景；也可尝试调高 Lowe ratio 或 RANSAC 阈值。");
          return;
        }
        renderResult(data);
      })
      .catch(function (err) {
        statusEl.textContent = "";
        stitchBtn.disabled = files.length < 2;
        showError("请求失败：" + err + "（请确认本地服务仍在运行）");
      });
  });
})();
</script>
</body>
</html>
"""


def _local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Local browser-based panorama tool")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (use 0.0.0.0 to allow other devices on "
                         "the local network)")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print("Panorama web app: http://%s:%d" % (shown_host, args.port))
    if args.host in ("0.0.0.0", "::"):
        ip = _local_ip()
        if ip:
            print("On the same Wi-Fi / LAN: http://%s:%d" % (ip, args.port))
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping ...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
