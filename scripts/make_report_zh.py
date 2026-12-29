#!/usr/bin/env python
"""生成中文版 PPT 报告（与英文版同结构，数值从结果文件读取）。

用法（需要 python-pptx）:
    <python> scripts/make_report_zh.py
"""
import json
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
OUT_PPTX = os.path.join(ROOT, "report", "Panorama_Stitching_Report_zh.pptx")

DARK = RGBColor(0x1F, 0x38, 0x64)
GRAY = RGBColor(0x30, 0x30, 0x30)
ACCENT = RGBColor(0x2E, 0x75, 0xB6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CJK = "Microsoft YaHei"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def set_ea(run, name=CJK):
    """把 run 的中文字体设为 name（python-pptx 没有直接接口，只能改 XML）。"""
    rPr = run._r.get_or_add_rPr()
    if rPr.find(qn("a:latin")) is None:
        run.font.name = name
    latin = rPr.find(qn("a:latin"))
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        latin.addnext(ea)
    ea.set("typeface", name)


def add_slide(title=None, title_size=26):
    slide = prs.slides.add_slide(BLANK)
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), prs.slide_width, Inches(0.16))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    if title:
        tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.26),
                                      Inches(12.2), Inches(0.8))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.size = Pt(title_size)
        r.font.bold = True
        r.font.color.rgb = DARK
        set_ea(r)
    return slide


def add_bullets(slide, items, left=0.65, top=1.25, width=5.6, height=5.6,
                size=17, color=GRAY, line_spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        level = 0
        text = item
        if isinstance(item, tuple):
            level, text = item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(7)
        p.line_spacing = line_spacing
        prefix = "● " if level == 0 else "     ○ "
        segments = str(text).split("**")
        first_seg = True
        for k, seg in enumerate(segments):
            if seg == "":
                continue
            r = p.add_run()
            r.text = (prefix if first_seg else "") + seg
            first_seg = False
            r.font.size = Pt(size if level == 0 else size - 2)
            r.font.color.rgb = color if level == 0 else RGBColor(0x59, 0x59, 0x59)
            r.font.bold = (k % 2 == 1)
            set_ea(r)
    return tb


def add_image(slide, path, left, top, max_w, max_h, caption=None):
    if not os.path.exists(path):
        return None
    with Image.open(path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)
    w, h = max_w, max_h
    if w / h > aspect:
        w = h * aspect
    else:
        h = w / aspect
    w_in, h_in = Inches(w), Inches(h)
    x = Inches(left) + (Inches(max_w) - w_in) / 2
    y = Inches(top) + (Inches(max_h) - h_in) / 2
    slide.shapes.add_picture(path, x, y, width=w_in, height=h_in)
    if caption:
        tb = slide.shapes.add_textbox(Inches(left), Inches(top + max_h + 0.02),
                                      Inches(max_w), Inches(0.35))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = caption
        r.font.size = Pt(11)
        r.font.italic = True
        r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
        set_ea(r)
    return (x, y, w_in, h_in)


def add_table(slide, rows, left, top, width, height, size=11):
    table = slide.shapes.add_table(len(rows), len(rows[0]),
                                   Inches(left), Inches(top),
                                   Inches(width), Inches(height)).table
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            if i == 0:
                r.font.bold = True
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xDC, 0xE8, 0xF5)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE
            set_ea(r)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return table


def add_note(slide, text, left=0.65, top=6.55, width=12.0, height=0.6, size=12):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.italic = True
    r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
    set_ea(r)


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
metrics = json.load(open(os.path.join(RES, "sse", "metrics.json"), encoding="utf-8"))
exp = json.load(open(os.path.join(RES, "experiments", "experiments.json"), encoding="utf-8"))
kp = metrics["n_keypoints"]
times = metrics["times_s"]

# ======================================================================
# 1 封面
# ======================================================================
slide = prs.slides.add_slide(BLANK)
bar = slide.shapes.add_shape(1, Inches(0), Inches(2.05), prs.slide_width, Inches(0.18))
bar.fill.solid()
bar.fill.fore_color.rgb = ACCENT
bar.line.fill.background()
tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.95), Inches(11.8), Inches(1.1))
p = tb.text_frame.paragraphs[0]
r = p.add_run()
r.text = "全景图像拼接"
r.font.size = Pt(52)
r.font.bold = True
r.font.color.rgb = DARK
set_ea(r)
tb = slide.shapes.add_textbox(Inches(0.8), Inches(2.55), Inches(11.8), Inches(1.4))
tf = tb.text_frame
p = tf.paragraphs[0]
r = p.add_run()
r.text = "Panorama Stitching  ·  SIFT 特征 · 鲁棒单应矩阵估计 · 多频带融合"
r.font.size = Pt(20)
r.font.color.rgb = ACCENT
set_ea(r)
p2 = tf.add_paragraph()
r = p2.add_run()
r.text = "期末项目  |  计算机视觉（2026 秋）"
r.font.size = Pt(16)
r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
set_ea(r)
tb = slide.shapes.add_textbox(Inches(0.8), Inches(5.35), Inches(11.8), Inches(1.2))
tf = tb.text_frame
p = tf.paragraphs[0]
r = p.add_run()
r.text = "孟圣雨（学号 2452272）"
r.font.size = Pt(20)
r.font.bold = True
r.font.color.rgb = GRAY
set_ea(r)
p2 = tf.add_paragraph()
r = p2.add_run()
r.text = "同济大学  ·  2026 年 12 月"
r.font.size = Pt(14)
r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
set_ea(r)

# ======================================================================
# 2 目录
# ======================================================================
slide = add_slide("目录")
add_bullets(slide, [
    "1. 背景与目标",
    "2. 系统结构",
    "3. 关键算法",
    (1, "SIFT 特征点检测与局部描述子"),
    (1, "描述子匹配（比值检验、互相检验）"),
    (1, "单应矩阵估计：归一化 DLT + RANSAC + LM 精化"),
    (1, "图像对齐、增益补偿与多频带融合"),
    "4. 实验结果",
    (1, "课程测试图：精度、速度与消融实验"),
    (1, "噪声鲁棒性与多图拼接"),
    "5. 讨论、局限与展望",
    "6. 参考文献",
], width=9.0, size=20)

# ======================================================================
# 3 背景
# ======================================================================
slide = add_slide("1. 背景与目标")
add_bullets(slide, [
    "当场景宽度超过相机的视野时，单张图像无法完整记录下来。",
    "若两张（或多张）图像存在重叠区域，就可以用平面单应矩阵把它们映射到同一坐标系，"
    "再融合成一幅全景图。",
    "**任务（项目说明）：**",
    (1, "用 SIFT 检测特征点并构造局部描述子"),
    (1, "在图像之间建立特征点对应关系"),
    (1, "用 RANSAC 估计单应矩阵"),
    (1, "对齐图像并处理光照差异后完成拼接"),
    "**已完成的工作：** 用 Python/OpenCV 实现完整流程——自己实现了 DLT、RANSAC 与 LM 精化、"
    "增益补偿与拉普拉斯金字塔融合，并提供命令行工具和实验套件。",
], left=0.65, top=1.1, width=6.3, height=6.0, size=16)
add_image(slide, os.path.join(ROOT, "data", "sse1.png"), 7.0, 1.25, 2.9, 1.8,
          "图像 1（左视图）")
add_image(slide, os.path.join(ROOT, "data", "sse2.png"), 9.9, 1.25, 2.9, 1.8,
          "图像 2（右视图）")
add_note(slide, "测试数据：同济大学 SSE 楼（课程提供），658×368 像素，两幅视图重叠区域较大。",
         top=3.6, left=7.0, width=5.8)

# ======================================================================
# 4 系统结构
# ======================================================================
slide = add_slide("2. 系统结构")
add_image(slide, os.path.join(FIG, "fig_pipeline_diagram.png"), 0.4, 0.95, 12.5, 3.1)
add_bullets(slide, [
    "Python 3.13、OpenCV 4.12（SIFT 检测/描述）、NumPy、SciPy、Matplotlib。",
    "src/sift_features.py —— SIFT 特征点检测与 128 维描述子（可选 RootSIFT）。",
    "src/matching.py —— 暴力 L2 匹配、Lowe 比值检验、互相检验。",
    "src/homography.py —— Hartley 归一化 DLT、双向 transfer error 的 RANSAC、LM 精化。",
    "src/warp_blend.py —— 画布估计、warp、增益补偿、羽化与拉普拉斯多频带融合、自动裁边。",
    "src/panorama.py —— stitch_pair() 与 stitch_many()；scripts/ —— 命令行、实验、出图与报告。",
], left=0.65, top=3.85, width=12.0, height=3.2, size=14, line_spacing=1.05)

# ======================================================================
# 5 SIFT
# ======================================================================
slide = add_slide("3.1 SIFT 特征点检测与描述子")
add_bullets(slide, [
    "**检测：** 高斯差分（DoG）尺度空间极值，亚像素定位，剔除低对比度与边缘响应。",
    "**描述子：** 4×4 空间子区域 × 8 个方向 = 128 维向量，做光照不变性归一化。",
    "用 OpenCV 的 SIFT_create 实现（Lowe 算法），另提供可选的 RootSIFT 归一化。",
    "课程测试图结果：%d 与 %d 个特征点（不限制特征点数量）。" % (kp[0], kp[1]),
], left=0.45, top=1.0, width=12.4, height=2.5, size=14, line_spacing=1.05)
add_image(slide, os.path.join(RES, "sse", "fig_keypoints.png"), 0.5, 3.2, 12.3, 3.7,
          "SIFT 特征点（圆圈半径为特征尺度，黄色为每幅图像最强的 400 个）")

# ======================================================================
# 6 匹配
# ======================================================================
slide = add_slide("3.2 描述子匹配")
add_bullets(slide, [
    "暴力 L2 最近邻搜索（128 维 SIFT 描述子，精确匹配）。",
    "**Lowe 比值检验：** 仅当 d1 < 0.75 × d2 时保留匹配（最优与次优之比）。",
    "**互相检验：** 仅当 j 也是 i 在反向图像中的最近邻时保留匹配 i ↔ j。",
    "结果：%d 个匹配，%d 个 RANSAC 内点（%.1f%%）。"
    % (metrics["n_matches"], metrics["n_inliers"], 100 * metrics["inlier_ratio"]),
], left=0.45, top=1.0, width=12.4, height=2.1, size=14, line_spacing=1.05)
add_image(slide, os.path.join(RES, "sse", "fig_matches.png"), 0.5, 3.0, 12.3, 3.9,
          "两幅图像之间的比值检验匹配（RANSAC 之前的全部匹配）")

# ======================================================================
# 7 单应矩阵
# ======================================================================
slide = add_slide("3.3 鲁棒单应矩阵估计")
add_bullets(slide, [
    "**归一化 DLT：** 对两组点做 Hartley 归一化，8 自由度单应矩阵取 2N×9 系统的零向量（SVD）。",
    "**RANSAC：** 4 点最小样本、退化检查；内点判据为双向 transfer error "
    "||Hx1−x2||² + ||H⁻¹x2−x1||² < t²（t = 2 px），迭代次数自适应。",
    "**精化：** 在全部内点上做 Levenberg–Marquardt，最小化像素重投影误差。",
    "结果：%d / %d 内点（%.1f%%），平均重投影误差 %.3f px，RANSAC 迭代 %d 次收敛。"
    % (metrics["n_inliers"], metrics["n_matches"], 100 * metrics["inlier_ratio"],
       metrics["error"]["forward_inlier_mean_px"], metrics["ransac_iterations"]),
], left=0.45, top=1.0, width=12.4, height=3.0, size=14, line_spacing=1.05)
add_image(slide, os.path.join(RES, "sse", "fig_inliers.png"), 0.45, 4.1, 12.4, 2.7,
          "RANSAC 内点：彩色连线连接匹配点对（显示 80 对）")

# ======================================================================
# 8 对齐与融合
# ======================================================================
slide = add_slide("3.4 图像对齐、曝光补偿与融合")
add_bullets(slide, [
    "**对齐：** 用单应矩阵 H 把图像 1 变换到图像 2 的坐标系；画布取所有变换后角点的外接矩形。",
    "**增益补偿**（Brown & Lowe, 2007）：每幅图像、每个通道一个增益，在重叠区域上最小二乘求解。",
    "**融合：** 距离变换权重的羽化融合，或拉普拉斯多频带融合（5 层金字塔）。",
    "对照实验（图像 2 压暗到 60%%）：重叠区平均 |I1 − I2| 从 %.1f 降到 %.1f。"
    % (exp["exposure_compensation"][0]["overlap_diff_before"],
       exp["exposure_compensation"][0]["overlap_diff_after"]),
], left=0.45, top=1.0, width=12.4, height=2.4, size=14, line_spacing=1.05)
add_image(slide, os.path.join(RES, "sse", "fig_warped.png"), 0.45, 3.45, 12.4, 3.2,
          "对齐到同一坐标系后的两幅图像（融合前）")

# ======================================================================
# 9 结果
# ======================================================================
slide = add_slide("4.1 结果：拼接全景图")
add_image(slide, os.path.join(RES, "sse", "panorama.png"), 0.4, 1.0, 8.8, 4.6,
          "课程测试图的拼接结果（1030×591），多频带融合")
rows = [["阶段", "耗时 (s)"],
        ["SIFT 检测 + 描述", "%.3f" % times["detect"]],
        ["描述子匹配", "%.3f" % times["match"]],
        ["RANSAC + LM", "%.3f" % times["ransac"]],
        ["对齐与融合", "%.3f" % times["warp_blend"]],
        ["总计", "%.2f" % times["total"]]]
add_table(slide, rows, 9.45, 1.35, 3.4, 1.85, size=10)
add_note(slide, "CPU（Intel Core Ultra 5 125H）单线程；全景尺寸 1030×591 像素。"
                "黑色区域是两幅图像之外的画布区域。", top=6.75, left=0.4, width=12.2, size=11)

# ======================================================================
# 10 消融
# ======================================================================
slide = add_slide("4.2 消融实验：比值阈值与 RANSAC 阈值")
add_image(slide, os.path.join(FIG, "fig_chart_ratio.png"), 0.4, 0.9, 6.2, 3.1)
add_image(slide, os.path.join(FIG, "fig_chart_ransac.png"), 6.7, 0.9, 6.2, 3.1)
add_bullets(slide, [
    "比值阈值越大 → 原始匹配越多，但外点也越多；0.75 取得最佳平衡"
    "（%d 个内点，%.1f%% 内点率）。" % (metrics["n_inliers"], 100 * metrics["inlier_ratio"]),
    "RANSAC 阈值 2 px 时保留 %d 个内点，平均误差 %.2f px；阈值更大时引入噪声点，误差略增。"
    % (metrics["n_inliers"], metrics["error"]["forward_inlier_mean_px"]),
    "互相检验剔除 13 个可疑匹配，内点集合不变；RootSIFT 在该图对上内点数略降（248 vs 257）。",
], left=0.45, top=4.1, width=12.4, height=2.4, size=15, line_spacing=1.05)

# ======================================================================
# 11 噪声鲁棒性
# ======================================================================
slide = add_slide("4.3 噪声鲁棒性")
add_image(slide, os.path.join(FIG, "fig_chart_noise.png"), 0.5, 0.95, 7.6, 4.0)
add_bullets(slide, [
    "只对第二幅图像加高斯噪声。",
    "内点数：257（σ=0）→ 246（5）→ 232（10）→ 164（20）→ 151（30）。",
    "σ=30 时仍能求出有效单应矩阵，说明 RANSAC 在起作用。",
], left=8.3, top=1.2, width=4.6, height=3.8, size=15, line_spacing=1.05)

# ======================================================================
# 12 融合对比 + 多图
# ======================================================================
slide = add_slide("4.4 融合方法对比与多图拼接")
add_bullets(slide, [
    "融合对比（图像 2 压暗、关闭增益补偿以暴露接缝）：羽化 vs 多频带。",
    "多图支持：把两两单应矩阵串联到公共参考坐标系；合成的三视图测试重建出 %d×%d 的全景图，"
    "两个图像对的内点率分别为 %.1f%% 与 %.1f%%。"
    % (exp["multi_image"]["panorama_size"][0], exp["multi_image"]["panorama_size"][1],
       100 * exp["multi_image"]["pairs"][0]["inlier_ratio"],
       100 * exp["multi_image"]["pairs"][1]["inlier_ratio"]),
], left=0.45, top=0.9, width=12.4, height=1.6, size=14, line_spacing=1.05)
add_image(slide, os.path.join(RES, "experiments", "blend_feather.png"),
          0.45, 2.6, 6.1, 3.2, "羽化融合（未做增益补偿）")
add_image(slide, os.path.join(RES, "experiments", "blend_multiband.png"),
          6.85, 2.6, 6.1, 3.2, "多频带融合（未做增益补偿）")

# ======================================================================
# 13 讨论
# ======================================================================
slide = add_slide("5. 讨论、局限与展望")
add_bullets(slide, [
    "**效果良好的方面：** 比值检验匹配中有 %.1f%% 通过 RANSAC；全景无明显接缝；"
    "重投影误差 %.2f px。" % (100 * metrics["inlier_ratio"],
                            metrics["error"]["forward_inlier_mean_px"]),
    "**局限：**",
    (1, "单一单应矩阵假设场景为平面或相机纯旋转，近景物体会因视差产生重影"),
    (1, "曝光补偿只有全局增益，不建模渐晕"),
    (1, "未估计相机内参，全景不是度量意义下的重建"),
    (1, "长序列没有全局 bundle adjustment，漂移会累积"),
    "**展望：**",
    (1, "柱面/球面投影，用于更大视角的全景"),
    (1, "bundle adjustment 与接缝驱动（图割）融合"),
    (1, "学习型特征（SuperPoint）或深度拼接方法处理更难的图像对"),
], left=0.45, top=1.0, width=12.4, height=5.6, size=15, line_spacing=1.05)

# ======================================================================
# 14 参考文献
# ======================================================================
slide = add_slide("6. 参考文献")
add_bullets(slide, [
    "D. G. Lowe, \"Distinctive image features from scale-invariant keypoints\", IJCV 60(2): 91–110, 2004.",
    "M. Brown, D. G. Lowe, \"Automatic panoramic image stitching using invariant features\", "
    "IJCV 74(1): 59–73, 2007.",
    "R. Hartley, A. Zisserman, Multiple View Geometry in Computer Vision, 2nd ed., "
    "Cambridge University Press, 2004.",
    "R. Szeliski, \"Image alignment and stitching: a tutorial\", Foundations and Trends in "
    "Computer Graphics and Vision, 2(1): 1–104, 2006.",
    "P. J. Burt, E. H. Adelson, \"A multiresolution spline with application to image mosaics\", "
    "ACM Transactions on Graphics, 2(4): 217–236, 1983.",
    "课程资料：张林，第 4 章（特征检测与匹配）、第 6 章（单应矩阵估计），CVBook，同济大学。",
], left=0.45, top=1.0, width=12.4, height=5.4, size=14, line_spacing=1.05)

# ======================================================================
# 15 复现
# ======================================================================
slide = add_slide("可复现性")
add_bullets(slide, [
    "python scripts/run_panorama.py --images data/sse1.png data/sse2.png --out results --tag sse",
    "python scripts/run_experiments.py",
    "python scripts/make_figures.py",
    "python scripts/make_report.py（英文版） / make_report_zh.py（中文版）",
    "依赖：Python 3.13、numpy、opencv-python、scipy、matplotlib、python-pptx。",
], left=0.45, top=1.0, width=12.4, height=2.5, size=14, line_spacing=1.05)
add_bullets(slide, [
    "仓库结构：",
    (1, "src/ —— 核心实现"),
    (1, "scripts/ —— 命令行、实验、出图与报告脚本"),
    (1, "data/ —— 测试图像"),
    (1, "results/ —— 全景图、图表、指标与实验记录"),
    (1, "report/ —— 英文版与中文版 PPT"),
], left=0.45, top=3.6, width=12.4, height=3.0, size=14)

os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True)
prs.save(OUT_PPTX)
print("saved", OUT_PPTX, "slides:", len(prs.slides))
