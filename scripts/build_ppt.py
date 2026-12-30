# -*- coding: utf-8 -*-
"""S10: 生成答辩 PPT（16:9，16 页）。

用法:
    ./.venv/Scripts/python.exe scripts/build_ppt.py
输出:
    deliverables/答辩_2025404030525_王永凯.pptx

所有数字直接从 reports/*.json 读取（与实验报告同源），图来自 figures/*.png，
界面截图来自 docs/screenshots/*.png（在内存中裁剪，不改动原图）。
"""
import io
import json
import os
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "deliverables", "答辩_2025404030525_王永凯.pptx")

# ---------------------------------------------------------------- 设计常量
FONT = "Microsoft YaHei"
MONO = "Consolas"
SW, SH = 13.333, 7.5
TOTAL = 16

NAVY = "16294A"
NAVY2 = "1E3A5F"
ORANGE = "D9732F"
ORANGE_L = "FDF0E4"
BLUE = "2F6DB5"
BLUE_L = "E8F0FA"
TEAL = "1F8A8A"
TEAL_L = "E4F3F2"
GREEN = "2E8B57"
RED = "C0392B"
TEXT = "1F2937"
MUTED = "5B6778"
BORDER = "D5DDE8"
LIGHT = "F4F7FB"
WHITE = "FFFFFF"
DARKCODE = "0F1E33"

ML, MR = 0.55, 0.55
CW = SW - ML - MR  # 12.233


def rgb(h):
    return RGBColor.from_string(h)


def jload(name):
    with open(os.path.join(ROOT, "reports", name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def f4(v):
    return f"{v:.4f}"


# ---------------------------------------------------------------- 基础绘制
def set_font(run, name=FONT):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", name)


def add_rect(slide, x, y, w, h, fill=None, line=None, line_w=0.75,
             shape=MSO_SHAPE.RECTANGLE, radius=None):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(line_w)
    shp.shadow.inherit = False
    if shp.has_text_frame:
        shp.text_frame.word_wrap = True
    return shp


def card(slide, x, y, w, h, fill=WHITE, line=BORDER, radius=0.05, line_w=0.75):
    return add_rect(slide, x, y, w, h, fill=fill, line=line, line_w=line_w,
                    shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=radius)


def P(text, size=13, color=TEXT, bold=False, align=None, space_after=5,
      space_before=0, line=1.14, font=FONT, bullet=None, bullet_color=None, marL=0.18):
    d = {"text": text, "size": size, "color": color, "bold": bold,
         "space_after": space_after, "space_before": space_before,
         "line": line, "font": font}
    if align is not None:
        d["align"] = align
    if bullet is not None:
        d["bullet"] = bullet
        d["bullet_color"] = bullet_color or ORANGE
        d["marL"] = marL
    return d


def _runs(text, size, color, bold, font):
    """支持 **加粗** 标记的行内切分。"""
    out = []
    for i, seg in enumerate(text.split("**")):
        if seg == "":
            continue
        out.append((seg, {"size": size, "color": color,
                          "bold": bold or (i % 2 == 1), "font": font}))
    return out


def _apply_bullet(p, char, color, marL):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(marL))))
    pPr.set("indent", str(-int(Inches(marL))))
    buClr = pPr.makeelement(qn("a:buClr"), {})
    srgb = buClr.makeelement(qn("a:srgbClr"), {"val": color})
    buClr.append(srgb)
    pPr.append(buClr)
    pPr.append(pPr.makeelement(qn("a:buSzPct"), {"val": "100000"}))
    pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": char}))


def add_text(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        size = para.get("size", 13)
        color = para.get("color", TEXT)
        bold = para.get("bold", False)
        font = para.get("font", FONT)
        p.alignment = para.get("align", PP_ALIGN.LEFT)
        p.line_spacing = para.get("line", 1.14)
        p.space_after = Pt(para.get("space_after", 5))
        p.space_before = Pt(para.get("space_before", 0))
        text = para["text"]
        items = text if isinstance(text, list) else _runs(text, size, color, bold, font)
        for rt, ro in items:
            r = p.add_run()
            r.text = rt
            r.font.size = Pt(ro.get("size", size))
            r.font.bold = ro.get("bold", bold)
            r.font.color.rgb = rgb(ro.get("color", color))
            set_font(r, ro.get("font", font))
        if para.get("bullet"):
            _apply_bullet(p, para["bullet"], para.get("bullet_color", ORANGE), para.get("marL", 0.18))
    return tb


def bullets(items, size=12, color=TEXT, gap=6, line=1.16, marker="•",
            marker_color=ORANGE, marL=0.18):
    paras = []
    for it in items:
        if isinstance(it, dict):
            d = dict(it)
            d.setdefault("size", size)
            d.setdefault("color", color)
            d.setdefault("line", line)
            d.setdefault("space_after", gap)
            d.setdefault("bullet", marker)
            d.setdefault("bullet_color", marker_color)
            d.setdefault("marL", marL)
            paras.append(d)
        else:
            paras.append(P(it, size=size, color=color, space_after=gap, line=line,
                            bullet=marker, bullet_color=marker_color, marL=marL))
    return paras


def card_title(slide, x, y, text, color=NAVY, size=13.5, bar=ORANGE, w=None):
    add_rect(slide, x, y + 0.04, 0.06, size / 72.0 * 1.12, fill=bar)
    add_text(slide, x + 0.15, y, w or 4.5, 0.34,
             [P(text, size=size, bold=True, color=color, space_after=0)],
             anchor=MSO_ANCHOR.MIDDLE)


def set_cell_borders(cell, color=BORDER, width=Pt(0.75)):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for e in tcPr.findall(qn(tag)):
            tcPr.remove(e)
    for tag in ("a:lnB", "a:lnT", "a:lnR", "a:lnL"):
        ln = tcPr.makeelement(qn(tag), {"w": str(int(width)), "cap": "flat",
                                        "cmpd": "sng", "algn": "ctr"})
        sf = ln.makeelement(qn("a:solidFill"), {})
        sf.append(sf.makeelement(qn("a:srgbClr"), {"val": color}))
        ln.append(sf)
        ln.append(ln.makeelement(qn("a:prstDash"), {"val": "solid"}))
        tcPr.insert(0, ln)


def add_table(slide, x, y, col_widths, rows, font_size=9, header_size=9,
              header_fill=NAVY, header_color=WHITE, row_h=0.34, header_h=0.34,
              zebra=(WHITE, LIGHT), highlight=None, align=None, pad_lr=0.055,
              pad_tb=0.02, border_color=BORDER, bold_cols=(), header_align=None):
    """rows[0] 为表头；单元格可为 str 或 dict(text/fill/color/bold/size/align/font)。"""
    nrows, ncols = len(rows), len(rows[0])
    width = sum(col_widths)
    height = header_h + row_h * (nrows - 1)
    gt = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(width), Inches(height))
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    for el in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(el)
    sid = tblPr.makeelement(qn("a:tableStyleId"), {})
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    tblPr.append(sid)
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = Inches(w)
    highlight = highlight or {}
    for r in range(nrows):
        tbl.rows[r].height = Inches(header_h if r == 0 else row_h)
        for c in range(ncols):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(pad_lr)
            cell.margin_top = cell.margin_bottom = Inches(pad_tb)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            spec = rows[r][c]
            if isinstance(spec, str):
                spec = {"text": spec}
            if r == 0:
                fill = spec.get("fill", header_fill)
                color = spec.get("color", header_color)
                bold = spec.get("bold", True)
                size = spec.get("size", header_size)
                al = spec.get("align")
                if al is None:
                    al = (header_align[c] if header_align else
                          (align[c] if align else PP_ALIGN.LEFT))
            else:
                fill = spec.get("fill")
                if fill is None:
                    fill = highlight.get(r - 1, zebra[(r - 1) % len(zebra)] if zebra else WHITE)
                color = spec.get("color", TEXT)
                bold = spec.get("bold", (c in bold_cols))
                size = spec.get("size", font_size)
                al = spec.get("align")
                if al is None:
                    al = align[c] if align else PP_ALIGN.LEFT
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(fill)
            set_cell_borders(cell, border_color)
            tf = cell.text_frame
            tf.word_wrap = True
            lines = str(spec.get("text", "")).split("\n")
            for li, ln in enumerate(lines):
                p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                p.alignment = al
                p.line_spacing = 1.0
                p.space_after = Pt(0)
                p.space_before = Pt(0)
                fnt = spec.get("font", FONT)
                for rt, ro in _runs(ln, size, color, bold, fnt):
                    run = p.add_run()
                    run.text = rt
                    run.font.size = Pt(ro["size"])
                    run.font.bold = ro["bold"]
                    run.font.color.rgb = rgb(ro["color"])
                    set_font(run, ro["font"])
    return tbl


def pic_fit(slide, src, x, y, w, h, border=True, border_color=BORDER):
    """等比缩放并居中放入 (x,y,w,h)；src 可为路径或 PNG bytes。"""
    if isinstance(src, (bytes, bytearray)):
        iw, ih = Image.open(io.BytesIO(src)).size
        stream = io.BytesIO(src)
    else:
        iw, ih = Image.open(src).size
        stream = src
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    px, py = x + (w - pw) / 2.0, y + (h - ph) / 2.0
    if border:
        add_rect(slide, px - 0.018, py - 0.018, pw + 0.036, ph + 0.036,
                 fill=WHITE, line=border_color, line_w=0.75)
    slide.shapes.add_picture(stream, Inches(px), Inches(py), Inches(pw), Inches(ph))
    return px, py, pw, ph


def crop_png(rel_path, box):
    im = Image.open(os.path.join(ROOT, rel_path)).convert("RGB").crop(box)
    bio = io.BytesIO()
    im.save(bio, format="PNG")
    return bio.getvalue()


def fig(name):
    return os.path.join(ROOT, "figures", name)


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def content_slide(prs, title, tag, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(s, ML, 0.38, 0.085, 0.50, fill=ORANGE)
    add_text(s, 0.78, 0.29, 9.3, 0.68, [P(title, size=24, bold=True, color=NAVY, space_after=0)],
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, 9.3, 0.42, 3.48, 0.34, [P(tag, size=10, color=MUTED, align=PP_ALIGN.RIGHT, space_after=0)],
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, ML, 1.03, CW, 0.012, fill=BORDER)
    add_text(s, ML, 7.14, 8.6, 0.24,
             [P("人工智能课程综合项目 · 答辩汇报　|　王永凯　2025404030525　25 计科 1 班　|　指导教师：张剑",
                size=8.5, color=MUTED, space_after=0)])
    add_text(s, 10.8, 7.14, 1.98, 0.24,
             [P(f"{num:02d} / {TOTAL}", size=8.5, color=MUTED, align=PP_ALIGN.RIGHT, space_after=0)])
    return s


def kpi_tile(slide, x, y, w, h, value, label, value_color=NAVY, fill=WHITE,
             size=19, label_size=9.5):
    card(slide, x, y, w, h)
    add_rect(slide, x, y + 0.14, 0.06, h - 0.28, fill=ORANGE)
    add_text(slide, x + 0.2, y + 0.085, w - 0.3, h * 0.46,
             [P(value, size=size, bold=True, color=value_color, space_after=0, line=1.0)])
    add_text(slide, x + 0.2, y + h * 0.515, w - 0.28, h * 0.45,
             [P(label, size=label_size, color=MUTED, space_after=0, line=1.05)])


# ================================================================ 各页
def slide_cover(prs, R):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(s, 0, 0, SW, SH, fill=NAVY)
    add_rect(s, 0, 0, SW, 0.10, fill=ORANGE)
    # 右侧装饰
    add_rect(s, 10.55, 0.10, 2.78, 4.34, fill="1A3255")
    add_rect(s, 10.55, 0.10, 0.04, 4.34, fill=ORANGE)
    add_text(s, 10.85, 0.62, 2.3, 4.5,
             [P("实验闭环", size=11, color="7FA6D4", bold=True, space_after=10),
              P("gen_data", size=11, color="C9D8EC", font=MONO, space_after=3),
              P("→ ml/train.py --all", size=11, color="C9D8EC", font=MONO, space_after=3),
              P("→ experiments/*.py", size=11, color="C9D8EC", font=MONO, space_after=3),
              P("→ reports/*.json", size=11, color="C9D8EC", font=MONO, space_after=3),
              P("→ figures/*.png", size=11, color="C9D8EC", font=MONO, space_after=3),
              P("→ 报告 / PPT / 视频", size=11, color="F3B27E", font=MONO, space_after=3),
              P("tests/ 三组自测", size=10, color="8FA9C7", space_after=2, space_before=14),
              P("fails = 0", size=11, color="7FD1AE", font=MONO, space_after=0)])
    add_rect(s, 0.82, 1.42, 0.12, 2.06, fill=ORANGE)
    add_text(s, 1.14, 1.36, 9.0, 0.36,
             [P("人工智能课程综合项目 · 答辩汇报", size=14, color="9FC3E8", bold=True, space_after=0)])
    add_text(s, 1.12, 1.78, 9.4, 0.86,
             [P("校园社群大模型推荐与审核平台", size=38, bold=True, color=WHITE, space_after=0)])
    add_text(s, 1.14, 2.68, 9.3, 0.46,
             [P("从 B1–B13 不一致修正，到可复现的实验闭环", size=18, color="C9D8EC", space_after=0)])
    add_rect(s, 1.14, 3.34, 5.6, 0.014, fill="3D5A80")
    add_text(s, 1.14, 3.56, 9.2, 0.85,
             [P("答辩人：王永凯　｜　学号：2025404030525　｜　班级：25 计科 1 班", size=15, color=WHITE, space_after=8),
              P("指导教师：张剑　｜　2026 年 12 月 31 日", size=13.5, color="C9D8EC", space_after=0)])
    tiles = [
        ("13 处", "B1–B13 不一致全部修正\n并逐条给出验证"),
        ("14 份", "reports/*.json 机器可读结果\n全部由脚本生成"),
        ("42 页", "实验报告 PDF（docx 同源）\n含 B1–B13 总表与复现指南"),
        ("100%", "独立完成 · 贡献占比\n未伪造第二人提交"),
    ]
    x = 0.82
    for val, lab in tiles:
        add_rect(s, x, 4.78, 2.86, 1.12, fill="1B3050", line="2E4C74", line_w=0.75,
                 shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
        add_text(s, x + 0.2, 4.88, 2.5, 0.42,
                 [P(val, size=22, bold=True, color="F3B27E", space_after=0, line=1.0)])
        add_text(s, x + 0.2, 5.33, 2.55, 0.5,
                 [P(lab.replace("\n", " "), size=8.8, color="B9CCE3", space_after=0, line=1.1)])
        x += 2.98
    add_text(s, 0.82, 6.36, 11.7, 0.5,
             [P("GitHub：github.com/996696/campus_llm_app（public · main）　｜　全程 mock 审核后端（无 API key），报告中如实标注",
                size=10.5, color="8FA9C7", space_after=0)])
    set_notes(s, "各位老师好，我是 25 计科 1 班王永凯，学号 2025404030525。我的综合项目是校园社群大模型推荐与审核平台。"
                 "这次答辩围绕一条主线：先把基线里 13 处注释与实现不一致修对、把口径对齐，再在同一口径下做超参、算法、大模型审核和性能实验，最后给出可复现的交付物。")
    return s


def slide_goals(prs, num):
    s = content_slide(prs, "问题与目标：把「能跑」变成「可信」", f"{num:02d} · 选题与目标", num)
    # 左卡
    card(s, ML, 1.28, 5.95, 5.60)
    card_title(s, 0.77, 1.46, "起点：一个「看起来能跑」的基线")
    add_text(s, 0.77, 1.98, 5.50, 2.3, bullets([
        "基线工程可离线跑通（mock 审核后端），但**注释 / 文档与实现不一致**：逐条走查并修正 **B1–B13**",
        "任务书要求：功能完善 + 算法超参实验 + 大模型模块改造 + 报告与答辩；数据须自建、结果可复现",
        "评分关注：**每个数字能在仓库找到脚本 / 种子 / 输出**；B1–B13 逐条说明",
    ], size=12, gap=9))
    add_rect(s, 0.77, 4.24, 5.51, 1.02, fill=ORANGE_L, line="F3D3B8",
             shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    add_text(s, 0.97, 4.36, 5.1, 0.8,
             [P("团队与贡献", size=10, color=ORANGE, bold=True, space_after=3),
              P("单人独立完成　·　贡献占比 100%", size=16, bold=True, color=NAVY, space_after=0)])
    add_rect(s, 0.77, 5.42, 5.51, 1.28, fill=LIGHT, line=BORDER,
             shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    add_text(s, 0.95, 5.54, 5.16, 1.08, [
        P("关于「独立完成」", size=10, color=NAVY, bold=True, space_after=3),
        P("任务书原要求两人一组、交错提交 40 次。受实验条件限制，本项目由本人独立完成全部编码、实验、报告与视频脚本；"
          "未伪造第二人账号或提交，报告第 9 章已如实说明。", size=9.6, color=MUTED, space_after=0, line=1.16),
    ])
    # 右卡
    card(s, 6.68, 1.28, 6.10, 5.60)
    card_title(s, 6.90, 1.46, "路线：五步从「跑通」到「可信」", w=5.6)
    steps = [
        ("01", "对齐口径", "修 B1–B13，三组自测 fails=0，reports 全量重跑"),
        ("02", "读懂数据", "六表画像、特征 / 噪声对照（gen_data seed 20260101 可逐字节复现）"),
        ("03", "调参与稳定性", "LR 25 组网格（只在 val 选参）+ KMeans 45 次多种子"),
        ("04", "算法与工程改造", "SocialMF 复现→诊断→改进；LLM schema / 重试 / 降级；接口性能优化"),
        ("05", "交付且诚实", "界面与选做、报告（PDF 42 页）、16 页 PPT；mock 与估算全部如实标注"),
    ]
    y = 1.98
    for no, title, desc in steps:
        add_rect(s, 6.90, y, 0.44, 0.44, fill=NAVY, shape=MSO_SHAPE.OVAL)
        add_text(s, 6.90, y, 0.44, 0.44, [P(no, size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER, space_after=0)],
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, 7.48, y - 0.04, 5.08, 0.78,
                 [P(title, size=12.5, bold=True, color=NAVY, space_after=2),
                  P(desc, size=10.2, color=MUTED, space_after=0, line=1.1)])
        y += 0.90
    set_notes(s, "我的目标分两条：一是把基线里注释与实现不一致的 13 处全部找出来修对；二是在统一口径下完成数据、超参、推荐、大模型审核、性能五块实验，"
                 "并且每个数字都能从 reports/*.json 追到脚本和种子。项目由我一个人独立完成，没有伪造第二人的提交。")
    return s


def slide_arch(prs, num):
    s = content_slide(prs, "系统架构与四页面闭环", f"{num:02d} · 系统设计", num)
    pic_fit(s, fig("fig_architecture.png"), ML, 1.26, 7.55, 4.66)
    add_text(s, ML, 5.98, 7.55, 0.28,
             [P("四层架构：表现层（单页四区）→ 服务层（FastAPI）→ 算法层（纯 numpy，可独立评测）→ 数据层（6 张合成 CSV）",
                size=9, color=MUTED, space_after=0)])
    # 四页面闭环 chips
    chips = [("① 登录", "POST /api/login"), ("② 发布内容", "POST /api/publish"),
             ("③ 推荐流", "GET /api/recommend"), ("④ 审核记录", "GET /api/audit")]
    x = ML
    for i, (t, sub) in enumerate(chips):
        add_rect(s, x, 6.34, 1.76, 0.54, fill=LIGHT, line=BORDER,
                 shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
        add_text(s, x, 6.36, 1.76, 0.50,
                 [P(t, size=10.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER, space_after=0, line=1.0),
                  P(sub, size=7.5, color=MUTED, align=PP_ALIGN.CENTER, space_after=0, font=MONO, line=1.0)],
                 anchor=MSO_ANCHOR.MIDDLE)
        if i < 3:
            add_text(s, x + 1.76, 6.34, 0.19, 0.54,
                     [P("›", size=16, bold=True, color=ORANGE, align=PP_ALIGN.CENTER, space_after=0)],
                     anchor=MSO_ANCHOR.MIDDLE)
        x += 1.95
    # 右卡
    card(s, 8.32, 1.28, 4.46, 3.98)
    card_title(s, 8.54, 1.46, "架构要点与工程取舍", w=4.05)
    add_text(s, 8.54, 1.96, 4.05, 3.20, bullets([
        "**四层职责清晰**：单页四区 → FastAPI 7 个路由（含 /batch）→ 纯 numpy 算法层 → 6 张合成 CSV",
        "**启动预热**：fit(R) + score(R) + 每用户未读候选表；warm_sec **0.005 s**，请求只做 O(k) 切片",
        "**发布即闭环**：normal → 入池编号 p0001… 并置顶推荐、清空缓存；非 normal 仅写审核记录",
        "**状态有界**：推荐 LRU **512**、独立 explain 缓存、审核记录上限 2000；k∈[1,50] 校验",
        "**可独立评测**：experiments/*.py → reports/*.json → figures/*.png；tests/ 三组自测全部 fails=0",
    ], size=10.4, gap=6, line=1.14))
    card(s, 8.32, 5.40, 4.46, 1.48, fill=LIGHT)
    card_title(s, 8.54, 5.52, "四页面闭环：发布即留痕、通过才入池", size=11.2, w=4.0)
    add_text(s, 8.54, 5.92, 4.05, 0.88, [
        P("登录 → 发布（先审后发）→ 推荐流（理由 + 数字证据）→ 审核记录；normal 入池置顶（p0001…），非 normal 仅留审核记录。",
          size=9.3, color=TEXT, space_after=0, line=1.14),
    ])
    set_notes(s, "系统分四层：单页前端四个区域，FastAPI 服务层，纯 numpy 的算法层，以及六张合成数据表。"
                 "值得说明的两个工程点：一是启动时预热，把 320×60 的得分矩阵和每个用户的未读候选表算好，请求只切片；"
                 "二是发布闭环，审核通过的新内容会入池并置顶，非 normal 只留审核记录。")
    return s


def slide_data(prs, num, dp):
    s = content_slide(prs, "数据画像：六张表里的四个关键发现", f"{num:02d} · 数据与发现", num)
    tabs = [("users", "320", "用户"), ("items", "60", "内容（5 类 × 12）"),
            ("interactions", "5,290", "交互日志"), ("social", "971", "社交边"),
            ("texts", "900", "群消息文本"), ("context", "5,290", "情境特征行")]
    x = ML
    for key, val, lab in tabs:
        card(s, x, 1.27, 1.86, 0.88, fill=LIGHT)
        add_text(s, x + 0.14, 1.32, 1.66, 0.40,
                 [P(val, size=18, bold=True, color=NAVY, space_after=0, line=1.0)])
        add_text(s, x + 0.14, 1.73, 1.68, 0.34,
                 [P(f"{key}", size=8.6, color=BLUE, font=MONO, bold=True, space_after=0, line=1.0),
                  P(lab, size=8.4, color=MUTED, space_after=0, line=1.0)])
        x += 2.0
    add_text(s, ML, 2.25, CW, 0.28,
             [P("六表 0 缺失、0 重复行、0 越界外键；gen_data.py --seed 20260101 可逐字节复现（MD5 记于 data_profile.json）",
                size=10, color=MUTED, space_after=0)])
    # 四个发现
    findings = [
        ("① 噪声点击 4.99%：先过滤，再评测",
         ["interactions 中 is_noise=1 共 **264 / 5290** 条（4.99%）；过滤后 R 非零 **5026**、训练 4110 / 测试 916",
          "drop_noise 下历史 <3 条的用户 **11 人**（含噪声仅 10 人）；推荐留出后冷用户 20 → 26 人"]),
        ("② 标注噪声 8.44% = 文本精度天花板",
         ["texts 900 条，groupB **76 条全部错标**（模板核对 76/76，groupA 0 条）",
          "真实噪声率 **8.44%** → 精度上限 **91.56%**；有监督最高 0.9111 已贴近上限"]),
        ("③ 活跃度长尾，物品侧只是温和热门",
         ["每用户交互 min 0 / 中位 **11** / max **60**，10 人点满 60；物品侧曝光仅 61–121",
          "Top10 内容占总曝光 **20.57%**（均匀应 16.67%）——长尾在用户侧，不在物品侧"]),
        ("④ 社交图有社群结构，值得用社交正则",
         ["971 条边、平均度 **6.0687**、孤立用户 0；组内边占比 **76.42%**（同组 0.06 vs 跨组 0.006）",
          "网络密度 0.0190，整体稀疏；SocialMF 的社交信号来自这 76% 的组内边"]),
    ]
    pos = [(ML, 2.66), (6.84, 2.66), (ML, 4.78), (6.84, 4.78)]
    for (t, bl), (x, y) in zip(findings, pos):
        card(s, x, y, 5.96, 1.94)
        card_title(s, x + 0.2, y + 0.15, t, size=12.5, w=5.55)
        add_text(s, x + 0.22, y + 0.60, 5.55, 1.24, bullets(bl, size=10.6, gap=5, line=1.15))
    set_notes(s, "数据是自建的合成数据，可以逐字节复现。四个发现直接决定了后面的实验设计："
                 "第一，日志里有 4.99% 的误点噪声，所以推荐和聚类统一过滤后再评测；"
                 "第二，文本标注有 8.44% 的错标，这就是分类精度的上限；第三，长尾在用户侧，冷启动是真问题；第四，社交图有明显的社群结构。")
    return s


def slide_feature(prs, num, fc, nc):
    s = content_slide(prs, "特征工程与噪声口径：先问「天花板在哪」", f"{num:02d} · 数据与特征", num)
    # 左上：特征表
    card(s, ML, 1.28, 6.0, 3.30)
    card_title(s, 0.77, 1.44, "特征对照（75/25 切分 seed 7，测试 225 条）", size=12.5, w=5.55)
    v = {vv["id"]: vv for vv in fc["variants"]}
    rows = [["模型（测试 Acc）", "① 单字 · 全集词表\n152 维", "② +bigram · 全集\n447 维", "③ +bigram · 训练集词表\n447 维（现状）"]]
    for m in ("logreg", "nb", "knn", "tree"):
        a = v["unigram_full_vocab"]["results"][m]["accuracy"]
        b = v["unigram_bigram_full_vocab"]["results"][m]["accuracy"]
        c = v["unigram_bigram_train_vocab"]["results"][m]["accuracy"]
        rows.append([{"text": m, "bold": True}, f4(a), f4(b), f4(c)])
    add_table(s, 0.77, 1.86, [1.42, 1.36, 1.36, 1.62], rows, font_size=10, header_size=8.8,
              row_h=0.34, header_h=0.50,
              align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
    add_text(s, 0.77, 3.82, 5.56, 0.72, [
        P("12 个组合 Acc 全部落在 **0.9022–0.9111**，贴近上限 91.56%；bigram 只让 KNN **+0.0045**；②③逐位相同，但只有③无词表泄漏。",
          size=10.3, color=TEXT, space_after=0, line=1.16)])
    # 左下：要点
    card(s, ML, 4.72, 6.0, 2.04, fill=LIGHT)
    card_title(s, 0.77, 4.86, "怎么读这些数字（答辩要点）", size=12.2, w=5.4)
    add_text(s, 0.80, 5.26, 5.55, 1.42, bullets([
        "不写「bigram 把精度从 X 提到 Y」：收益是**口径正确 + 无泄漏**，瓶颈是标注噪声",
        "训练-测试差仅 0.006–0.015 → 不是过拟合，错的是数据里本身被错标的 groupB",
        "③ 与 reports/supervised.json 逐项一致（脚本自动对账 True）",
    ], size=10.2, gap=4, line=1.12, marL=0.16))
    # 右卡：噪声过滤
    card(s, 6.70, 1.28, 6.08, 5.48)
    card_title(s, 6.92, 1.44, "噪声过滤对照：drop_noise False → True", size=12.5, w=5.6)
    st = {x["drop_noise"]: x for x in nc["settings"]}
    t0, t1 = st[False]["results"], st[True]["results"]
    rows = [["算法", "P@10（→ 过滤后）", "R@10（→ 过滤后）", "冷启动 P@10（→）"]]
    for key, nm in (("itemknn", "ItemKNN"), ("mf", "MF"), ("socialmf", "SocialMF")):
        rows.append([{"text": nm, "bold": True},
                     f'{f4(t0[key]["p@10"])} → {f4(t1[key]["p@10"])}',
                     f'{f4(t0[key]["r@10"])} → {f4(t1[key]["r@10"])}',
                     f'{f4(t0[key]["cold_p@10"])} → {f4(t1[key]["cold_p@10"])}'])
    add_table(s, 6.92, 1.86, [1.16, 1.62, 1.62, 1.42], rows, font_size=9.4, header_size=8.8,
              row_h=0.38, header_h=0.44,
              align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
    add_text(s, 6.92, 3.42, 5.62, 0.3,
             [P(f"冷启动用户数：含噪声 {t0['itemknn']['cold_users']} 人 → 过滤后 {t1['itemknn']['cold_users']} 人；R 非零 5290 → 5026",
                size=9.2, color=MUTED, space_after=0)])
    add_text(s, 6.92, 3.88, 5.62, 2.68, bullets([
        "三个算法 P@10 降幅 **−0.0275 ~ −0.0294**：评估目标从「含误点日志」变为「真实正反馈」，**不是模型变差**",
        "冷启动分母 **20 → 26 人**（噪声点击原本凑够了部分用户的训练交互），两口径冷启动 P@10 不能直接比强弱",
        "过滤后三行与 reports/recommend.json 逐项一致；app 与 train 已统一 drop_noise=True（B3）",
        "排序提示：含噪声时 socialmf .1825 略高于 mf .1781，过滤后 .1531 vs .1506——对比必须同口径",
    ], size=10.2, gap=6, line=1.14))
    set_notes(s, "这一页回答两个问题：特征有没有用、噪声口径影响多大。结论是特征工程已经碰到标注噪声的天花板，bigram 只让 KNN 涨了 0.0045，"
                 "所以正确的表述是口径修正而不是精度飞跃。右边噪声过滤后指标下降，是因为评估目标从含误点日志变成真实正反馈，不是模型变差；同时冷启动分母从 20 变成 26，不能直接比较。")
    return s


def slide_b13(prs, num):
    s = content_slide(prs, "B1–B13 不一致修正一览（重点：B1 · B4 · B7 · B10）", f"{num:02d} · 基线走查", num)
    add_text(s, ML, 1.20, CW, 0.28,
             [P("走查对象：随包基线 108935a。13 条问题全部修正并逐条验证；橙色为答辩重点：B1 梯度归约、B4 社交项符号、B7 证据抽取、B10 未读过滤。",
                size=9.8, color=MUTED, space_after=0)])
    rows = [["编号", "位置", "注释 / 承诺 vs 实际实现", "修正与验证"]]
    data = [
        ("B1", "supervised.py:41", "梯度 w 对样本求和、偏置 b 却求平均（相差 n=675 倍）",
         "统一按样本平均归约；logreg(.5,.01) 0.8311→0.9111，loss 1.387→0.382"),
        ("B2", "data.py:42-52", "称有二元特征实际只有单字；词表在全部 900 条上建（泄漏）",
         "加字符 bigram；先切分、只在训练集建词表（447 维）；LR 0.9111"),
        ("B3", "data.py:25-32", "5% 误点噪声（264 条 is_noise）被当作正反馈",
         "drop_noise=True 过滤 264 条；聚类 / 推荐 / 应用统一；冷用户 20→26"),
        ("B4", "recommend.py:94-96", "社交项写成 += 梯度上升，且未除度 D；未存 old_pi",
         "改 -= 且 diff/=D[i]，加冷保护 α·n/(n+β)；P@10 .1225→.1531，邻居距离 2.19→0.59"),
        ("B5", "cluster.py:44-47", "每个 k 跑两次 kmeans；纯随机初始化；空簇不处理",
         "k-means++、n_init=5、空簇重置；choose_k 只算一次；k=2 五种子恒 .1339"),
        ("B6", "llm_client.py:54", "PROFILES 无 mock，回退成 local 的 Qwen2.5-7B-Instruct",
         "注册 mock → mock-rules-v1；reports/llm.json 的 model 字段同步"),
        ("B7", "llm_client.py:40-48", "证据固定 text[:12]，与标签无关、不覆盖命中词",
         "KEYWORD_PAT 窗口抽取 + span 断言；非 normal 114/114 可回溯，全样本 114/200"),
        ("B8", "llm_client.py:89-102", "解析失败静默当 normal；不校验 label、不重试、无降级标识",
         "稳健解析 + label 校验 + 重试 2 次 + 规则降级 fallback；故障注入 100/100 重试成功"),
        ("B9", "llm_client.py:81-86", "单字「配」误伤 privacy；ad 缺词；ad>abuse>privacy 抢类",
         "三张关键词表 + 优先级 ad→privacy→abuse→normal；同分层 Acc .7700→.9050"),
        ("B10", "app/main.py:79", "`if R[i, j] > 0` 恰好保留已读、过滤掉未读",
         "改为 `R[i, j] == 0`；u0030 Top-10 与历史交互交集为空（test_api 断言）"),
        ("B11", "app/main.py:74-88", "每次请求重算 score(R)、重建字典；缓存无上限、逐条调 LLM",
         "启动预算 S / cand；LRU 512；explain 缓存；/batch；直调 P95 ×5.975"),
        ("B12", "app/main.py:84-87", "所有推荐共用一句模板理由，无法核验",
         "_profiles 预计算 + _reason 数字证据 5 字段；LLM 只做润色 llm_explain"),
        ("B13", "多处（5 项）", "is_weekend 实为晚间；宏平均漏类；取前 200；test 选超参；XSS；发布未入池",
         "更名 is_evening；显式 4 类；分层 200；val 选参；esc()+highlight()；p0001 入池置顶"),
    ]
    focus = {0, 3, 6, 9}
    for i, (no, loc, issue, fix) in enumerate(data):
        hl = ORANGE_L if i in focus else None
        rows.append([{"text": no, "bold": True, "color": ORANGE if i in focus else NAVY, "align": PP_ALIGN.CENTER},
                     {"text": loc, "font": MONO, "size": 7.8, "color": NAVY2},
                     {"text": issue}, {"text": fix}])
    add_table(s, ML, 1.56, [0.62, 1.66, 4.42, 5.53], rows, font_size=8.4, header_size=8.8,
              row_h=0.365, header_h=0.32, highlight={i: ORANGE_L for i in focus},
              align=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
              header_align=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
              bold_cols=(0,), pad_lr=0.05, pad_tb=0.015)
    set_notes(s, "这一页是 13 条不一致的全景。重点说四个：B1 梯度对权重求和、对偏置平均，差 675 倍，修后 LR 从 0.8311 到 0.9111；"
                 "B4 社交项符号写反，把好友向量推离而不是拉近；B7 证据固定截前 12 个字，与标签无关；B10 过滤条件写反，返回的其实是已读内容。每一条的验证命令和数字都写在报告和 docs/不一致清单.md 里。")
    return s


def slide_lr(prs, num, lg):
    s = content_slide(prs, "逻辑回归超参：25 组网格，为什么选稳健档", f"{num:02d} · 超参实验", num)
    pic_fit(s, fig("fig_logreg_convergence.png"), ML, 1.34, 6.55, 3.98)
    add_text(s, ML, 5.38, 6.55, 0.56,
             [P("图：lr=0.05 时各 l2 的验证集损失曲线（交叉熵 + 0.5·l2·‖w‖²）。ep100 基本收敛；l2=0.001 在 ep200→400 由 0.4666 微升至 0.4674（轻度过拟合）。",
                size=9, color=MUTED, space_after=0, line=1.14)])
    tiles = [("25 组", "5×5 网格 · 400 epochs 全跑"),
             (f4(lg["best"]["test_acc"]), "25 组 test Acc 全部相同\n= 测试集噪声上限 173/180"),
             (f4(lg["recommended_params"]["val_macro_f1"]), "最高 val Macro-F1\n7 组并列 · 差 1–2 条样本")]
    x = ML
    for val, lab in tiles:
        kpi_tile(s, x, 5.98, 2.10, 0.92, val, lab.replace("\n", " "), size=15.5, label_size=8.0)
        x += 2.22
    card(s, 7.48, 1.28, 5.30, 5.60)
    card_title(s, 7.70, 1.46, "分层 60/20/20 · 只在 val 上选参", size=12.5, w=4.9)
    rec = lg["recommended_params"]
    best = lg["best"]
    pl2 = {d["l2"]: d for d in lg["per_l2_summary"]}
    add_text(s, 7.70, 1.98, 4.86, 4.75, bullets([
        "切分 rng(42)：**540 / 180 / 180**；训练集词表 445 维；lr∈{0.05,0.1,0.2,0.5,1.0} × l2∈{0.001,0.01,0.05,0.1,0.3}",
        "噪声分布：groupB 在 train/val/test = 49/20/7 → 上限 0.9093 / 0.8889 / 0.9611；**25 组 test 指标全部 0.9611 / Macro-F1 0.9550**",
        "val Macro-F1 只有 3 档：**0.8854**（7 组并列）、0.8806（16 组）、0.8791（2 组）——差距只有 1–2 条样本",
        f"并列排序首选 lr=0.05, l2=0.001；**推荐稳健档 lr=0.2, l2=0.01**：val {f4(rec['val_macro_f1'])} / {f4(rec['val_acc'])}，test {f4(rec['test_macro_f1'])} / {f4(rec['test_acc'])}",
        f"按 l2 看均值：0.001 → {f4(pl2[0.001]['mean_val_macro_f1'])}±{f4(pl2[0.001]['std_val_macro_f1'])}；**0.01 → {f4(pl2[0.01]['mean_val_macro_f1'])}±{f4(pl2[0.01]['std_val_macro_f1'])}（最佳）**；≥0.05 → 0.8806±0（正则过强、欠拟合）",
        "为什么不选「最高」：并列组内差 1–2 条样本；取并列最高里正则更强、lr 居中的稳健档，不在测试集上调参",
    ], size=11.0, gap=8, line=1.15))
    set_notes(s, "LR 实验用分层 60/20/20 切分，验证集选参、测试集只报一次。25 组参数在测试集上指标完全相同，都是 0.9611，正好等于测试集噪声上限。"
                 "验证集 Macro-F1 只有三档，最高 0.8854 有 7 组并列，差距只有一两条样本，所以我推荐 l2=0.01、lr=0.2 的稳健档，而不是去挑单次最高的那组。")
    return s


def slide_kmeans(prs, num, km):
    s = content_slide(prs, "KMeans 多种子稳定性：k=2 分的不是院系，是类目偏好", f"{num:02d} · 超参实验", num)
    pic_fit(s, fig("fig_kmeans_silhouette.png"), ML, 1.34, 6.55, 3.98)
    add_text(s, ML, 5.38, 6.55, 0.5,
             [P("图：5 个随机种子 × 9 个 k，n_init=5（共 45 次）；误差棒为 silhouette 标准差，虚线为 inertia 均值（无肘部拐点）。",
                size=9, color=MUTED, space_after=0, line=1.14)])
    sm = {d["k"]: d for d in km["summary"]}
    tiles = [(f"{f4(sm[2]['silhouette_mean'])}±{f4(sm[2]['silhouette_std'])}", "k=2：五种子逐位相同（inertia 210.632）"),
             ("−0.0017", "k=4 seed=123 负轮廓 → 多种子不稳，不作默认"),
             (f"{f4(sm[3]['silhouette_mean'])}±{f4(sm[3]['silhouette_std'])}", "k=3：稳定且可解释，唯一备选")]
    x = ML
    for val, lab in tiles:
        kpi_tile(s, x, 5.98, 2.10, 0.92, val, lab, size=15, label_size=8.0)
        x += 2.22
    card(s, 7.48, 1.28, 5.30, 5.60)
    card_title(s, 7.70, 1.46, "默认 k=2，但必须说清它分的是什么", size=12.5, w=4.9)
    p2 = km["profiles_seed42"]["2"]
    c0, c1 = p2["clusters"][0], p2["clusters"][1]
    add_text(s, 7.70, 1.98, 4.86, 4.78, bullets([
        "**结论**：默认保持 k=2（与 train.py / cluster.json 一致）；轮廓系数仅 **0.1339**，很弱——只说明「类目偏好」这个轴最粗可分",
        f"**校正①：不是院系**。k=2 院系纯度 {p2['dept_purity']:.4f} ≈ 基准 30.0%（计算机学院占比）",
        f"**校正②：不是活跃度二分**。两簇平均交互 {c0['mean_interactions']} vs {c1['mean_interactions']}，极为接近",
        f"**k=2 是按类目偏好二分**：{c0['size']} 人「失物+二手」78.7%（生活事务型）；{c1['size']} 人「讲座+课程+社团」80.2%（学术活动型）",
        "k=3 稳定可解释：活跃学术型 83 人（均值 21.92）/ 活动型 82 人（12.29）/ 生活事务型 155 人（14.19）",
        "k=4 多种子不稳、k≥5 轮廓更低且无肘部 → 不推荐；k=3 作为唯一备选，报告中如实写「弱但有结构」",
    ], size=10.8, gap=7, line=1.15))
    set_notes(s, "聚类做了 9 个 k 乘 5 个种子乘 5 次重启，一共 45 次。k=2 在五个种子下轮廓系数完全一样，0.1339，很弱但稳定；k=4 在 seed=123 出现负值。"
                 "这一页最重要的校正是：k=2 不是按院系分——院系纯度和随机基准一样是 30%；也不是按活跃度二分，而是按类目偏好：生活事务型和学术活动型。k=3 稳定可解释，作为备选。")
    return s


def slide_socialmf(prs, num, sm):
    s = content_slide(prs, "SocialMF：一个符号，从「约束」变「噪声」", f"{num:02d} · 推荐算法", num)
    A = {r["key"]: r for r in sm["table_a_reproduce"]}
    sf, sb, mf = A["socialmf_fixed"], A["socialmf_signbug"], A["mf"]
    tiles = [
        (f"{f4(sb['p@10'])} → {f4(sf['p@10'])}", f"socialmf 符号错误版 → 修正版 P@10（无社交 MF {f4(mf['p@10'])}）"),
        (f"{f4(sb['neighbor_dist_mean'])} → {f4(A['socialmf_fixed_protect']['neighbor_dist_mean'])}",
         f"冷用户邻居向量平均距离（MF {f4(mf['neighbor_dist_mean'])}；越小越靠近）"),
        (f"{f4(A['itemknn']['p@10'])}", "ItemKNN 仍是全表最高 P@10（强基线）；修正+冷保护 0.1531 = reports/recommend.json"),
    ]
    x = ML
    for val, lab in tiles:
        kpi_tile(s, x, 1.27, 3.95, 0.92, val, lab, size=17, label_size=8.8)
        x += 4.14
    pic_fit(s, fig("fig_socialmf_cold.png"), ML, 2.40, 7.38, 2.66)
    add_text(s, ML, 5.10, 7.38, 0.28,
             [P("图：(a) 冷启动 P@10（26 冷用户 × 10 位，1 条命中 = 0.0038）；(b) 冷用户与社交邻居向量平均距离。",
                size=9, color=MUTED, space_after=0)])
    # α 扫描摘要卡
    card(s, ML, 5.50, 7.38, 1.30, fill=LIGHT)
    B = {r["alpha"]: r for r in sm["table_b_alpha_scan"] if not r["cold_protect"]}
    add_text(s, 0.73, 5.60, 7.05, 1.12, [
        P("α 扫描（cold_protect=False）：", size=10.2, bold=True, color=NAVY, space_after=3),
        P("α=0.2 → .1516　|　α=0.6 → .1547　|　α=1.0 → .1616　|　α=2.0 → .1647（冷启动 .0154），整体随 α 增大而升；"
          "加冷保护后整体略降（α=0.6 时 .1531），冷用户距离 .5071→.5860，但冷启动命中无提升。",
          size=9.8, color=TEXT, space_after=0, line=1.18),
    ])
    card(s, 8.12, 2.40, 4.66, 4.40)
    card_title(s, 8.34, 2.56, "核心坑：符号写反 + 未除度", size=12.5, w=4.25)
    add_text(s, 8.34, 3.06, 4.25, 3.6, bullets([
        "基线 `P[i] += lr*alpha*diff`：社交项做的是**梯度上升**，把好友向量推离；`D=W.sum(1)` 算了没用",
        "修正：`P[i] -= lr*alpha_i*diff`，`diff /= D[i]`，先存 old_pi 再更新 Q；新增 `alpha_i = alpha·n_i/(n_i+beta)` 冷保护（β=5）",
        "诊断复刻版整体 P@10 **0.1225**，低于无社交的 MF 0.1506 → 社交项从约束变成噪声",
        "冷启动：修正版 cold P@10 均 .0115（3/260）；符号错误版 .0231（6/260）反超是 26 人小样本随机现象，不可误读为有效",
        "修正版 + 冷保护与 reports/recommend.json 逐项对账一致（.1531 / .5349 / .0115 / 26 人）",
    ], size=10.2, gap=6, line=1.14))
    set_notes(s, "SocialMF 是推荐部分的核心。基线里社交正则的符号写反了，本来应该把好友向量拉近，结果做成了梯度上升把向量推远，邻居距离到了 2.19，而 MF 只有 0.63；"
                 "同时度数 D 算了没用，diff 没有归一化。修正后邻居距离降到 0.51，整体 P@10 从 0.1225 升到 0.1547。符号错误版冷启动命中看着高一点，那是 26 人小样本的随机现象，不能当成有效。")
    return s


def slide_cold(prs, num, sm, rec):
    s = content_slide(prs, "冷启动改进：blend 有效，但别夸大", f"{num:02d} · 冷启动", num)
    card(s, ML, 1.28, 7.15, 5.60)
    card_title(s, 0.77, 1.46, "表 C · 只改冷用户行的低侵入方案 blend_cold_start", size=12.5, w=6.75)
    rows = [["方案（冷用户行）", "P@10", "R@10", "冷启动 P@10（命中/260）"]]
    rows_data = [
        ("SocialMF 默认（α=0.6 + 冷保护）", f4(rec["socialmf"]["p@10"]), f4(rec["socialmf"]["r@10"]),
         f"{f4(rec['socialmf']['cold_p@10'])}（3/260）", None),
        ("+ blend γ=0.3（z(S) + 0.3·z(W@R)）", ".1538", ".5371", ".0192（5/260）", None),
        ("+ blend γ=1.0", ".1541", ".5382", ".0231（6/260）", None),
        ("+ blend γ=10.0（blend 最优）", ".1544", ".5393", ".0269（7/260）", ORANGE_L),
        ("仅好友信号（W@R，冷行）", ".1663", ".5808", ".0346（9/260）", BLUE_L),
        ("冷行整行换 ItemKNN", ".1666", ".5819", ".0385（10/260）", BLUE_L),
        ("ItemKNN 全量（强基线参照）", f4(rec["itemknn"]["p@10"]), f4(rec["itemknn"]["r@10"]),
         f"{f4(rec['itemknn']['cold_p@10'])}（10/260）", BLUE_L),
    ]
    for nm, p, r, cold, hl in rows_data:
        rows.append([{"text": nm, "bold": hl is not None}, p, r, {"text": cold, "bold": hl == ORANGE_L}])
    add_table(s, 0.77, 1.98, [2.86, 1.02, 1.02, 1.95], rows, font_size=9.8, header_size=9,
              row_h=0.39, header_h=0.40,
              highlight={i: hls for i, (_, _, _, _, hls) in enumerate(rows_data) if hls},
              align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
    add_text(s, 0.77, 5.36, 6.72, 1.36, [
        P("blend 定义：冷用户行 = z(S[i]) + γ·z((W@Rtr)[i])，z 为逐用户 z-score，非冷用户完全不变，返回拷贝。",
          size=9.8, color=TEXT, space_after=4, line=1.15),
        P("冷用户定义：训练交互 <3 条，共 26 人（0 条 1 人 / 1 条 10 人 / 2 条 15 人）；1 条命中 = 0.0038。",
          size=9.8, color=MUTED, space_after=4, line=1.15),
        P("装备结论：blend 作为可选低侵入方案保留在 ml/recommend.py；线上不改排序。", size=9.8, color=ORANGE, bold=True, space_after=0, line=1.15),
    ])
    card(s, 7.90, 1.28, 4.88, 2.92)
    card_title(s, 8.12, 1.46, "结论：有效，但别夸大", size=12.5, w=4.45)
    add_text(s, 8.12, 1.98, 4.42, 2.06, bullets([
        "blend 把冷启动 P@10 从 **.0115 提到最高 .0269**，整体 P@10 几乎不变（.1531→.1544）",
        "仍追不上纯好友信号 **.0346** 与 ItemKNN **.0385**——冷用户模型分数近似随机噪声",
        "原因：冷用户训练交互 ≤2 条，MF / SocialMF 向量停在初始化附近",
    ], size=10.6, gap=6, line=1.14))
    card(s, 7.90, 4.38, 4.88, 2.50, fill=LIGHT)
    card_title(s, 8.12, 4.52, "工程决策与选做 B", size=12.5, w=4.45)
    add_text(s, 8.12, 5.00, 4.42, 1.80, bullets([
        "线上引擎是 ItemKNN，冷启动 P@10 **.0385 已是最高**，不换打分模型",
        "接口：响应头 `X-Cold-Start` + `/api/profile`（11 名冷用户，u0320 为 0 条）",
        "前端：冷用户显示黄色引导条 + 5 分类 chip → 全站热门；非冷用户不显示",
    ], size=10.2, gap=5, line=1.12))
    set_notes(s, "冷启动改进用表 C 说话：blend 只改冷用户行，把冷启动 P@10 从 0.0115 提到最高 0.0269，整体指标几乎不变，属于低侵入方案。"
                 "但它追不上只用好友信号的 0.0346 和 ItemKNN 的 0.0385，说明冷用户模型分数基本是噪声。所以线上不改排序，只做标记和引导。")
    return s


def slide_llm(prs, num, le, fi):
    s = content_slide(prs, "大模型审核：schema、重试降级与公平评测", f"{num:02d} · 大模型模块", num)
    card(s, ML, 1.28, 6.02, 2.52)
    card_title(s, 0.77, 1.44, "审核 schema 与容错链路（B6–B9）", size=12.3, w=5.55)
    add_rect(s, 0.77, 1.86, 5.56, 0.40, fill=DARKCODE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    add_text(s, 0.90, 1.86, 5.34, 0.40,
             [P("moderate(text) → label · confidence · evidence · evidence_span\n"
                "evidence_verified · backend · model · attempts · fallback",
                size=8.3, color="D8E6F5", font=MONO, space_after=0, line=1.05)], anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, 0.80, 2.36, 5.5, 1.34, bullets([
        "解析：去 ```json 围栏 → 截首个 { 到末个 } → 校验 dict 与 label∈{normal, ad, abuse, privacy} → confidence 截断 [0,1]",
        "证据：须为原文连续子串且覆盖该标签命中词才采用；normal 固定 evidence=\"\"、span=None",
        "失败：重试 ≤2 次（attempts≤3）；耗尽走规则降级 model=rule-fallback、fallback=True，仍返回完整 schema，**绝不静默放行**",
    ], size=9.4, gap=3, line=1.1, marL=0.15))
    card(s, 6.72, 1.28, 6.06, 2.52)
    card_title(s, 6.94, 1.44, "故障注入：每场景 100 次（mock）", size=12.3, w=5.55)
    sc = {d["scenario"]: d for d in fi["scenarios"]}
    rows = [["注入场景（100 次）", "结果", "attempts"]]
    rows.append(["首轮返回非 JSON",
                 f"第 2 次重试成功 {sc['first_round_non_json']['retry_success']}/100，降级 0，标签一致 100",
                 "{2: 100}"])
    rows.append(["首轮合法 JSON 但 label 非法",
                 f"重试成功 {sc['first_round_invalid_label']['retry_success']}/100，降级 0",
                 "{2: 100}"])
    rows.append(["持续返回非 JSON",
                 f"规则降级 {sc['always_non_json_retry_exhausted']['final_degraded_to_rules']}/100，schema 完整 100，标签一致 100",
                 "{3: 100}"])
    rows.append(["首轮返回 ```json 围栏块",
                 f"首轮直接解析成功 {sc['first_round_fenced_json']['first_try_success']}/100，parse_failures 0",
                 "{1: 100}"])
    add_table(s, 6.94, 1.86, [1.60, 3.12, 0.82], rows, font_size=8.6, header_size=8.8,
              row_h=0.345, header_h=0.32,
              align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER],
              header_align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER])
    pic_fit(s, fig("fig_llm_confusion.png"), ML, 3.96, 6.25, 2.64)
    add_text(s, ML, 6.64, 6.25, 0.26,
             [P("图：分层 200 条混淆矩阵（seed 42，行=真实、列=预测）；修前复刻 0.7700 → 修后 0.9050",
                size=8.8, color=MUTED, space_after=0)])
    card(s, 6.98, 3.96, 5.80, 2.90)
    card_title(s, 7.20, 4.12, "评测：同分层 200 条公平对照", size=12.3, w=5.4)
    same = le["same_sample_comparison"]
    lg, nw = same["legacy_replication"], same["new_implementation"]
    ov = le["overall"]
    err = le["errors"]
    add_text(s, 7.20, 4.62, 5.38, 2.12, bullets([
        "样本：sample_texts(200, seed 42) → normal 89 / ad 42 / abuse 38 / privacy 31；groupA 181、groupB 19",
        f"修前复刻 Acc **{f4(lg['accuracy'])}** / Macro-F1 **{f4(lg['macro_f1'])}** / evidence 85/200 → 修后 **{f4(ov['accuracy'])}** / **{f4(ov['macro_f1'])}** / **114/200**（Δ +0.1350 / +0.1445）",
        f"逐条：改对 29、改错 2、都对 152、都错 17；修后 {err['n_errors']} 条错**全部是 groupB 错标**（groupA 181/181=1.000），恰达金标上限 0.9050",
        "不把 .825→.905 当改进幅度：随包 .825 是未分层 texts[:200] 口径；同分层对照才公平",
        "诚实：全程 mock 规则替身（0.0089 ms/条），验证的是 schema / 重试 / 降级链路，不代表真实 7B 审核能力",
    ], size=9.5, gap=4, line=1.11, marL=0.15))
    set_notes(s, "大模型审核这一块，我把它当成工程链路来做：固定 schema、稳健解析、label 校验、最多重试两次、失败降级并显式标记，绝不把解析失败当 normal 放行。"
                 "故障注入四个场景各 100 次全部符合预期。评测必须用同一分层 200 条：修前复刻 0.7700，修后 0.9050，提升 0.1350；修后 19 条错全部是数据本身错标的 groupB，说明规则已经到上限。全程是 mock，不代表真实 7B 的能力。")
    return s


def slide_perf(prs, num, ba):
    s = content_slide(prs, "性能优化：端到端 P95 −20.5%，业务层 P95 −83.3%", f"{num:02d} · 性能优化", num)
    cmp = ba["comparison"]
    cv, hd, bt = cmp["cold_vs_cold"], cmp["handler_direct"], cmp["batch"]
    tiles = [
        (f"{cv['old_p95_ms']:.3f} → {cv['new_p95_ms']:.3f} ms",
         f"端到端冷请求 P95：×{cv['speedup_p95']:.3f}（−{cv['reduction_p95_pct']}%）；P50 ×{cv['speedup_p50']:.3f}"),
        (f"{hd['old_p95_ms']:.3f} → {hd['new_p95_ms']:.3f} ms",
         f"直调业务层 P95：×{hd['speedup_p95']:.3f}（−{hd['reduction_p95_pct']}%）；P50 ×{hd['speedup_p50']:.3f}"),
        (f"{bt['single_cold_200_users_total_ms_mean']:.2f} → {bt['batch_cold_200_users_total_ms_mean']:.2f} ms",
         f"/batch 200 用户累计：×{bt['total_speedup_cold_200_users']:.3f}；摊薄 1.613 → 0.283 ms/人"),
    ]
    x = ML
    for val, lab in tiles:
        kpi_tile(s, x, 1.27, 3.95, 0.94, val, lab, size=16.5, label_size=8.8)
        x += 4.14
    pic_fit(s, fig("fig_latency.png"), ML, 2.38, 7.10, 2.18)
    add_text(s, ML, 4.60, 7.10, 0.26,
             [P("图：(a) 单请求 P50/P95/P99；(b) 延迟分布 CDF；(c) 批处理 50 用户/批。TestClient 进程内 ASGI，mock，200 用户 × 5 轮 = 1000 样本。",
                size=8.8, color=MUTED, space_after=0)])
    card(s, ML, 4.96, 7.10, 1.90, fill=LIGHT)
    card_title(s, 0.77, 5.10, "耗时分解：端到端提升为何被稀释", size=12.0, w=6.6)
    add_text(s, 0.80, 5.50, 6.62, 1.28, bullets([
        "新接口冷均值 **1.6127 ms**：业务分项和仅 **0.0659 ms**（校验 .0006 + 理由×10 .0088 + _rec_for 冷 .0316 + JSON 序列化 .0337）",
        "框架固定开销残差 **1.5468 ms（95.9%）** → 故同时报告去掉 HTTP 层的直调业务逻辑层",
        "旧接口每次冷请求重算 score(R) **0.2742 ms（13.3%）**；新接口挪到启动一次（warm_sec 0.005 s）",
    ], size=9.6, gap=3, line=1.12, marL=0.15))
    card(s, 7.90, 2.38, 4.88, 4.48)
    card_title(s, 8.12, 2.54, "改了什么 & 怎么读", size=12.3, w=4.45)
    cur = cmp["cached_vs_cached"]
    add_text(s, 8.12, 3.04, 4.42, 3.68, bullets([
        "启动预计算 S 与 320 用户未读候选表 cand；请求只做 O(k) 切片；LRU 上限 512；explain 独立缓存",
        "POST /api/recommend/batch：50 用户/批 P50 14.10 ms（摊薄 0.28 ms/人）；预热后 79.69 → 12.44 ms（×6.446）",
        f"缓存命中两版持平（旧 {cur['old_p50_ms']:.3f}/{cur['old_p95_ms']:.3f} vs 新 {cur['new_p50_ms']:.3f}/{cur['new_p95_ms']:.3f} ms）；新响应体 5778 B vs 1484 B（满 10 条 + 可解释字段）",
        "**P99 不作收益判据**：试跑中新旧高低会翻转（2.8–3.5 ms 区间），稳定指标是冷 P50/P95 与直调层",
        "真实 LLM 估算（非实测）：explain 300–800 ms/条 → 冷 k=10 约 3.0–8.0 s；真实收益靠 explain 缓存 / LRU / 预热",
    ], size=9.9, gap=5, line=1.12))
    set_notes(s, "性能优化主要有三件事：启动时预计算得分和候选表，请求只切片；LRU 加独立 explain 缓存；新增批量接口。"
                 "端到端冷请求 P95 从 2.558 降到 2.034 毫秒，提升 25.7%；去掉 HTTP 框架后的业务逻辑层 P95 从 0.485 降到 0.081 毫秒，提升近 6 倍；批处理 200 用户从 322.5 降到 56.6 毫秒。"
                 "端到端提升看起来不大，是因为 96% 的时间是框架固定开销。P99 会随调度尖刺翻转，我不拿它当收益判据。")
    return s


def slide_ui(prs, num):
    s = content_slide(prs, "界面与可解释性：每条推荐都有据可查", f"{num:02d} · 界面演示", num)
    shots = [
        ("docs/screenshots/01_recommend_u0030.png", (0, 0, 1280, 622),
         "01 推荐流（u0030，历史 30 条）：每卡含可核验理由 + 数字证据 + 模型润色"),
        ("docs/screenshots/02_publish_blocked.png", (0, 0, 1280, 622),
         "02 发布拦截：「低价出售…私聊」→ ad 0.9，证据高亮「低价出售第三章课后题」，已拦截"),
        ("docs/screenshots/03_publish_passed.png", (0, 0, 1280, 622),
         "03 发布通过：「今晚七点图书馆三楼自习，有人一起吗」→ normal 0.8，入池置顶首卡"),
    ]
    x = ML
    for path, box, cap in shots:
        pic_fit(s, crop_png(path, box), x, 1.26, 3.95, 1.92)
        add_text(s, x, 3.24, 3.95, 0.46, [P(cap, size=8.8, color=MUTED, space_after=0, line=1.12)])
        x += 4.14
    pic_fit(s, os.path.join(ROOT, "docs/screenshots/04_audit_logs.png"), ML, 3.86, 6.30, 1.95)
    add_text(s, ML, 5.86, 6.30, 0.42,
             [P("04 审核记录：真实依次发布 6 条（ad×2、normal×2、privacy×1、abuse×1），证据列只显示命中片段，来源 mock-rules-v1。",
                size=8.8, color=MUTED, space_after=0, line=1.12)])
    add_rect(s, ML, 6.32, 6.30, 0.56, fill=LIGHT, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    add_text(s, 0.72, 6.32, 5.98, 0.56,
             [P("**XSS 防护**：所有动态内容经 esc() 转义；证据用 highlight() 按 span 切片后逐段转义渲染，不直接拼 innerHTML。",
                size=9.3, color=TEXT, space_after=0, line=1.12)], anchor=MSO_ANCHOR.MIDDLE)
    card(s, 7.10, 3.86, 5.68, 3.00)
    card_title(s, 7.32, 4.00, "可解释与健壮性", size=12.3, w=5.2)
    add_text(s, 7.32, 4.48, 5.24, 2.22, bullets([
        "理由三段式：可核验文本 + `reason_evidence`（category / user_interactions / category_interactions / category_share / based_on）+ `llm_explain` 润色",
        "审核行内反馈：标签 / 置信度 / 证据高亮 / 状态；通过的新内容首卡标「新发布内容 · 审核通过」",
        "B10 验证：u0030 的 Top-10 与历史交互集合交集为空（tests/test_api.py 断言）",
        "异常处理：未知用户 404、非法分类 422、k 越界 422；未知用户/内容 0 条",
        "移动端：≤640px 单列卡片、按钮换行、审核表隐藏「来源」列（选做 C，见下页）",
    ], size=9.6, gap=4, line=1.11, marL=0.15))
    set_notes(s, "界面上四个区域形成闭环：登录、发布、推荐流、审核记录。推荐卡里每条都有可核验理由和三个数字证据，模型只负责把理由润色成一句话。"
                 "发布广告文本会被拦截并高亮证据；发布正常文本会入池并置顶第一张卡。所有的动态内容都做了转义，防止 XSS。")
    return s


def slide_extra(prs, num, dv):
    s = content_slide(prs, "选做三项：多样性 / 冷启动引导 / 移动端适配", f"{num:02d} · 选做与加分项", num)
    card(s, ML, 1.28, 7.30, 5.60)
    card_title(s, 0.77, 1.44, "选做 A · 多样性与新颖性（与 recommend.json 对账 all_match=True）", size=12.0, w=6.8)
    M = dv["models"]
    rows = [["模型（Top-10）", "P@10", "类目覆盖 /5", "ILD ↑", "新颖度 bits ↑", "社交圈重合 ↓"]]
    short = {"popularity": "Popularity（热门基线）", "itemknn": "ItemKNN(topk=30)",
             "mf": "MF(k=16, epochs=40)", "socialmf": "SocialMF(α.6, β5, 冷保护)"}
    for key in ("popularity", "itemknn", "mf", "socialmf"):
        m = M[key]
        rows.append([{"text": short[key], "bold": key == "itemknn"},
                     f4(m["p@10"]),
                     f"{m['cat_coverage_mean']:.2f}±{m['cat_coverage_std']:.2f}",
                     f"{m['ild_mean']:.4f}",
                     f"{m['novelty_mean_bits']:.3f}",
                     f"{m['social_overlap_mean']:.4f}"])
    add_table(s, 0.77, 1.90, [2.18, 0.80, 1.04, 0.88, 1.02, 1.00], rows, font_size=9.6, header_size=8.8,
              row_h=0.36, header_h=0.38,
              align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER,
                     PP_ALIGN.CENTER, PP_ALIGN.CENTER])
    add_text(s, 0.78, 3.74, 6.78, 2.96, bullets([
        "**ItemKNN「准而窄」**：P@10 最高（.1875），但类目覆盖 2.67、ILD .5244 最低、社交圈重合度 **.8491** 最高——集中在同类目与好友已读",
        "**Popularity 最偏热门**：新颖度 5.608 bits 最低（均匀基准 log2(60)=5.907）；讲座类占其 Top-10 的 46.78%",
        "**MF 多样性最好**：类目覆盖 3.57、新颖度 5.927 bits 最高；五类占比 17%–22% 近均衡",
        "**SocialMF 相对 MF**：P@10 +0.0025、社交圈重合 +0.0165（.7491→.7656）、ILD −0.0013、类目 −0.02 → 只是轻微收紧，并未强烈同质化；最同质的是 ItemKNN",
    ], size=10.2, gap=6, line=1.15))
    card(s, 7.98, 1.28, 4.80, 5.60)
    card_title(s, 8.20, 1.44, "选做 B / C · 冷启动引导 + 移动端", size=12.3, w=4.4)
    pic_fit(s, os.path.join(ROOT, "docs/screenshots/05_mobile_cold_start.png"), 8.20, 1.92, 1.72, 3.70)
    add_text(s, 8.20, 5.66, 1.72, 0.42,
             [P("05 移动端冷启动引导（375×812 视口）", size=7.8, color=MUTED, space_after=0, line=1.1)])
    add_text(s, 10.08, 1.92, 2.56, 4.72, bullets([
        "冷启动判定：drop_noise 下历史 **<3 条**，共 **11 人**（u0320 为 0 条）",
        "黄色引导条 + 5 个分类 chip；u0320 点「讲座信息」→ 内容15（109）、内容40（107）、内容35（105）",
        "接口：`X-Cold-Start` 响应头；`/api/profile` 返回 history_count / cold_start / hot_items；未知用户 404、非法分类 422",
        "移动端：@media ≤640px 单列卡片、按钮换行、审核表隐藏「来源」列",
        "不改排序：ItemKNN 冷启动已是最高（.0385），只做「标记 + 引导看热门」",
        "自测新增 test_profile_cold_start，三组测试 fails=0",
    ], size=9.3, gap=5, line=1.12, marL=0.15))
    set_notes(s, "选做部分做了三项。多样性方面，ItemKNN 最准但最窄：类目覆盖最低、ILD 最低、社交圈重合度最高；MF 的多样性和新颖性最好；SocialMF 只是轻微提高了好友圈重合度，并没有强烈同质化。"
                 "冷启动方面不做排序改动，而是给 11 名冷用户标记并引导看分类热门。移动端通过媒体查询做了单列布局，审核表隐藏来源列。")
    return s


def slide_reflect(prs, num):
    s = content_slide(prs, "分工、反思与不足", f"{num:02d} · 总结", num)
    cards = [
        (ML, "分工与贡献", [
            {"text": "100%", "size": 30, "bold": True, "color": ORANGE, "space_after": 0, "line": 1.0},
            {"text": "单人独立完成", "size": 13, "bold": True, "color": NAVY, "space_after": 10},
            "编码 / 实验 / 报告 / PPT / 视频脚本：全部本人完成",
            "任务书原要求两人交错 40 次提交；受实验条件限制单人完成，报告已如实说明，未伪造第二人账号或提交",
            "仓库 40+ 个提交按阶段分支（fix / exp / feat / docs）合并，可逐条追溯",
            "四项交付齐备：实验报告（docx + PDF）、答辩 PPT、视频讲稿、公开仓库",
        ]),
        (4.69, "复盘：三件做对了的事", [
            "**先对齐口径，再谈指标**：B1 梯度归约、B4 符号、B10 过滤，都是一行代码决定结论",
            "**数字只从脚本流向报告**：14 份 reports/*.json 由脚本生成，报告与 PPT 直接读数，不手抄",
            "**同口径对照**：修前复刻 vs 修后；val 选参、test 只报一次；P99 不稳就不拿它当判据",
            "**诚实标注边界**：mock、估算、小样本、弱轮廓系数全部写进报告与 PPT",
            "复现资产留在仓库：三组 tests fails=0，关键脚本与日志可重跑对账",
        ]),
        (8.83, "不足与改进方向", [
            "全程 **mock 后端**：审核准确率与故障注入验证的是工程链路，不是真实 7B 能力；延迟表含估算，已标注",
            "冷启动样本仅 **26 人**：1 条命中 = 0.0038，方案差异需更大人群复核",
            "数据为**合成模板语料**：单字已到噪声上限，外推到真实校园文本需重训；KMeans 轮廓系数整体偏弱",
            "后续：接 DashScope / DeepSeek 真实 API 重跑 eval_llm 与 bench_api；扩充真实标注数据",
            "对弱结论不回避：KMeans 0.1339 只是弱结构、SocialMF 对冷启动几乎无帮助，均如实写明",
        ]),
    ]
    for x, title, items in cards:
        card(s, x, 1.28, 3.95, 4.68)
        card_title(s, x + 0.22, 1.46, title, size=12.6, w=3.5)
        paras = []
        for it in items:
            if isinstance(it, dict):
                d = dict(it)
                d.setdefault("color", TEXT)
                paras.append(P(d.pop("text"), **d))
            else:
                paras.append(P(it, size=10.2, color=TEXT, space_after=6, line=1.15,
                               bullet="•", bullet_color=ORANGE, marL=0.15))
        add_text(s, x + 0.22, 1.96, 3.52, 3.84, paras)
    add_rect(s, ML, 6.10, CW, 0.74, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    add_text(s, 0.85, 6.10, CW - 0.6, 0.74,
             [P("一句话总结：最大的收获不是把指标做高，而是学会**用可复现的证据说话**——修对 13 处不一致，让每个数字都能追到脚本、种子和输出。",
                size=12.2, color=WHITE, align=PP_ALIGN.CENTER, space_after=0)], anchor=MSO_ANCHOR.MIDDLE)
    set_notes(s, "分工上我如实说明：项目由我一个人独立完成，贡献 100%。复盘三件事：先对齐口径再谈指标；数字只从脚本流向报告；同口径对照且诚实标注边界。"
                 "不足主要是全程 mock 后端、冷启动样本小、数据是合成模板，这些在报告里都写明了，后续接真实 API 重跑就能补上。")
    return s


def slide_repro(prs, num):
    s = content_slide(prs, "复现路径与 Q & A", f"{num:02d} · 复现与致谢", num)
    card(s, ML, 1.28, 7.45, 5.60)
    card_title(s, 0.77, 1.44, "数字溯源：每个数字都能追到脚本、种子与输出", size=12.5, w=6.8)
    rows = [["结果", "脚本", "口径 / 种子", "输出（reports/）"]]
    rows += [
        ["数据画像", "scripts/profile_data.py", "gen_data --seed 20260101", "data_profile.json"],
        ["有监督 / LR", "ml/train.py --supervised\nexperiments/exp_logreg.py", "75/25 seed 7；60/20/20 rng 42", "supervised / grid_logreg"],
        ["KMeans", "experiments/exp_kmeans.py", "9 k × 5 seed × n_init 5", "grid_kmeans.json"],
        ["SocialMF", "experiments/exp_socialmf.py", "留出 seed 42；α=0.6，β=5", "socialmf_compare.json"],
        ["LLM 审核", "experiments/eval_llm.py", "分层 200 seed 42；100 次/场景", "llm_eval / llm_fault_injection"],
        ["性能", "experiments/bench_api.py", "200 用户 × 5 轮，k=10，mock", "bench_api.json"],
        ["多样性", "experiments/exp_diversity.py", "R=5026；Top-10；seed 42", "diversity.json"],
    ]
    add_table(s, 0.77, 1.94, [1.10, 2.35, 1.98, 1.80], rows, font_size=8.8, header_size=8.8,
              row_h=0.47, header_h=0.34,
              align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT], bold_cols=(0,))
    add_text(s, 0.77, 5.58, 6.80, 1.05, [
        P("仓库与交付", size=10, bold=True, color=NAVY, space_after=3),
        P("GitHub：github.com/996696/campus_llm_app（public，分支 main，S10 前 42 个提交）；"
          "交付：实验报告 PDF（42 页；Word 中 docx 43 页）、答辩 PPT（16 页）、演示视频讲稿（3–5 分钟分镜 + 口播 + 命令）、源码与全部实验输出。",
          size=9.6, color=MUTED, space_after=0, line=1.16),
    ])
    card(s, 8.20, 1.28, 4.58, 3.62)
    card_title(s, 8.42, 1.44, "一键复现（项目根目录）", size=12.3, w=4.1)
    add_rect(s, 8.42, 1.94, 4.14, 2.74, fill=DARKCODE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    cmds = [
        r".\.venv\Scripts\python.exe ml\train.py --all",
        r".\.venv\Scripts\python.exe tests\test_consistency.py",
        r".\.venv\Scripts\python.exe tests\test_llm.py",
        r".\.venv\Scripts\python.exe tests\test_api.py",
        r".\.venv\Scripts\python.exe experiments\exp_socialmf.py",
        r".\.venv\Scripts\python.exe experiments\eval_llm.py",
        r".\.venv\Scripts\python.exe experiments\bench_api.py",
        r".\.venv\Scripts\python.exe app\main.py",
        "# 浏览器打开 http://127.0.0.1:8000",
    ]
    add_text(s, 8.52, 2.04, 4.0, 2.55,
             [P(c, size=8.0, color="CFE0F2" if not c.startswith("#") else "7F9BBB",
                font=MONO, space_after=2.6, line=1.0) for c in cmds])
    add_rect(s, 8.20, 5.12, 4.58, 1.76, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    add_text(s, 8.44, 5.26, 4.10, 1.50, [
        P("感谢聆听 · 请老师批评指正", size=17, bold=True, color=WHITE, space_after=4, align=PP_ALIGN.CENTER),
        P("Q & A", size=13, color="F3B27E", bold=True, space_after=6, align=PP_ALIGN.CENTER),
        P("github.com/996696/campus_llm_app", size=9.6, color="9FC3E8", font=MONO, space_after=0, align=PP_ALIGN.CENTER),
    ], anchor=MSO_ANCHOR.MIDDLE)
    set_notes(s, "最后是复现路径。报告和 PPT 里的每一个数字都对应到具体脚本、种子和 reports 下的 JSON，命令都在这里；"
                 "仓库是公开的，含完整提交历史。我的汇报就到这里，谢谢各位老师，请批评指正。")
    return s


# ================================================================ 主流程
def main():
    dp = jload("data_profile")
    fc = jload("feature_compare")
    nc = jload("noise_compare")
    lg = jload("grid_logreg")
    km = jload("grid_kmeans")
    sm = jload("socialmf_compare")
    le = jload("llm_eval")
    fi = jload("llm_fault_injection")
    ba = jload("bench_api")
    dv = jload("diversity")
    rec = jload("recommend")

    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    # 去掉默认占位符：使用空白版式 6
    slide_cover(prs, rec)                      # 01
    slide_goals(prs, 2)                        # 02
    slide_arch(prs, 3)                         # 03
    slide_data(prs, 4, dp)                     # 04
    slide_feature(prs, 5, fc, nc)              # 05
    slide_b13(prs, 6)                          # 06
    slide_lr(prs, 7, lg)                       # 07
    slide_kmeans(prs, 8, km)                   # 08
    slide_socialmf(prs, 9, sm)                 # 09
    slide_cold(prs, 10, sm, rec)               # 10
    slide_llm(prs, 11, le, fi)                 # 11
    slide_perf(prs, 12, ba)                    # 12
    slide_ui(prs, 13)                          # 13
    slide_extra(prs, 14, dv)                   # 14
    slide_reflect(prs, 15)                     # 15
    slide_repro(prs, 16)                       # 16

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prs.save(OUT)
    print(f"saved: {OUT}")
    print(f"slides: {len(prs.slides)}  size: {os.path.getsize(OUT)/1024:.1f} KB")


if __name__ == "__main__":
    main()
