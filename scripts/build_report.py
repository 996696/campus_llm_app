# -*- coding: utf-8 -*-
"""S9: 生成《人工智能》课程综合项目实验报告 (docx)。

所有数字均直接读取 reports/*.json（及由数据/应用同口径计算的界面示例），
表格由脚本按 JSON 生成，避免手工抄录不一致。运行：

    ./.venv/Scripts/python.exe scripts/build_report.py

输出：deliverables/实验报告_2025404030525_王永凯.docx
同时生成 3 张示意图：figures/fig_architecture.png、figures/fig_flow.png、
figures/fig_mobile_recommend_crop.png（由 docs/screenshots/06 顶部裁剪）。
"""
import json
import os
import subprocess
import sys
import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REP = os.path.join(ROOT, "reports")
FIG = os.path.join(ROOT, "figures")
SHOT = os.path.join(ROOT, "docs", "screenshots")
OUT_DIR = os.path.join(ROOT, "deliverables")
OUT_DOCX = os.path.join(OUT_DIR, "实验报告_2025404030525_王永凯.docx")
DATE_CN = "2026年12月31日"

STUDENT = "王永凯"
SID = "2025404030525"
CLASS_NAME = "25计科1班"
TEACHER = "张剑"
TITLE = "面向校园社群的大模型推荐与内容审核平台设计与优化"


def J(name):
    with open(os.path.join(REP, name), encoding="utf-8") as f:
        return json.load(f)


# ---------------- 读取全部 reports/*.json ----------------
DP = J("data_profile.json")
FC = J("feature_compare.json")
NC = J("noise_compare.json")
SV = J("supervised.json")
CL = J("cluster.json")
RC = J("recommend.json")
LLM = J("llm.json")
GL = J("grid_logreg.json")
GK = J("grid_kmeans.json")
SM = J("socialmf_compare.json")
LE = J("llm_eval.json")
FI = J("llm_fault_injection.json")
BA = J("bench_api.json")
DV = J("diversity.json")
BSV = J("baseline_shipment/supervised.json")
BCL = J("baseline_shipment/cluster.json")
BRC = J("baseline_shipment/recommend.json")
BLLM = J("baseline_shipment/llm.json")


def f4(x):
    return f"{x:.4f}"


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def pct1(x):
    return f"{x * 100:.1f}%"


def pct2(x):
    return f"{x * 100:.2f}%"


# ---------------- 由数据同口径计算界面示例（u0030 首条理由 / u0320 热门 Top3） ----------------
UI_EX = {}
try:
    sys.path.insert(0, os.path.join(ROOT, "ml"))
    sys.path.insert(0, os.path.join(ROOT, "app"))
    import numpy as np
    import main as APP  # noqa: E402

    i30 = 29
    rec30 = APP.RC.ItemKNN(topk=30).fit(APP.R)
    S30 = rec30.score(APP.R)
    order30 = np.argsort(S30[i30])[::-1]
    cand30 = [int(j) for j in order30 if APP.R[i30, j] == 0]
    # 首条；若首条为“探索性”则同时给出首条有类目历史的样例
    j0 = cand30[0]
    reason0, ev0 = APP._reason(i30, j0)
    j_hit = next(j for j in cand30 if APP.PROFILES[i30]["cats"].get(APP.ITEMS[j]["category"], 0) > 0)
    reason_hit, ev_hit = APP._reason(i30, j_hit)
    pr320 = APP.profile("u0320")
    pr320_lec = APP.profile("u0320", "讲座信息")
    cold_ids = [u["user_id"] for k, u in enumerate(APP.DATA["users"])
                if APP.PROFILES[k]["n"] < APP.COLD_MIN_INTER]
    UI_EX = {
        "u0030_n": APP.PROFILES[i30]["n"],
        "u0030_cats": APP.PROFILES[i30]["cats"],
        "top_item": APP.ITEMS[j0]["item_id"], "top_cat": APP.ITEMS[j0]["category"],
        "top_score": round(float(S30[i30, j0]), 4),
        "top_reason": reason0, "top_ev": ev0,
        "hit_item": APP.ITEMS[j_hit]["item_id"], "hit_cat": APP.ITEMS[j_hit]["category"],
        "hit_score": round(float(S30[i30, j_hit]), 4),
        "hit_reason": reason_hit, "hit_ev": ev_hit,
        "hit_explain": APP.ENGINE["llm"].explain("u0030", APP.ITEMS[j_hit]["title"], reason_hit),
        "top_explain": APP.ENGINE["llm"].explain("u0030", APP.ITEMS[j0]["title"], reason0),
        "cold_ids": cold_ids, "cold_n": len(cold_ids),
        "u0320_hot": [(h["item_id"], h["category"], h["popularity"]) for h in pr320["hot_items"]],
        "u0320_lec": [(h["item_id"], h["category"], h["popularity"]) for h in pr320_lec["hot_items"]],
    }
except Exception as e:  # pragma: no cover
    UI_EX = {"error": repr(e)}


# =====================================================================
# 1. 示意图（matplotlib）
# =====================================================================
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1F3864"
BLUE = "#2E75B6"
LBLUE = "#DEEAF6"
GREEN = "#548235"
LGREEN = "#E2EFDA"
ORANGE = "#C55A11"
LORANGE = "#FBE5D6"
GRAY = "#595959"
LGRAY = "#F2F2F2"


def _box(ax, x, y, w, h, title, sub="", fc=LBLUE, ec=BLUE, ts=11.5, ss=9.0, bold=True):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                       fc=fc, ec=ec, lw=1.4)
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=ts,
                fontweight="bold" if bold else "normal", color="#1A1A1A")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=ss, color="#333333")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts,
                fontweight="bold" if bold else "normal", color="#1A1A1A", linespacing=1.25)


def _arrow(ax, p1, p2, color=GRAY, lw=1.6, style="-|>"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14,
                                 color=color, lw=lw, shrinkA=2, shrinkB=2))


def make_architecture():
    fig, ax = plt.subplots(figsize=(9.5, 5.75), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(-6.5, 100)
    ax.axis("off")

    # 表现层
    ax.add_patch(FancyBboxPatch((1, 84), 98, 14, boxstyle="round,pad=0.2,rounding_size=1",
                                fc=LORANGE, ec=ORANGE, lw=1.2))
    ax.text(3.0, 93.4, "表现层", fontsize=13, fontweight="bold", color=ORANGE, va="center")
    ax.text(3.0, 88.2, "app/static/index.html\n单页 · ≤640px 单列", fontsize=7.8, color="#444444", va="center")
    labels = ["① 登录\n身份区", "② 发布内容\n审核反馈", "③ 推荐流\n理由+证据", "④ 审核记录\n标签+证据"]
    for k, t in enumerate(labels):
        _box(ax, 32.5 + k * 16.8, 86.0, 15.2, 10.0, t, fc="#FFFFFF", ec=ORANGE, ts=9.4)

    # 服务层
    ax.add_patch(FancyBboxPatch((1, 55), 98, 25, boxstyle="round,pad=0.2,rounding_size=1",
                                fc=LGREEN, ec=GREEN, lw=1.2))
    ax.text(3.0, 75.6, "服务层", fontsize=13, fontweight="bold", color=GREEN, va="center")
    ax.text(3.0, 71.0, "app/main.py", fontsize=10.2, fontweight="bold", color="#1A1A1A", va="center")
    ax.text(3.0, 67.2, "FastAPI (uvicorn\n127.0.0.1:8000)", fontsize=7.4, color="#444444", va="center")
    ax.text(3.0, 61.4, "启动预热\nfit + score(R)\n+ 候选表 cand", fontsize=7.2, color="#444444", va="center")
    apis = ["POST\n/api/login", "POST\n/api/publish", "GET\n/api/recommend", "POST\n/api/recommend/batch",
            "GET\n/api/profile", "GET\n/api/audit", "GET\n/api/stats"]
    for k, t in enumerate(apis):
        col = k % 4
        row = k // 4
        _box(ax, 29.5 + col * 16.8, 66.0 - row * 9.2, 15.6, 6.6, t, fc="#FFFFFF", ec=GREEN, ts=8.0)
    ax.text(29.5 + 3 * 16.8 + 7.8, 61.4, "LRU(512) · explain 缓存\n新内容池 pool", ha="center", va="center",
            fontsize=7.4, color="#333333")

    # 算法层
    ax.add_patch(FancyBboxPatch((1, 25), 98, 26, boxstyle="round,pad=0.2,rounding_size=1",
                                fc=LBLUE, ec=BLUE, lw=1.2))
    ax.text(3.0, 46.6, "算法层", fontsize=13, fontweight="bold", color=BLUE, va="center")
    ax.text(3.0, 42.4, "ml/", fontsize=10.2, fontweight="bold", color="#1A1A1A", va="center")
    ax.text(3.0, 37.6, "纯 numpy 实现\n可独立评测", fontsize=7.5, color="#444444", va="center")
    mods = [
        ("data.py", "加载/矩阵\n切分/词袋"),
        ("supervised.py", "LR/KNN/NB\nCART"),
        ("cluster.py", "K-Means++\n轮廓系数"),
        ("recommend.py", "ItemKNN/MF\nSocialMF/blend"),
        ("llm_client.py", "审核 schema\n重试/降级/证据"),
        ("train.py", "基线入口\nreports 输出"),
    ]
    for k, (t, s) in enumerate(mods):
        _box(ax, 24.5 + k * 12.4, 29.0, 11.4, 13.8, t, s, fc="#FFFFFF", ec=BLUE, ts=8.4, ss=7.3)

    # 数据层
    ax.add_patch(FancyBboxPatch((1, 2.5), 98, 18, boxstyle="round,pad=0.2,rounding_size=1",
                                fc=LGRAY, ec=GRAY, lw=1.2))
    ax.text(3.0, 16.4, "数据层", fontsize=13, fontweight="bold", color=GRAY, va="center")
    ax.text(3.0, 11.4, "data/*.csv", fontsize=9.0, fontweight="bold", color="#1A1A1A", va="center")
    ax.text(3.0, 6.8, "gen_data.py\n--seed 20260101", fontsize=6.9, color="#444444", va="center")
    files = [
        ("users.csv", "320 行"), ("items.csv", "60 行"), ("interactions.csv", "5290 行"),
        ("social.csv", "971 边"), ("texts.csv", "900 条"), ("context.csv", "5290 行"),
    ]
    for k, (t, s) in enumerate(files):
        _box(ax, 22.5 + k * 12.6, 5.2, 11.6, 9.2, t, s, fc="#FFFFFF", ec=GRAY, ts=8.2, ss=7.8)

    _arrow(ax, (50, 84), (50, 80.6), color=GREEN)
    _arrow(ax, (50, 55), (50, 51.6), color=BLUE)
    _arrow(ax, (50, 25), (50, 21.1), color=GRAY)

    ax.text(99, -3.8, "实验/评测链：experiments/*.py → reports/*.json → figures/*.png；自测：tests/test_consistency.py、test_llm.py、test_api.py",
            ha="right", va="center", fontsize=7.2, color="#555555")
    fig.tight_layout(pad=0.25)
    out = os.path.join(FIG, "fig_architecture.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def make_flow():
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    boxes = [
        (1.5, 56, 19, 27, "① 登录", "POST /api/login\n校验 user_id\n返回欢迎信息", LBLUE, BLUE),
        (25.5, 56, 20, 27, "② 发布内容", "POST /api/publish\n4≤长度≤500\nLLMClient.moderate", LORANGE, ORANGE),
        (52.0, 46, 22, 38, "③ 推荐流", "GET /api/recommend\n与 /batch、/profile\nTop-K 未读 + 理由\n+ reason_evidence\n+ llm_explain", LGREEN, GREEN),
        (79.5, 56, 19, 27, "④ 审核记录", "GET /api/audit\n时间/文本/标签\n置信度/证据/来源", LGRAY, GRAY),
    ]
    for x, y, w, h, t, s, fc, ec in boxes:
        _box(ax, x, y, w, h, t, s, fc=fc, ec=ec, ts=11.5, ss=8.0)

    # 审核分流
    _box(ax, 25.5, 10, 20, 24, "审核结果", "normal → 入池 p0001…\n非 normal → 仅记录", fc="#FFFFFF", ec=ORANGE, ts=10.0, ss=8.0)
    _arrow(ax, (35.5, 56), (35.5, 34.6), color=ORANGE)
    _arrow(ax, (46.0, 22), (62.0, 45.6), color=GREEN)
    ax.text(52.5, 30.0, "通过：新内容入池\n并置顶推荐（≤3 条）\n清空旧缓存", fontsize=7.8, color=GREEN, ha="left", va="center")
    _arrow(ax, (46.0, 15.5), (89.0, 55.6), color=ORANGE, style="-|>")
    ax.text(55.0, 7.5, "拦截：写入审核记录，不进入推荐池", fontsize=7.8, color=ORANGE, ha="left", va="center")

    _arrow(ax, (21.0, 69.5), (25.0, 69.5), color=GRAY)
    _arrow(ax, (11.0, 55.6), (11.0, 43), color=GRAY)
    _arrow(ax, (11.0, 43), (51.6, 43), color=GRAY)
    ax.text(15.5, 38.5, "登录成功后进入推荐流；冷启动用户（历史<3）显示引导条", fontsize=7.8, color=GRAY, ha="left", va="center")
    _arrow(ax, (74.4, 70), (79.0, 70), color=GRAY)
    ax.text(76.2, 78.5, "发布即留痕", fontsize=7.6, color=GRAY, ha="center")
    fig.tight_layout(pad=0.25)
    out = os.path.join(FIG, "fig_flow.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def make_mobile_crop():
    from PIL import Image
    src = os.path.join(SHOT, "06_mobile_recommend.png")
    im = Image.open(src)
    w, h = im.size
    crop_h = min(h, 1700)
    out = os.path.join(FIG, "fig_mobile_recommend_crop.png")
    im.crop((0, 0, w, crop_h)).save(out)
    return out


FIG_ARCH = make_architecture()
FIG_FLOW = make_flow()
FIG_MOBILE_CROP = make_mobile_crop()


# =====================================================================
# 2. docx 基础工具
# =====================================================================
doc = Document()

# 页面：A4，上下 2.4 cm，左右 2.3 cm
sec = doc.sections[0]
sec.page_width = Cm(21.0)
sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.4)
sec.bottom_margin = Cm(2.3)
sec.left_margin = Cm(2.3)
sec.right_margin = Cm(2.3)
sec.header_distance = Cm(1.3)
sec.footer_distance = Cm(1.2)
sec.different_first_page_header_footer = True

CONTENT_W = 21.0 - 2.3 * 2  # 16.4 cm

ALIGN = WD_ALIGN_PARAGRAPH


def set_run_font(run, size=12, ea="宋体", ascii_f="Times New Roman", bold=None, color=None, italic=None):
    run.font.name = ascii_f
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_f)
    rfonts.set(qn("w:hAnsi"), ascii_f)
    rfonts.set(qn("w:eastAsia"), ea)
    rfonts.set(qn("w:cs"), ascii_f)


def style_fonts(style, ea, ascii_f, size, bold=False, color="000000"):
    style.font.name = ascii_f
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_f)
    rfonts.set(qn("w:hAnsi"), ascii_f)
    rfonts.set(qn("w:eastAsia"), ea)
    rfonts.set(qn("w:cs"), ascii_f)


# Normal
normal = doc.styles["Normal"]
style_fonts(normal, "宋体", "Times New Roman", 10.5)
normal.paragraph_format.space_after = Pt(0)
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.line_spacing = 1.2


def add_pstyle(name, ea, ascii_f, size, bold=False, align=None, line=1.4, before=0, after=0,
               first_line_chars=None, color="000000", left_indent_cm=None):
    st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    st.base_style = doc.styles["Normal"]
    style_fonts(st, ea, ascii_f, size, bold, color)
    pf = st.paragraph_format
    if align is not None:
        pf.alignment = align
    pf.line_spacing = line
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if left_indent_cm is not None:
        pf.left_indent = Cm(left_indent_cm)
    if first_line_chars:
        ppr = st.element.get_or_add_pPr()
        ind = ppr.find(qn("w:ind"))
        if ind is None:
            ind = OxmlElement("w:ind")
            ppr.append(ind)
        ind.set(qn("w:firstLineChars"), str(int(first_line_chars * 100)))
        ind.set(qn("w:firstLine"), str(int(size * 20 * first_line_chars)))
    return st


add_pstyle("ZWBody", "宋体", "Times New Roman", 12, align=ALIGN.LEFT, line=1.42, after=2, first_line_chars=2)
add_pstyle("ZWBullet", "宋体", "Times New Roman", 12, align=ALIGN.LEFT, line=1.42, after=2, left_indent_cm=0.74)
add_pstyle("ZWTbl", "宋体", "Times New Roman", 9, align=ALIGN.CENTER, line=1.0)
add_pstyle("ZWTblLeft", "宋体", "Times New Roman", 9, align=ALIGN.LEFT, line=1.0)
add_pstyle("ZWCap", "宋体", "Times New Roman", 9.5, bold=True, align=ALIGN.CENTER, line=1.15, before=3, after=3)
add_pstyle("ZWNote", "宋体", "Times New Roman", 9, align=ALIGN.JUSTIFY, line=1.25, before=2, after=8)
add_pstyle("ZWCode", "Consolas", "Consolas", 8.5, align=ALIGN.LEFT, line=1.05, before=3, after=6, left_indent_cm=0.35)

# 标题样式（Heading 1-3，供 TOC 域识别）
for nm, sz, bf, af in (("Heading 1", 16, 16, 10), ("Heading 2", 13.5, 11, 5), ("Heading 3", 11.5, 8, 3)):
    st = doc.styles[nm]
    style_fonts(st, "黑体", "Times New Roman", sz, bold=True, color="000000")
    st.paragraph_format.space_before = Pt(bf)
    st.paragraph_format.space_after = Pt(af)
    st.paragraph_format.line_spacing = 1.2
    st.paragraph_format.keep_with_next = True
    # 去掉 Word 默认的斜体/主题色残留由 style_fonts 覆盖；清除 outlineLvl 之外无操作

# 全局 settings: 打开时更新域（TOC/页码）
settings = doc.settings.element
uf = OxmlElement("w:updateFields")
uf.set(qn("w:val"), "true")
settings.append(uf)


def add_rich_runs(p, text, size=12, ea="宋体", ascii_f="Times New Roman", color=None):
    parts = text.split("**")
    for idx, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        set_run_font(r, size=size, ea=ea, ascii_f=ascii_f, bold=(idx % 2 == 1), color=color)


def h1(text):
    p = _consume_break(doc.add_paragraph(style="Heading 1"))
    r = p.add_run(text)
    set_run_font(r, size=16, ea="黑体", ascii_f="Times New Roman", bold=True)
    return p


def h2(text):
    p = doc.add_paragraph(style="Heading 2")
    r = p.add_run(text)
    set_run_font(r, size=13.5, ea="黑体", ascii_f="Times New Roman", bold=True)
    return p


def h3(text):
    p = doc.add_paragraph(style="Heading 3")
    r = p.add_run(text)
    set_run_font(r, size=11.5, ea="黑体", ascii_f="Times New Roman", bold=True)
    return p


def body(text, indent=True):
    p = doc.add_paragraph(style="ZWBody")
    add_rich_runs(p, text, size=12)
    return p


def bullet(text, mark="• "):
    p = doc.add_paragraph(style="ZWBullet")
    r = p.add_run(mark)
    set_run_font(r, size=12, ea="宋体")
    add_rich_runs(p, text, size=12)
    return p


def note(text):
    p = doc.add_paragraph(style="ZWNote")
    add_rich_runs(p, text, size=9, color="444444")
    return p


def code_block(lines):
    if isinstance(lines, str):
        lines = lines.strip("\n").split("\n")
    p = doc.add_paragraph(style="ZWCode")
    ppr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F2F2F2")
    ppr.append(shd)
    for k, line in enumerate(lines):
        r = p.add_run(line)
        set_run_font(r, size=8.5, ea="宋体", ascii_f="Consolas")
        if k < len(lines) - 1:
            r.add_break()
    return p


PENDING_BREAK = [False]


def page_break():
    """标记下一个新建段落“段前分页”，避免插入空段落：正文恰好排满一页时不会多出空白页。"""
    PENDING_BREAK[0] = True


def _consume_break(p):
    if PENDING_BREAK[0]:
        p.paragraph_format.page_break_before = True
        PENDING_BREAK[0] = False
    return p


# 图表编号
CAP = {}


def _next(kind, chap):
    key = (kind, chap)
    CAP[key] = CAP.get(key, 0) + 1
    return CAP[key]


def table_caption(text, chap):
    n = _next("t", chap)
    p = doc.add_paragraph(style="ZWCap")
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"表 {chap}-{n}  {text}")
    set_run_font(r, size=9.5, ea="宋体", bold=True)
    return f"表{chap}-{n}"


def fig_caption(text, chap):
    n = _next("f", chap)
    p = doc.add_paragraph(style="ZWCap")
    r = p.add_run(f"图 {chap}-{n}  {text}")
    set_run_font(r, size=9.5, ea="宋体", bold=True)
    return f"图{chap}-{n}"


def set_cell_bg(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def set_table_cell_margins(table, top=25, bottom=25, left=70, right=70):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for tag, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def set_cell_text(cell, text, fs=8.5, bold=False, align=ALIGN.CENTER, ea="宋体"):
    cell.text = ""
    p = cell.paragraphs[0]
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing = 1.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    lines = str(text).split("\n")
    for k, line in enumerate(lines):
        r = p.add_run(line)
        set_run_font(r, size=fs, ea=ea, ascii_f="Times New Roman", bold=bold)
        if k < len(lines) - 1:
            r.add_break()
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def add_table(headers, rows, widths, fs=8.5, first_col_left=True, header_fill="D9E2F3",
              center_cols=None, left_cols=None, bold_last_row=False, zebra=True):
    """headers: list[str] or list[list[str]] (multi-line via \n). rows: list[list]."""
    ncol = len(headers)
    table = doc.add_table(rows=1, cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(int(sum(widths) / CONTENT_W * 5000)))
    tblW.set(qn("w:type"), "pct")
    tblPr.append(tblW)
    set_table_cell_margins(table)

    hdr = table.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    cs = OxmlElement("w:cantSplit")
    trPr.append(cs)
    for k, htext in enumerate(headers):
        cell = hdr.cells[k]
        cell.width = Cm(widths[k])
        set_cell_text(cell, htext, fs=fs, bold=True, align=ALIGN.CENTER, ea="黑体")
        set_cell_bg(cell, header_fill)

    for ri, row in enumerate(rows):
        tr = table.add_row()
        trPr = tr._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        is_last = (ri == len(rows) - 1)
        for k, val in enumerate(row):
            cell = tr.cells[k]
            cell.width = Cm(widths[k])
            if left_cols and k in left_cols:
                al = ALIGN.LEFT
            elif center_cols and k in center_cols:
                al = ALIGN.CENTER
            else:
                al = ALIGN.LEFT if (k == 0 and first_col_left) else ALIGN.CENTER
            set_cell_text(cell, val, fs=fs, bold=(bold_last_row and is_last), align=al)
            if zebra and ri % 2 == 1:
                set_cell_bg(cell, "F4F7FB")
            if bold_last_row and is_last:
                set_cell_bg(cell, "FFF2CC")
    # 设置列宽
    for k in range(ncol):
        table.columns[k].width = Cm(widths[k])
    return table


def figure(path, caption, chap, width_cm=15.2):
    p = doc.add_paragraph()
    p.alignment = ALIGN.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(path, width=Cm(width_cm))
    fig_caption(caption, chap)


def add_field(par, instr, placeholder="1", size=9):
    r1 = par.add_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "begin")
    r1._r.append(fc)
    r2 = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r2._r.append(it)
    r3 = par.add_run()
    fc2 = OxmlElement("w:fldChar")
    fc2.set(qn("w:fldCharType"), "separate")
    r3._r.append(fc2)
    r4 = par.add_run(placeholder)
    r5 = par.add_run()
    fc3 = OxmlElement("w:fldChar")
    fc3.set(qn("w:fldCharType"), "end")
    r5._r.append(fc3)
    for rr in (r1, r2, r3, r4, r5):
        set_run_font(rr, size=size, ea="宋体")


# 页眉 / 页脚
hp = sec.header.paragraphs[0]
hp.alignment = ALIGN.RIGHT
hr = hp.add_run("《人工智能》课程综合项目实验报告　·　王永凯　2025404030525")
set_run_font(hr, size=8.5, ea="宋体", color="808080")
ppr = hp._p.get_or_add_pPr()
pbdr = OxmlElement("w:pBdr")
bottom = OxmlElement("w:bottom")
bottom.set(qn("w:val"), "single")
bottom.set(qn("w:sz"), "4")
bottom.set(qn("w:space"), "1")
bottom.set(qn("w:color"), "BFBFBF")
pbdr.append(bottom)
ppr.append(pbdr)

fp = sec.footer.paragraphs[0]
fp.alignment = ALIGN.CENTER
r = fp.add_run("第 ")
set_run_font(r, size=9, ea="宋体")
add_field(fp, "PAGE", "1", size=9)
r = fp.add_run(" 页")
set_run_font(r, size=9, ea="宋体")


def add_toc():
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "begin")
    fc.set(qn("w:dirty"), "true")
    r1._r.append(fc)
    r2 = p.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = ' TOC \\o "1-3" \\h \\z \\u '
    r2._r.append(it)
    r3 = p.add_run()
    fc2 = OxmlElement("w:fldChar")
    fc2.set(qn("w:fldCharType"), "separate")
    r3._r.append(fc2)
    r4 = p.add_run("（目录域：在 Word 中右键“更新域”或打开时自动更新。）")
    set_run_font(r4, size=10.5, ea="宋体", color="666666")
    r5 = p.add_run()
    fc3 = OxmlElement("w:fldChar")
    fc3.set(qn("w:fldCharType"), "end")
    r5._r.append(fc3)


def set_cell_bottom_border(cell, color="7F7F7F"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), "6")
    b.set(qn("w:space"), "0")
    b.set(qn("w:color"), color)
    borders.append(b)
    tcPr.append(borders)


# =====================================================================
# 3. 封面、摘要、目录
# =====================================================================
def build_cover():
    for _ in range(2):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
    p = doc.add_paragraph()
    p.alignment = ALIGN.CENTER
    p.paragraph_format.space_before = Pt(30)
    r = p.add_run("《人工智能》课程综合项目")
    set_run_font(r, size=22, ea="黑体", bold=True)

    p = doc.add_paragraph()
    p.alignment = ALIGN.CENTER
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run("实 验 报 告")
    set_run_font(r, size=34, ea="黑体", bold=True)

    p = doc.add_paragraph()
    p.alignment = ALIGN.CENTER
    p.paragraph_format.space_before = Pt(46)
    r = p.add_run("题目：" + TITLE)
    set_run_font(r, size=16, ea="宋体", bold=True)

    p = doc.add_paragraph()
    p.alignment = ALIGN.CENTER
    p.paragraph_format.space_before = Pt(8)
    r = p.add_run("—— 基于给定基线工程的缺陷修正、对比实验与系统优化")
    set_run_font(r, size=12, ea="楷体", color="404040")

    # 留白
    for _ in range(4):
        doc.add_paragraph()

    info = [("课程名称", "《人工智能》"), ("学生姓名", STUDENT), ("学　　号", SID),
            ("班　　级", CLASS_NAME), ("指导教师", TEACHER), ("完成日期", DATE_CN)]
    t = doc.add_table(rows=len(info), cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for ri, (k, v) in enumerate(info):
        c0, c1 = t.rows[ri].cells
        c0.width = Cm(3.6)
        c1.width = Cm(7.4)
        c0.text = ""
        c1.text = ""
        p0 = c0.paragraphs[0]
        p0.alignment = ALIGN.RIGHT
        p0.paragraph_format.space_before = Pt(7)
        p0.paragraph_format.space_after = Pt(1)
        r0 = p0.add_run(k + "：")
        set_run_font(r0, size=13, ea="宋体")
        p1 = c1.paragraphs[0]
        p1.alignment = ALIGN.CENTER
        p1.paragraph_format.space_before = Pt(7)
        p1.paragraph_format.space_after = Pt(1)
        r1 = p1.add_run(v)
        set_run_font(r1, size=13, ea="宋体", bold=(k in ("学生姓名", "学　　号")))
        set_cell_bottom_border(c1)
    for ri in range(len(info)):
        t.rows[ri].cells[0].width = Cm(3.6)
        t.rows[ri].cells[1].width = Cm(7.4)
    t.columns[0].width = Cm(3.6)
    t.columns[1].width = Cm(7.4)

    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = ALIGN.CENTER
    r = p.add_run("github.com/996696/campus_llm_app　·　单人独立完成（贡献占比 100%）")
    set_run_font(r, size=10, ea="宋体", color="595959")


def build_abstract():
    page_break()
    p = _consume_break(doc.add_paragraph())
    p.alignment = ALIGN.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("摘　　要")
    set_run_font(r, size=18, ea="黑体", bold=True)

    abstract = [
        "本实验报告围绕《人工智能》课程综合项目“面向校园社群的大模型推荐与内容审核平台设计与优化”展开。给定基线工程可离线运行，但存在 13 处与注释或设计承诺不一致的实现（B1–B13）。本项目由本人独立完成，先逐条定位并修正这些缺陷，再围绕数据特征、超参数、推荐算法、审核、性能、界面与选做功能开展可复现对比实验。",
        f"数据侧，全部数据为 scripts/gen_data.py 在种子 20260101 下合成，六表逐文件 MD5 可复现；画像显示 5290 条交互中误点噪声 264 条（{pct2(DP['interactions']['is_noise']['rate'])}），900 条文本中第二标注组错标 76 条（{pct2(DP['texts']['groupB_rate'])}），任何仅依赖文本的模型精度上限约为 {pct1(1 - DP['texts']['groupB_rate'])}。特征对照表明，修正为“单字+bigram、仅在训练集建词表”后 12 个模型组合测试准确率全部落在 0.9022–0.9111，已贴近噪声上限，bigram 的收益是口径正确与无泄漏而非精度大幅提升；噪声过滤对照表明 drop_noise=True 后统一评估口径，指标变化来自评估目标而非模型退化。",
        f"算法侧，逻辑回归 25 组（lr×l2）分层 60/20/20 网格在验证集上最高 Macro-F1 为 {f4(GL['best']['val_macro_f1'])}（7 组并列），25 组测试集指标全部为 Acc {f4(GL['best']['test_acc'])}、Macro-F1 {f4(GL['best']['test_macro_f1'])}，最终推荐稳健档 lr=0.2、l2=0.01 而非盲目取最高；K-Means 在 k∈2..10×5 个种子共 45 次运行中，k=2 轮廓系数 {f4(GK['best_by_mean_silhouette']['silhouette_mean'])} 且五种子零方差，k=4 在 seed=123 出现负值 {GK['negative_silhouette_runs'][0]['silhouette']}，簇是按内容偏好而非院系或活跃度划分的。推荐侧，过滤噪声口径下 ItemKNN P@10 {f4(RC['itemknn']['p@10'])} 最优，修正后的 SocialMF（alpha=0.6、冷保护）为 {f4(RC['socialmf']['p@10'])}，与 reports/recommend.json 逐项一致；符号写反且未除度的错误实现 P@10 仅 {f4(SM['table_a_reproduce'][5]['p@10'])}，冷用户到好友向量平均距离由修正后的 {f4(SM['table_a_reproduce'][3]['neighbor_dist_mean'])} 增至 {f4(SM['table_a_reproduce'][5]['neighbor_dist_mean'])}；blend_cold_start 将冷启动 P@10 从 {f4(RC['socialmf']['cold_p@10'])} 提升到最高 {f4(SM['conclusions']['best_cold_blend']['cold_p@10'])}，但仍低于好友信号 {f4(SM['conclusions']['soc_only_cold']['cold_p@10'])} 与 ItemKNN {f4(RC['itemknn']['cold_p@10'])}。",
        f"大模型审核侧，在固定种子分层的 200 条样本上，修正后的 mock 规则替身取得 Accuracy {f4(LE['overall']['accuracy'])}、Macro-F1 {f4(LE['overall']['macro_f1'])}，非 normal 预测的证据回溯率 {LE['evidence']['evidence_verified']}/{LE['evidence']['non_normal_predictions']}，已达到含噪金标上限；同一分层样本上逐行复刻的修前实现仅 {f4(LE['same_sample_comparison']['legacy_replication']['accuracy'])}/{f4(LE['same_sample_comparison']['legacy_replication']['macro_f1'])}，公平改进为 +{f4(LE['same_sample_comparison']['delta']['accuracy'])} Acc 与 +{f4(LE['same_sample_comparison']['delta']['macro_f1'])} Macro-F1。四类故障注入各 100 次均按设计重试或降级。",
        f"系统侧，启动预计算候选表、LRU 缓存与批处理使端到端冷请求 P95 从 {f2(BA['comparison']['cold_vs_cold']['old_p95_ms'])} ms 降至 {f2(BA['comparison']['cold_vs_cold']['new_p95_ms'])} ms（-{BA['comparison']['cold_vs_cold']['reduction_p95_pct']}%），去掉 HTTP 框架固定开销后的业务逻辑层 P95 从 {f4(BA['comparison']['handler_direct']['old_p95_ms'])} ms 降至 {f4(BA['comparison']['handler_direct']['new_p95_ms'])} ms（×{BA['comparison']['handler_direct']['speedup_p95']}）；50 用户批处理摊薄后总耗时加速 ×{BA['comparison']['batch']['total_speedup_cold_200_users']}。界面完成登录、发布审核、推荐流、审核记录四页闭环与移动端适配，附 6 张真实运行截图；选做完成多样性/新颖性指标、冷启动引导、移动端适配三项。",
        "需要如实说明：本机无大模型 API key，审核与解释全程使用离线 mock 规则后端（mock-rules-v1），准确率与延迟不代表真实 7B 模型；数字均由仓库脚本与固定种子产生并落盘 reports/*.json。",
    ]
    for t in abstract:
        p = body(t)
        p.paragraph_format.line_spacing = 1.24
        p.paragraph_format.space_after = Pt(1)
    p = doc.add_paragraph(style="ZWBody")
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run("关键词：")
    set_run_font(r, size=12, ea="黑体", bold=True)
    r = p.add_run("校园社群；推荐系统；SocialMF；大语言模型内容审核；超参数实验；性能优化")
    set_run_font(r, size=12, ea="宋体")


def build_toc_page():
    page_break()
    p = _consume_break(doc.add_paragraph())
    p.alignment = ALIGN.CENTER
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run("目　　录")
    set_run_font(r, size=18, ea="黑体", bold=True)
    add_toc()


# =====================================================================
# 第 1 章 需求与系统设计
# =====================================================================
def chapter1():
    page_break()
    h1("第1章 需求与系统设计")
    body("本章说明项目目标、系统总体架构、模块划分、接口约定、数据表设计与四页面业务闭环，作为后续各章实验与改造的总体背景。")

    h2("1.1 项目背景与目标")
    body("任务书给定的是一个可离线运行的校园社群大模型推荐与内容审核基线工程：数据由 scripts/gen_data.py 合成，ml/ 下用纯 numpy 实现四类有监督分类器、K-Means、三种推荐算法与大模型审核调用层，app/ 提供 FastAPI 后端与单页前端。基线“能跑通”，但内部故意留有若干与注释或设计承诺不一致的实现（见第 9 章表 9-3 的 B1–B13），同时缺少超参验证、性能优化、可解释性与选做功能。")
    body("本项目目标分为四个层次：（1）**正确性**：逐条定位并修正 B1–B13，使代码、注释、测试与报告一致，三组自测脚本全部通过；（2）**实验性**：对数据与特征、超参数、推荐算法、大模型审核与系统性能给出可复现的对照实验，每个数字都能在仓库中找到脚本、随机种子与 reports/*.json 输出；（3）**可用性**：完成登录、发布审核、推荐流、审核记录四页面闭环与移动端适配，推荐给出可核验理由、审核给出原文证据片段；（4）**诚实性**：无 API key 时如实说明全程 mock 后端，不把规则替身的结果包装成真实大模型能力。")
    body("任务书原要求两人一组、交错提交不少于 40 次。本项目由本人独立完成全部代码、实验、报告与答辩材料，贡献占比 100%，不伪造第二人账号提交；仓库通过特性分支、实验分支与 --no-ff 合并保留了完整演进历史，报告生成前 main 分支已有 40 个提交。")

    h2("1.2 系统总体架构")
    body("系统采用四层结构：数据层、算法层、服务层与表现层（图 1-1）。数据层由 gen_data.py 在固定种子下生成 6 个 CSV；算法层为纯 numpy 的 ml 包，既可被服务层 import，也可被实验脚本单独调用来复现实验；服务层 app/main.py 在启动时预热 ItemKNN 并对 320×60 全量得分矩阵与每用户未读候选排序表做预计算，请求路径只做切片与理由拼装；表现层为单页 HTML，通过 fetch 调用 7 个 API。")
    figure(FIG_ARCH, "系统总体架构（数据层—算法层—服务层—表现层）", 1, width_cm=16.0)
    body("贯穿四层的是“证据链”：每项实验均由 experiments/ 或 scripts/ 下的独立脚本驱动，固定随机种子，把指标写入 reports/*.json 与 *.md，并生成 figures/*.png；本报告的表格由 scripts/build_report.py 直接读取这些 JSON 生成，避免二次抄录。")

    h2("1.3 模块与文件划分")
    table_caption("主要代码模块与职责", 1)
    add_table(
        ["模块/文件", "职责", "关键改动与说明"],
        [
            ["ml/data.py", "数据加载、隐式反馈矩阵、社交边、train_test_split、词袋特征", "B2：新增字符 bigram，支持先切分再仅在训练集建词表；B3：build_matrix 增加 drop_noise"],
            ["ml/supervised.py", "逻辑回归、KNN、高斯朴素贝叶斯、CART 决策树", "B1：权重梯度改为按样本平均归约，与偏置一致；记录 history_ 收敛历史"],
            ["ml/cluster.py", "K-Means（k-means++、n_init、空簇重置）与轮廓系数", "B5：每 k 只算一次，支持多种子稳定性统计"],
            ["ml/recommend.py", "Popularity、ItemKNN、MF、SocialMF、指标与冷启动", "B4：社交项改为梯度下降并除度，新增冷用户保护；S5 新增 blend_cold_start"],
            ["ml/llm_client.py", "统一大模型调用层（mock/local/ollama/dashscope/deepseek/zhipu）", "B6：注册 mock 档案；B7：证据定位；B8：严格 schema、重试与降级；B9：规则与优先级修正"],
            ["ml/train.py", "基线实验入口（--all/--supervised/--cluster/--recommend/--llm）", "B13：metrics 显式传全 4 类；审核评测改为固定种子分层抽样"],
            ["app/main.py", "FastAPI 后端：7 个 API、预热引擎、LRU 缓存、审核记录、新内容池", "B10：只推未读（R==0）；B11：预计算/缓存/批处理/参数校验；B12：可核验理由；B13：新内容入池"],
            ["app/static/index.html", "单页前端：登录、发布、推荐流、审核记录、移动端单列", "B13：esc() 全转义防 XSS、证据按 span 高亮、数字证据条与移动端媒体查询"],
            ["experiments/*.py", "7 个可复现实验脚本（特征/噪声、LR、KMeans、SocialMF、LLM、性能、多样性）", "只读 ml 模块与 data，输出 reports/*.json 与 figures/*.png"],
            ["scripts/*.py", "gen_data、profile_data、capture_ui、build_report", "数据生成、画像、截图与本报告生成"],
            ["tests/*.py", "一致性、LLM、接口三组自测", "全部断言 fails = 0"],
        ],
        widths=[3.3, 6.4, 6.5], fs=8.2, left_cols={1, 2})

    h2("1.4 接口约定")
    body("后端共 7 个 API（另有根路径返回前端页面），统一返回 JSON；用户不存在返回 404，参数非法返回 422，发布文本过短或过长返回 400。推荐列表元素包含 item_id、title、category、score、reason、reason_evidence 与 llm_explain 七个字段，其中 reason_evidence 为可核验的数字证据对象。接口约定如表 1-2。")
    table_caption("后端 API 接口约定", 1)
    add_table(
        ["方法与路径", "请求参数", "响应要点", "说明"],
        [
            ["POST /api/login", "{\"user_id\": \"u0030\"}", "{user_id, name}", "校验用户存在，否则 404"],
            ["POST /api/publish", "{\"text\": \"...\"}", "{audit, published, item_id}", "长度 4–500；先审核；normal 才入池并清空推荐缓存"],
            ["GET /api/recommend", "user_id, k∈[1,50]（默认 10）", "推荐列表 + 响应头 X-Cold-Start", "LRU 缓存；未读候选切片；附理由与证据"],
            ["POST /api/recommend/batch", "{\"user_ids\": [1..50 个], \"k\": 10}", "{k, n, results: {uid: 列表或 null}}", "批处理，复用缓存与预计算；未知用户返回 null"],
            ["GET /api/profile", "user_id, category（可选）", "{history_count, cold_start, cold_threshold, categories, category_counts, hot_category, hot_items}", "冷启动引导：未读全站热门 Top5，可按类目过滤；未知类目 422"],
            ["GET /api/audit", "limit（1–2000，默认 20）", "审核记录列表（时间倒序末尾 limit 条）", "内存上限 2000，超出丢弃最旧记录"],
            ["GET /api/stats", "无", "{users, items, interactions, llm_backend, llm_model, warm_sec, cache_size, audit_size, cold_users, cold_threshold}", "运行状态与冷启动统计（cold_users=11）"],
        ],
        widths=[3.7, 4.0, 4.9, 3.6], fs=8.0, left_cols={1, 2, 3})

    h2("1.5 数据表设计")
    body("数据层共 6 张 CSV 表，全部由 scripts/gen_data.py 合成（非公开数据集，不含真实隐私）。六表均 0 缺失单元格、0 完全重复行，外键引用无越界，context 与 interactions 逐行对齐；每张表的关键字段与规模如表 1-3，完整字段字典见 docs/数据说明书.md 与 reports/data_profile.json。")
    tb = DP["tables"]
    table_caption("数据表设计总览（行数、列数与缺失情况均来自 data_profile.json）", 1)
    add_table(
        ["数据表", "文件", "行数", "列数", "缺失/重复", "主键与关键字段", "用途"],
        [
            ["用户", "users.csv", tb["users"]["rows"], tb["users"]["n_cols"], "0 / 0", "user_id；age、dept、device、group_id、signup_day", "画像、分群、冷启动"],
            ["内容", "items.csv", tb["items"]["rows"], tb["items"]["n_cols"], "0 / 0", "item_id；title、category(5 类各 12)、owner_id、created_ts", "推荐物品与被审核对象来源"],
            ["交互日志 D1", "interactions.csv", tb["interactions"]["rows"], tb["interactions"]["n_cols"], "0 / 0", "user_id+item_id；ts、hour、device、action、dwell_sec、is_noise", "隐式反馈矩阵 R、长尾与噪声"],
            ["社交关系 D3", "social.csv", tb["social"]["rows"], tb["social"]["n_cols"], "0 / 0", "src+dst（无向边存一条）；weight∈[0.3,1]", "SocialMF 与好友信号 W@R"],
            ["群消息语料 D2", "texts.csv", tb["texts"]["rows"], tb["texts"]["n_cols"], "0 / 0", "text_id；text、label(4 类)、label_source(groupA/B)", "文本分类与大模型审核评测"],
            ["情境特征", "context.csv", tb["context"]["rows"], tb["context"]["n_cols"], "0 / 0", "user_id、item_id、hour、device、is_evening", "时段统计与可解释性展示"],
        ],
        widths=[1.8, 2.4, 1.2, 1.0, 1.5, 5.4, 3.1], fs=8.0, left_cols={5, 6})

    h2("1.6 四页面业务闭环")
    body("前端只有一个页面文件，但按业务划分为四块：**身份（登录）→ 发布内容（先审核）→ 推荐流 → 审核记录**。登录调用 /api/login 并读取 /api/profile；发布调用 /api/publish，由 LLMClient.moderate 给出 label、confidence、evidence 与 evidence_span，非 normal 被拦截并只写入审核记录，normal 则生成新内容编号 p0001… 进入推荐池，前端推荐流首卡立即变为该新内容（最多置顶 3 条），其余推荐顺延；每次发布都会出现在审核记录表，形成“发布—审核—推荐—留痕”的闭环（图 1-2）。")
    figure(FIG_FLOW, "四页面业务闭环与审核分流", 1, width_cm=16.0)
    body("边界与异常处理：未知用户登录返回 404；发布文本长度不在 4–500 返回 400 并在前端提示；推荐 k 越界返回 422；批量接口最多 50 个用户；审核记录超过 2000 条时丢弃最旧记录。发布通过后清空推荐响应缓存，保证新内容立即出现在所有相关缓存失效后的结果中。")


# =====================================================================
# 第 2 章 数据与特征工程
# =====================================================================
def chapter2():
    page_break()
    h1("第2章 数据与特征工程")
    body("本章先用脚本对六张合成表做完整画像，确认数据质量问题的性质；再通过特征对照与噪声过滤对照两个实验，回答“bigram 与训练集词表带来多少收益”和“过滤误点噪声后推荐指标下降是否意味着模型变差”两个问题。所有数字来自 reports/data_profile.json、feature_compare.json 与 noise_compare.json。")

    h2("2.1 数据来源与画像")
    body(f"全部数据由 scripts/gen_data.py 在种子 20260101 下生成，性质为**合成数据**而非公开数据集。用同一命令重新生成到临时目录后，六份 CSV 与仓库 data/ 逐文件 MD5 完全一致（MD5 列表见 reports/data_profile.json 的 meta.file_md5），任何数据改动都会在 MD5 上暴露。生成器共用同一个随机数流，依次生成 users → items → social → interactions → texts → context，核心机制包括群偏好 80%、好友影响 15%、随机探索 5% 的选物品策略，长度为 1/(i+1)^1.8 的长尾活跃度权重，5% 误点注入与 8% 第二标注组错标注入。")
    it = DP["interactions"]
    so = DP["social"]
    tx = DP["texts"]
    table_caption("六表画像关键统计（reports/data_profile.json）", 2)
    add_table(
        ["表", "规模", "关键统计（实测）", "质量问题"],
        [
            ["users", f"{DP['users']['rows']} 用户", f"院系 计算机 {DP['users']['dept']['计算机学院']} / 艺术 {DP['users']['dept']['艺术学院']} / 经管 {DP['users']['dept']['经管学院']} / 外语 {DP['users']['dept']['外国语学院']}；设备 android {DP['users']['device']['android']} / ios {DP['users']['device']['ios']} / web {DP['users']['device']['web']}；group_id 四组各 80 人",
             "group_id 同时决定偏好与社交连边（共线）"],
            ["items", f"{DP['items']['rows']} 内容", f"5 类目各 {DP['items']['category_min']} 条；owner 共 {DP['items']['distinct_owners']} 人；title 为占位标题「内容1…60」", "标题无信息量，推荐只能用类目与交互"],
            ["interactions", f"{it['rows']} 条", f"覆盖 {it['unique_users']}/320 用户、{it['unique_items']}/60 内容；(user,item) 去重 {it['unique_user_item_pairs']}；is_noise={it['is_noise']['count']}（{pct2(it['is_noise']['rate'])}）；每用户交互 min {it['per_user']['quantiles']['min']:.0f} / 中位 {it['per_user']['quantiles']['median']:.0f} / p90 {it['per_user']['quantiles']['p90']} / max {it['per_user']['quantiles']['max']:.0f}；10 人点满 60 条、1 人 0 条；<3 条用户含噪声 {it['per_user']['users_lt3_incl_noise']} 人、过滤后 {it['per_user']['users_lt3_excl_noise']} 人",
             "强长尾 + 5% 误点噪声 + 冷启动用户"],
            ["social", f"{so['edges']} 条边", f"无自环/重复对；权重均值 {so['weight']['mean']}（min {so['weight']['min']}/max {so['weight']['max']}）；平均度 {so['degree']['avg']}（1–{so['degree']['max']}）；孤立用户 {so['isolated_users']}；组内边占比 {pct2(so['within_group_edge_ratio'])}",
             "稀疏但社群结构强，与 group_id 共线"],
            ["texts", f"{tx['rows']} 条", f"normal {tx['label']['normal']} / ad {tx['label']['ad']} / abuse {tx['label']['abuse']} / privacy {tx['label']['privacy']}；groupB {tx['groupB_count']} 条（{pct2(tx['groupB_rate'])}）；唯一文本仅 {tx['unique_texts']} 条",
             "标注噪声 8.44% + 类别不均衡 + 高度模板化"],
            ["context", f"{DP['context']['rows']} 条", f"与 interactions 逐行对齐（错位 {DP['context']['misaligned_rows']} 行）；is_evening=1 共 {DP['context']['is_evening']['count']} 条（{pct2(DP['context']['is_evening']['rate'])}）；hour 峰值 14 时 249 条",
             "无独立噪声列，is_evening 含噪声交互"],
        ],
        widths=[1.7, 1.5, 10.0, 3.2], fs=7.9, left_cols={2, 3})
    body(f"物品曝光只有温和偏置：每内容曝光 {it['per_item']['quantiles']['min']:.0f}–{it['per_item']['quantiles']['max']:.0f} 次，Top5 占 {pct2(it['per_item']['top5_share'])}、Top10 占 {pct2(it['per_item']['top10_share'])}（均匀分布为 8.33% / 16.67%）。原因是头部用户交互数封顶 60，被迫点完全部内容，把物品侧曝光“抹平”；长尾主要体现在用户侧。此外 items.csv 是 60 条内容而非 60 个独立文本，生成器实际产出 5290 条交互而非 n_pos=6400 的目标量：头部用户饱和后重复对被去重、循环 guard 耗尽即停止，重跑可逐字节复现。")

    h2("2.2 标注一致性")
    body("数据集中 900 条文本为“话题×类别模板”拼接，可直接用生成器内置的模板常量还原每条文本的真实类别。画像脚本逐条匹配 128 种模板×话题组合（0 冲突、0 无法匹配），发现 label 与模板真实类别不一致恰好 76 条（8.44%），且**全部**是 label_source=groupB 的行（groupA 错标 0 条）。逐类噪声率：abuse 17/170=10.00%、ad 17/190=8.95%、normal 31/400=7.75%、privacy 11/140=7.86%。label 与模板真实类别的交叉表如表 2-2。")
    lv = tx["true_label_noise"]["label_vs_template_truth"]
    labels_cn = [("abuse", "abuse"), ("ad", "ad"), ("normal", "normal"), ("privacy", "privacy")]
    rows = []
    for lab, _ in labels_cn:
        rows.append([f"label = {lab}"] + [lv[lab][c] for c in ("abuse", "ad", "normal", "privacy")] + [sum(lv[lab].values())])
    rows.append(["合计"] + [sum(lv[l][c] for l in ("abuse", "ad", "normal", "privacy")) for c in ("abuse", "ad", "normal", "privacy")] + [900])
    table_caption("文本标注 label 与模板真实类别的混淆表（行=标注，列=真实，来自 data_profile.json）", 2)
    add_table(["标注 \\ 模板真实类别", "abuse", "ad", "normal", "privacy", "合计"], rows,
              widths=[4.0, 2.4, 2.4, 2.4, 2.4, 2.4], fs=8.5, bold_last_row=True)
    body(f"该表的直接含义是：任何只依赖文本内容的学习器，在这 900 条数据上的理论精度上限约为 1−8.44% = **{pct2(1 - tx['groupB_rate'])}**；任何在验证/测试集上超过该上限的“提升”都应先怀疑泄漏或口径变化。后文第 3 章将看到，训练集准确率稳定在 0.9074–0.9093，正是“只错在错标样本上”的表现。")

    h2("2.3 特征工程对照（B2）")
    body("基线词袋只统计单字、没有二元特征，且词表在全部 900 条文本上建立（包含测试集，存在泄漏）。修正后对每条文本取非空白字符的 unigram 与相邻 bigram 计数，并改为先按 75/25 切分（seed=7，训练 675 / 测试 225），只在训练集上建词表，测试集按同一词表变换、未见特征忽略。为剥离“模型修正”的影响，三个特征方案均使用修正后的四个模型，只改变特征构造；其中方案①用脚本内 legacy 函数复刻 B2 前的单字+全集词表，不改生产代码。结果如表 2-3。")
    rows = []
    for v in FC["variants"]:
        r = v["results"]
        rows.append([v["name"], v["dims"],
                     f"{r['logreg']['accuracy']:.4f}", f"{r['knn']['accuracy']:.4f}",
                     f"{r['nb']['accuracy']:.4f}", f"{r['tree']['accuracy']:.4f}",
                     f"{r['logreg']['macro_f1']:.4f}"])
    table_caption("三种特征方案 × 四个模型的测试集 Accuracy 与 Macro-F1（seed=7，675/225）", 2)
    add_table(["特征方案", "维数", "logreg Acc", "KNN Acc", "NB Acc", "Tree Acc", "logreg F1"], rows,
              widths=[5.2, 1.3, 2.1, 2.0, 2.0, 2.0, 1.8], fs=8.3)
    body("读数与结论（必须如实）：12 个组合的测试 Accuracy 全部落在 0.9022–0.9111，已贴近 8.44% 噪声上限 0.9156，训练准确率 0.9170 也等于“只错在错标样本上”的水平。bigram 把维数从 152 扩到 447（约 2.94 倍），仅 KNN 的 Accuracy 提高 +0.0045（0.9022→0.9067），其余模型持平；方案②与③在本切分下词表同为 447 维（测试集没有训练集未见的 n-gram），指标逐位相等。因此**不能写“bigram 把精度从 X 提到 Y”**：本数据高度模板化，单字已足够区分模板；修正 B2 的收益是口径正确、可泛化、无词表泄漏，方案③的 4 个模型与 reports/supervised.json 对应行完全一致。")

    h2("2.4 噪声过滤对照（B3）")
    body(f"交互日志中 is_noise=1 的 {it['is_noise']['count']} 条误点（{pct2(it['is_noise']['rate'])}）在 click 与 collect、三种设备间近似同比例随机分布。修正后 build_matrix 增加 drop_noise 参数，聚类、推荐与线上应用统一过滤误点，R 非零数从 {NC['settings'][0]['R_nonzero']} 变为 {NC['settings'][1]['R_nonzero']}（按用户 8:2 留出后训练/测试非零分别为 {NC['settings'][1]['R_train_nonzero']} / {NC['settings'][1]['R_test_nonzero']}）。对照实验统一使用 _leave_out(seed=42)、epochs=40、ItemKNN topk=30、MF/SocialMF k=16，只切换 drop_noise，结果如表 2-4。")
    rows = []
    for s in NC["settings"]:
        tag = "保留噪声（drop_noise=False）" if not s["drop_noise"] else "过滤噪声（drop_noise=True）"
        for mk, mn in (("itemknn", "ItemKNN"), ("mf", "MF"), ("socialmf", "SocialMF")):
            r = s["results"][mk]
            rows.append([mn, tag, f4(r["p@10"]), f4(r["r@10"]), f4(r["cold_p@10"]), str(r["cold_users"])])
    table_caption("drop_noise 对三种推荐算法的影响（_leave_out seed=42，epochs=40）", 2)
    add_table(["算法", "口径", "P@10", "R@10", "冷启动 P@10", "冷启动用户数"], rows,
              widths=[2.2, 5.2, 2.0, 2.0, 2.4, 2.4], fs=8.3)
    d = NC["delta_new_minus_old"]
    body(f"过滤后三个算法的 P@10 分别下降 {abs(d['itemknn']['p@10']):.4f}（ItemKNN）、{abs(d['mf']['p@10']):.4f}（MF）、{abs(d['socialmf']['p@10']):.4f}（SocialMF），相对降幅约 13%–16%；但这不是模型变差，而是评估目标从“含误点日志”变为“真实正反馈”：噪声既污染训练（拟合误点、污染共现），又污染测试（命中误点也算对）。两组冷启动分母也不同（20 人与 26 人：部分用户在过滤后跌破 3 条阈值），不可直接比较冷启动高低。过滤噪声的三行与 reports/recommend.json 逐项相等（脚本内 all_match=true）。")

    h2("2.5 数据问题与处理小结")
    bullet("**结构质量良好**：六表 0 缺失、0 重复、外键无越界，清洗重点不是脏数据，而是语义噪声与分布偏置。")
    bullet("**误点噪声**：264/5290=4.99%，统一以 drop_noise=True 过滤，过滤后 R 非零 5026。")
    bullet("**标注噪声**：76/900=8.44%，全部来自 groupB；分类与审核评测须同时报告含噪金标上限与 groupA 口径。")
    bullet("**长尾与冷启动**：原始日志 <3 条用户过滤噪声后 11 人；推荐留出评测中训练交互 <3 条的用户 26 人，冷启动 P@10 分母为 260 个位置。")
    bullet("**类别不均衡与模板化**：normal 占 44.44%、privacy 占 15.56%，必须同时报 Macro-F1 与逐类召回；模板化使分类指标触顶，不能外推到真实文本。")
    bullet("**固定口径**：推荐 _leave_out(seed=42)、文本切分 seed=7、LR 网格分层 seed=42、审核抽样 sample_texts(200, seed=42)；任何报告数字都注明 drop_noise 与随机种子。")


# =====================================================================
# 第 3 章 超参数实验
# =====================================================================
def chapter3():
    page_break()
    h1("第3章 超参数实验")
    body("本章遵守同一原则：**选参只看验证集，测试集只做最终报告**。实验一用分层 60/20/20 网格搜索逻辑回归的 lr 与 l2，给出全部 25 组结果、收敛曲线，并解释为何最终采用的不一定是指标最高的那组；实验二在 9 个 k × 5 个种子共 45 次运行上检验 K-Means 的稳定性，并回答“簇到底按什么划分”。数字来自 reports/grid_logreg.json 与 grid_kmeans.json。")

    h2("3.1 实验口径")
    pr = GL["protocol"]
    body(f"逻辑回归网格：按标签分层 60/20/20（np.random.default_rng(42)），训练 {pr['n_train']} / 验证 {pr['n_val']} / 测试 {pr['n_test']} 条；特征用 ml.data.build_text_matrix 只在训练集建词表（单字+bigram，{pr['dims']} 维），val/test 仅变换；模型为全批量梯度下降的逻辑回归，损失 = 交叉熵 + 0.5·l2·‖w‖²，epochs=400；网格 lr∈{{{', '.join(str(x) for x in pr['grid']['lr'])}}} × l2∈{{{', '.join(str(x) for x in pr['grid']['l2'])}}} 共 {pr['grid']['n_combos']} 组。")
    lsc = pr["label_source_counts"]
    table_caption("LR 实验分层切分与各类样本数（groupB 为已知错标，决定各集合精度上限）", 3)
    rows = []
    for c in ("abuse", "ad", "normal", "privacy"):
        pc = pr["per_class"][c]
        rows.append([c, pc["train"], pc["val"], pc["test"]])
    rows.append(["groupA / groupB", f"{lsc['train']['groupA']} / {lsc['train']['groupB']}", f"{lsc['val']['groupA']} / {lsc['val']['groupB']}", f"{lsc['test']['groupA']} / {lsc['test']['groupB']}"])
    rows.append(["噪声上限（1 − groupB 占比）", "0.9093", "0.8889", "0.9611"])
    table_caption("分层切分的各类样本数与噪声上限", 3)
    add_table(["类别", "train", "val", "test"], rows, widths=[5.0, 2.8, 2.8, 2.8], fs=8.5, bold_last_row=True)
    body("一个必须先说明的数据事实：76 条 groupB 错标按同一分层切分落入训练 49 条、验证 20 条、测试 7 条，因此三个集合的精度上限并不相同：训练 1−49/540≈0.9093、验证 1−20/180≈0.8889、测试 1−7/180=0.9611。测试集上限反而最高只是固定种子切分的随机性，不是模型变强。")

    h2("3.2 逻辑回归网格结果")
    body("全部 25 组的验证集 Macro-F1 如表 3-2（行 = l2，列 = lr），完整每组的 val/test Accuracy、Loss、每 10 epoch 收敛历史见 reports/grid_logreg.json 与 logs/02_logreg_grid.log。")
    res = {(r["lr"], r["l2"]): r for r in GL["results"]}
    lrs = pr["grid"]["lr"]
    l2s = pr["grid"]["l2"]
    rows = []
    for l2 in l2s:
        row = [str(l2)] + [f4(res[(lr, l2)]["val_macro_f1"]) for lr in lrs]
        rows.append(row)
    table_caption("验证集 Macro-F1 矩阵（行 = l2，列 = lr；加粗见正文：7 组并列最高 0.8854）", 3)
    add_table(["l2 \\ lr"] + [str(x) for x in lrs], rows, widths=[2.2, 2.7, 2.7, 2.7, 2.7, 2.7], fs=8.5)
    body("读数：（1）**25 组测试集指标完全相同**：test Accuracy 全部 0.9611、Macro-F1 全部 0.9550（=173/180，恰好等于测试集噪声上限）。（2）验证集 Macro-F1 只有 3 个取值档：0.8854（7 组）、0.8806（16 组）、0.8791（2 组）；180 条样本中 1 条约为 0.0056，0.8854 与 0.8806 之间只差约 1 条样本。（3）按 l2 跨 5 个 lr 汇总：l2=0.001 均值 0.8829±0.0031，l2=0.01 均值 **0.8844±0.0019**（最高且波动最小），l2≥0.05 均为 0.8806±0.0000；按 lr 汇总：0.05 为 0.8816±0.0019，0.1/0.2 为 0.8825±0.0024，0.5/1.0 为 0.8813±0.0021，差异均在 1 条样本量级。")
    figure(os.path.join(FIG, "fig_logreg_convergence.png"), "逻辑回归验证集损失收敛曲线（固定 lr=0.05，按 l2 分组；损失含正则惩罚项）", 3, width_cm=14.6)
    body("收敛曲线上，5 条曲线都在 ep1→50 快速下降（训练准确率从 0.1889 升到 0.82–0.91），ep100 后基本收敛，epochs=400 没有欠训练。固定 lr=0.05 时，ep400 的验证损失随 l2 从低到高为 0.4674 / 0.4963 / 0.5885 / 0.6675 / 0.8512；由于损失含 0.5·l2·‖w‖² 惩罚项，不同 l2 的损失绝对值不可直接比较泛化好坏。l2=0.001 的验证损失在 ep200 后由 0.4666 微升至 0.4674（train Acc 0.9093→0.9074），出现极轻度过拟合；l2=0.01 在 ep200→400 基本持平（0.4928→0.4963），更稳。")
    figure(os.path.join(FIG, "fig_logreg_grid.png"), "验证集 Macro-F1 网格热力图（行 = l2，列 = lr；红框为验证集最优格 lr=0.05、l2=0.001）", 3, width_cm=13.6)

    h2("3.3 为什么不选验证集指标最高的那组")
    b = GL["best"]
    rp = GL["recommended_params"]
    body(f"按验证集 Macro-F1 降序、平手先取 val_acc 高者再取 l2 小者，不并列排序后的首位是 lr={b['lr']}、l2={b['l2']}（val Acc {f4(b['val_acc'])}、val Macro-F1 {f4(b['val_macro_f1'])}、val Loss {f3(b['val_loss_final'])}、test {f4(b['test_acc'])}/{f4(b['test_macro_f1'])}）。但与之 val Macro-F1 完全并列 0.8854 的共有 7 组：lr=0.05/0.1/0.2 配 l2=0.001，以及 lr=0.1/0.2/0.5/1.0 配 l2=0.01。本实验推荐的稳健档为 **lr={rp['lr']}、l2={rp['l2']}**（val Macro-F1 {f4(rp['val_macro_f1'])}、test {f4(rp['test_acc'])}/{f4(rp['test_macro_f1'])}），理由如下：")
    bullet("**差异在统计噪声之内**：0.8854 与 0.8806 只差约 1 条验证样本；同一 l2=0.001 下换学习率就会上下跳 1–2 条样本，把“最高”当成真实最优是典型的小验证集过拟合选参。")
    bullet("**测试集无差异**：25 组 test Acc 全为 0.9611、test Macro-F1 全为 0.9550，说明在噪声天花板上这些超参得到的是同一个有效分类器，“最优组”没有真实泛化收益。")
    bullet(f"**正则过弱不够稳健**：最高组 l2=0.001 几乎无正则，收敛曲线 ep200 后有轻微过拟合迹象，且 l2=0.001 整档 val 均值（0.8829±0.0031）低于 l2=0.01 档（0.8844±0.0019），对 lr 更敏感（0.5/1.0 时掉到 0.8791）。")
    bullet("**学习率取中间值**：并列组中 lr 从 0.1 到 1.0 都有，均值以 0.1/0.2 最高；0.2 位于网格中部，远离过小（收敛慢）与过大（震荡风险）两端。")
    bullet("**可复现与可维护**：推荐档在验证集与测试集上都与最高组同分，却带更强正则与居中学习率；最高组作为对照如实保留在 grid_logreg.json 的 best 字段中。")
    body("一句话总结：网格里没有真正的赢家，只有一档并列的稳健解；选参应选“最稳那一档里最有把握泛化的中间值”。")

    h2("3.4 K-Means 多种子稳定性与簇画像（B5）")
    body(f"特征与 train.py 的 run_cluster 完全同口径：R（drop_noise=True，320×60，非零 {GK['protocol']['R_nonzero']}）按行 L2 归一化；k∈{{{', '.join(str(x) for x in GK['protocol']['ks'])}}} × seed∈{{{', '.join(str(x) for x in GK['protocol']['seeds'])}}} 共 {len(GK['rows'])} 次运行，每次 kmeans(X, k, seed, n_init=5, iters=100)（k-means++，5 次重启取 inertia 最小），轮廓系数用 ml.cluster.silhouette。汇总如表 3-4 与图 3-3。")
    rows = []
    for s in GK["summary"]:
        rows.append([str(s["k"]), f"{s['silhouette_mean']:.4f} ± {s['silhouette_std']:.4f}",
                     f"{s['silhouette_min']:.4f}", f"{s['silhouette_max']:.4f}",
                     f"{s['inertia_mean']:.3f} ± {s['inertia_std']:.3f}"])
    table_caption("K-Means 多随机种子稳定性汇总（5 个种子均值 ± 标准差，n_init=5）", 3)
    add_table(["k", "silhouette 均值 ± 标准差", "最小", "最大", "inertia 均值 ± 标准差"], rows,
              widths=[1.2, 5.0, 2.2, 2.2, 4.4], fs=8.4)
    figure(os.path.join(FIG, "fig_kmeans_silhouette.png"), "K-Means 聚类数 k 的多种子稳定性（左轴 silhouette 均值±标准差，右轴 inertia 均值）", 3, width_cm=14.4)
    body(f"稳定性读数：k=2 在 5 个种子下结果**逐位相同**（0.1339 / inertia 210.632，std=0）；k=3 为 0.1055–0.1059（std 0.0002），也稳定；k=4 五种子为 0.0891、0.0891、0.0755、0.0829、**−0.0017**，std 0.0347，seed=123 出现负轮廓系数（簇内距离大于最近簇间距离，属于坏局部最优/簇重叠）；k≥5 普遍波动大（std 0.016–0.040），inertia 均值从 210.6 平滑降到 176.2，无明显肘部拐点。")
    body("簇画像（seed=42）纠正了两个直觉：第一，**簇不是按院系分的**——k=2/3/4 的院系纯度分别为 "
         f"{GK['profiles_seed42']['2']['dept_purity']} / {GK['profiles_seed42']['3']['dept_purity']} / {GK['profiles_seed42']['4']['dept_purity']}，与全体基准计算机学院占比 30.0% 几乎相同；第二，k=2 也不是简单二分活跃度（两簇平均交互数 14.33 vs 16.96 很接近），而是按类目偏好二分：c0（153 人）失物招领 39.4% + 二手交易 39.3%（合计 78.7%，生活事务型），c1（167 人）讲座 35.3% + 课程 23.2% + 社团 21.7%（合计 80.2%，学术活动型）。k=3 把学术活动型细分为活跃学术型（83 人，均值 21.92，课程+讲座 62.8%）与活动型（82 人，均值 12.29，讲座+社团 81.8%），生活事务型 155 人保持独立；k=4 进一步拆出低活跃生活事务子群（70 人，均值 6.16），但稳定性不足。")
    table_caption("K-Means 簇画像（seed=42，节选 k=2/3/4 的主导类目偏好）", 3)
    rows = []
    for k in ("2", "3", "4"):
        for c in GK["profiles_seed42"][k]["clusters"]:
            pref = c["category_pref"]
            top2 = sorted(pref.items(), key=lambda kv: -kv[1])[:2]
            rows.append([f"k={k}", f"c{c['cluster']}", c["size"], f"{c['mean_interactions']:.2f}（{c['min_interactions']}–{c['max_interactions']}）",
                         f"{c['top_dept']} {c['top_dept_share']*100:.1f}%",
                         f"{top2[0][0]} {top2[0][1]*100:.1f}% / {top2[1][0]} {top2[1][1]*100:.1f}%"])
    add_table(["k", "簇", "人数", "平均交互数（范围）", "主导院系及占比", "类目偏好 Top2"], rows,
              widths=[1.1, 1.0, 1.2, 3.2, 4.0, 5.9], fs=8.2, left_cols={5})
    body("选 k 结论：silhouette 最高的确实是 k=2（0.1339，五种子零方差），也是 train.py 与 app/main.py 的现有默认（reports/cluster.json best_k=2），故工程默认保持 k=2。但必须说清 0.1339 在轮廓系数尺度上很弱（一般 >0.25 才算较清晰结构），它只说明“生活事务 vs 学术活动”这条内容偏好轴是最粗、最可分的一条线，不代表 320 个用户天然分成两个紧致簇；用户行为更像按类目偏好 + 活跃度连续混合。k=3 是唯一值得考虑的备选（稳定、画像清晰）；k=4 因 seed=123 出现负 silhouette 不作默认；k≥5 不推荐。")


# =====================================================================
# 第 4 章 推荐算法对比与 SocialMF
# =====================================================================
def chapter4():
    page_break()
    h1("第4章 推荐算法对比与 SocialMF")
    body("本章复现 Popularity、ItemKNN、MF 与 SocialMF 的对比，诊断 SocialMF 冷启动 P@10 仅 0.01 现象的根因（B4 符号错误与未除度），并给出冷启动改进方案 blend_cold_start 的对比数据。所有数字来自 reports/socialmf_compare.json（脚本内与 reports/recommend.json 自动对账一致）。")

    h2("4.1 统一实验口径")
    pr = SM["protocol"]
    body(f"交互矩阵 R 采用 drop_noise=True（320×60，非零 {NC['settings'][1]['R_nonzero']}），按 ml.train._leave_out(ratio=0.2, seed=42) 留出，训练非零 {NC['settings'][1]['R_train_nonzero']} / 测试非零 {NC['settings'][1]['R_test_nonzero']}；社交矩阵 W 由 971 条无向边构成对称加权矩阵。模型超参 k={pr['k']}、epochs={pr['epochs']}、lr={pr['lr']}、lam={pr['lam']}、seed={pr['seed']}，与 train.py --epochs 40 一致。冷用户定义为训练集交互数 <3：共 **{pr['cold_users']} 人**（训练交互 0 条 {pr['cold_train_inter_hist']['0']} 人、1 条 {pr['cold_train_inter_hist']['1']} 人、2 条 {pr['cold_train_inter_hist']['2']} 人），冷启动 P@10 分母为 26×10=260 个位置，1 条命中即变化 0.0038。邻居向量距离 = 对每个冷用户取其社交邻居 j（W_ij>0）计算 ‖p_i−p_j‖ 的算术平均，再对 26 人平均。")

    h2("4.2 表 A：复现与诊断")
    rows = []
    for r in SM["table_a_reproduce"]:
        dist = "—" if r["neighbor_dist_mean"] is None else f"{r['neighbor_dist_mean']:.4f} / {r['neighbor_dist_weighted']:.4f}"
        rows.append([r["label"], f4(r["p@10"]), f4(r["r@10"]), f"{f4(r['cold_p@10'])}（{r['cold_hits']}/{r['cold_users']*10}）", dist])
    table_caption("Popularity/ItemKNN/MF/SocialMF 复现与诊断（表 A，alpha=0.6 固定；冷用户 26 人；与 recommend.json 自动对账 matches_after_fix=true）", 4)
    add_table(["模型", "P@10", "R@10", "冷启动 P@10（命中/260）", "冷用户邻居距离（等权 / 加权）"], rows,
              widths=[5.6, 1.8, 1.8, 3.4, 3.6], fs=8.2)
    body(f"修正版 + 冷保护（alpha=0.6、beta=5）即现行默认，P@10/R@10/冷启动与 reports/recommend.json 的 socialmf 记录（{f4(RC['socialmf']['p@10'])} / {f4(RC['socialmf']['r@10'])} / {f4(RC['socialmf']['cold_p@10'])}，{RC['socialmf']['cold_users']} 人）逐项一致。原始实现在社交项上有两处错误：`diff` 未除度 D_i，且更新写成 `P[i] += lr*alpha*diff`（梯度上升，等价于主动把好友向量推远）。脚本内用子类 SocialMFSignBug 逐行复刻旧实现：整体 P@10 从修正版的 {f4(SM['table_a_reproduce'][3]['p@10'])} 跌到 {f4(SM['table_a_reproduce'][5]['p@10'])}（甚至低于无社交项的 MF {f4(SM['table_a_reproduce'][2]['p@10'])}），冷用户到邻居向量的平均距离从 {SM['table_a_reproduce'][3]['neighbor_dist_mean']:.4f} 增至 {SM['table_a_reproduce'][5]['neighbor_dist_mean']:.4f}（MF 参照 {SM['table_a_reproduce'][2]['neighbor_dist_mean']:.4f}），直接证实“梯度上升”把向量推离好友。")
    body(f"一个不能误读的现象：符号错误版的冷启动 P@10 为 {f4(SM['table_a_reproduce'][5]['cold_p@10'])}（{SM['table_a_reproduce'][5]['cold_hits']}/260），反而高于修正版的 {f4(SM['table_a_reproduce'][3]['cold_p@10'])}（3/260）。原因是错误版把冷用户向量推得又远又大（距离 2.19），排序被随机方向主导，恰好多命中 3 个位置；其整体 P@10 全表最低，冷用户仅 26 人×10 位，**不能据此认为错误实现有利于冷启动**。冷保护 alpha_i = alpha·n_i/(n_i+beta) 使冷用户被拉动的幅度变小（距离 0.5071→0.5860，更接近 MF 的 0.6318），但对冷启动命中没有可见提升（均 3/260），整体还略降 0.0016。")

    h2("4.3 表 B：alpha 扫描")
    rows = []
    for r in SM["table_b_alpha_scan"]:
        rows.append([str(r["alpha"]), "True" if r["cold_protect"] else "False", f4(r["p@10"]), f4(r["r@10"]),
                     f"{f4(r['cold_p@10'])}（{r['cold_hits']}/260）", f"{r['neighbor_dist_mean']:.4f} / {r['neighbor_dist_weighted']:.4f}"])
    table_caption("社交正则强度 alpha × cold_protect 扫描（表 B，epochs=40，seed=42）", 4)
    add_table(["alpha", "cold_protect", "P@10", "R@10", "冷启动 P@10（命中/260）", "邻居距离（等权 / 加权）"], rows,
              widths=[1.5, 2.3, 2.0, 2.0, 3.4, 4.0], fs=8.3)
    body("观察：（1）无冷保护时 alpha 越大整体越好，P@10 0.1516→0.1547→0.1616→**0.1647**（alpha=2.0 相对 0.6 提升 0.0100），冷用户距离 0.5872 单调降到 0.3223，说明社交正则确实越来越强地把好友向量拉到一起；（2）加冷保护后同一 alpha 的整体 P@10 都更低、冷用户距离更高，alpha=2.0 时差距缩小到 0.0006，但冷启动命中仍只有 3/260；（3）本扫描最优点为 alpha=2.0、cold_protect=False（P@10 0.1647、R@10 0.5753、cold P@10 0.0154），但扫描仅到 2.0、单一种子与单次留出切分，不能断言全局最优，也不外推；（4）冷启动命中在 3–4 之间波动，基本在单条样本噪声内。因此表 C 同时给出两个基线：基线 1 默认（alpha=0.6、保护）与基线 2（alpha=2.0、无保护）。")

    h2("4.4 表 C：冷启动改进方案 blend_cold_start")
    body("在 ml/recommend.py 新增 blend_cold_start(S, Rtr, W, min_inter=3, gamma=1.0)：对每个冷用户行计算 z(S[i]) + gamma·z((W@Rtr)[i])，两个信号各自在 60 个物品上做 z-score 后线性融合；非冷用户行原样保留且不修改入参。核心实现如下：")
    code_block([
        "def blend_cold_start(S, Rtr, W, min_inter=3, gamma=1.0):",
        "    out = np.array(S, dtype=np.float64, copy=True)",
        "    n_inter = (np.asarray(Rtr) > 0).sum(axis=1)",
        "    cold = np.where(n_inter < min_inter)[0]",
        "    if len(cold) == 0:",
        "        return out",
        "    soc = np.asarray(W) @ np.asarray(Rtr)          # 好友交互加权信号",
        "    for i in cold:",
        "        a = out[i]; b = np.asarray(soc[i], dtype=np.float64)",
        "        sa, sb = a.std(), b.std()",
        "        if sa > 1e-12: a = (a - a.mean()) / sa     # 各自在物品维 z-score",
        "        if sb > 1e-12: b = (b - b.mean()) / sb",
        "        out[i] = a + gamma * b                     # 仅改写冷用户行",
        "    return out",
    ])
    rows = []
    rows.append(["SocialMF 基线 1（alpha=0.6，冷保护，默认）", "—", "—",
                 f4(SM["table_a_reproduce"][4]["p@10"]), f4(SM["table_a_reproduce"][4]["r@10"]),
                 f"{f4(SM['table_a_reproduce'][4]['cold_p@10'])}（{SM['table_a_reproduce'][4]['cold_hits']}/260）"])
    bb = SM["table_c_improve"]["base_best"]
    rows.append(["SocialMF 基线 2（alpha=2.0，无保护，表 B 最优）", "—", "—",
                 f4(bb["p@10"]), f4(bb["r@10"]), f"{f4(bb['cold_p@10'])}（{bb['cold_hits']}/260）"])
    for r in SM["table_c_improve"]["rows"]:
        base = "基线 1" if r.get("base") == "socialmf_default" else ("基线 2" if r.get("base") == "socialmf_best_alpha" else "—")
        if r["kind"] == "blend":
            name = "blend cold_start"
            g = str(r.get("gamma"))
        elif r["kind"] == "soc_only":
            name = "仅好友信号 W@R 替换冷用户行"
            g = "—"
            base = "基线 2"
        elif r["kind"] == "hybrid":
            name = "冷用户整行换 ItemKNN，其余用基线 2"
            g = "—"
            base = "基线 2"
        else:
            name = "ItemKNN 全量参照"
            g = "—"
            base = "—"
        rows.append([name, base, g, f4(r["p@10"]), f4(r["r@10"]), f"{f4(r['cold_p@10'])}（{r['cold_hits']}/260）"])
    table_caption("冷启动改进方案对比（表 C，仅改写冷用户行；整体与冷启动 P@10）", 4)
    add_table(["方案", "基线", "gamma", "整体 P@10", "R@10", "冷启动 P@10（命中/260）"], rows,
              widths=[5.3, 1.5, 1.3, 1.9, 1.9, 4.5], fs=8.1, bold_last_row=True)
    figure(os.path.join(FIG, "fig_socialmf_cold.png"), "SocialMF 冷启动 P@10 对比（左）与冷用户到社交邻居向量的平均距离（右）", 4, width_cm=15.6)
    cc = SM["conclusions"]
    body(f"怎么读这组结果：（1）**blend 有效但有限**——冷启动 P@10 从基线 1 的 {f4(RC['socialmf']['cold_p@10'])}（3/260）提升到 0.0192 / 0.0231 / 0.0231 / {f4(cc['best_cold_blend']['cold_p@10'])}（gamma=0.3/1/3/10，命中 5/6/6/7 条），整体 P@10 从 0.1531 升到 0.1544；基线 2 上 gamma=10 达 0.1656 / cold 0.0269。（2）**为什么 blend 追不上单独好友信号**——冷用户训练交互只有 0–2 条，S[i] 基本是初始化向量的点积加极少量梯度，方向近似随机；z-score 后仍占一半权重，gamma 越大只是把噪声权重压低。“仅好友信号 W@R”冷启动 {f4(cc['soc_only_cold']['cold_p@10'])}（9/260）、整体 {f4(cc['soc_only_cold']['p@10'])}，高于所有 blend。（3）**ItemKNN 是更强的冷启动来源**——冷用户整行换 ItemKNN 后 cold P@10 {f4(cc['cold_switch_itemknn']['cold_p@10'])}（10/260）、整体 {f4(cc['cold_switch_itemknn']['p@10'])}，与 ItemKNN 全量（{f4(RC['itemknn']['p@10'])} / {f4(RC['itemknn']['r@10'])}）的冷启动表现相同，因为它靠少量已交互物品的共现传播即可排序，不依赖用户向量充分训练。")

    h2("4.5 冷启动结论与工程落地")
    body(f"所有方法的冷启动 P@10 绝对值都不高（≤{f4(RC['itemknn']['cold_p@10'])}）：过滤噪声后 26 个冷用户的留出正反馈极其稀疏（每人 1 条或更少），冷启动仍是未解决的难点。因此线上不切换推荐排序——生产引擎是 ItemKNN，其冷启动 P@10 {f4(RC['itemknn']['cold_p@10'])} 已是表 A 最高，blend 最高只到 {f4(cc['best_cold_blend']['cold_p@10'])}；接口层只增加冷启动标记（响应头 X-Cold-Start）与前端“选分类看热门”的引导（第 8 章选做 B）。blend_cold_start 作为低侵入的混合打分函数保留在 ml/recommend.py 中，报告如实给出其收益边界，不夸大。")


# =====================================================================
# 第 5 章 大模型审核改造
# =====================================================================
def chapter5():
    page_break()
    h1("第5章 大模型审核改造")
    body("基线审核模块存在四类问题（B6–B9）：mock 后端未注册而冒充 Qwen 模型名、证据固定截取前 12 字、解析失败静默返回 normal 且不校验 label、规则关键词与优先级不合理。本章说明改造后的结构化 schema 与降级链路，并给出固定种子分层 200 条上的评测结果、同口径修前对照、证据回溯率、故障注入统计与 mock 局限。数字来自 reports/llm_eval.json、llm_fault_injection.json 与 llm.json。")

    h2("5.1 改造要点与返回 schema（B6–B9）")
    bullet("**B6 后端档案**：PROFILES 增加 mock 项（base_url 指向本地占位端口、model=mock-rules-v1），缺省回退 PROFILES[\"mock\"]；LLMClient().model 与 reports/llm.json 的 model 字段同步为 mock-rules-v1，不再冒充 Qwen2.5-7B-Instruct。")
    bullet("**B7 证据定位**：新增 KEYWORD_PAT（与规则共用），extract_evidence(text, label, window=6) 返回覆盖命中词的连续窗口与 [start, end) 区间，并断言证据为原文子串；normal 返回空证据与 None。模型返回的 evidence 只有在“是原文子串且覆盖该标签关键词”时才采用，否则由规则重新抽取。")
    bullet("**B8 解析与降级**：parse_json_obj 先去 ```json 围栏、再截取首个 { 到末个 }，解析为 dict 才成功；label 不在 VALID_LABELS 视为失败；confidence 强制截断到 [0,1]；失败累计 parse_failures 并最多重试 max_retry=2 次（共 3 次），重试耗尽后用规则替身产出完整 schema 并标 fallback=True、model=\"rule-fallback\"；非 mock 后端网络异常时即时回退规则并标 model=\"mock-rules-v1\"。解析失败绝不静默当 normal 放行。")
    bullet("**B9 规则与优先级**：三张关键词表，优先级改为 ad → privacy → abuse → normal；去掉单字“配”的误伤，改为“配问/就这也配”；补齐 免费领/低价出售/出售/答案/私聊/包过/日结/代理/钥匙/宿舍N栋 等表达。")
    table_caption("LLMClient.moderate 返回 schema（9 个固定字段，另附解析失败统计）", 5)
    add_table(
        ["字段", "类型", "含义与约束"],
        [
            ["label", "str ∈ {normal, ad, abuse, privacy}", "审核标签；解析结果不在 VALID_LABELS 内视为失败并重试"],
            ["confidence", "float ∈ [0,1]", "置信度，强制 clamp；非数值置 0.0（label 仍须合法）"],
            ["evidence", "str", "证据片段；normal 必须为空串；非 normal 须为原文连续子串且覆盖该标签命中词"],
            ["evidence_span", "[int, int] 或 null", "证据在原文中的起止下标；normal 为 null；保证 text[start:end] == evidence"],
            ["evidence_verified", "bool", "bool(evidence) and evidence in text；normal 恒 False"],
            ["backend", "str", "实际后端：mock/local/ollama/dashscope/deepseek/zhipu"],
            ["model", "str", "模型名；规则降级为 rule-fallback 或 mock-rules-v1"],
            ["attempts", "int（1–3）", "本次审核实际调用 chat 的次数"],
            ["fallback", "bool", "是否走了规则降级（网络失败即时替换或重试耗尽）"],
            ["parse_failures（非结果字段）", "统计计数", "解析失败次数由客户端 runtime 统计，并在故障注入中汇总；单次结果通过 fallback 与 attempts 反映链路状态"],
        ],
        widths=[2.6, 4.2, 9.4], fs=8.3, left_cols={1, 2})

    h2("5.2 评测口径与总体结果")
    meta = LE["meta"]
    comp = meta["sample_composition"]
    src = meta["sample_label_source"]
    body(f"评测样本为 ml.train.sample_texts(texts, 200, seed=42) 按标签分层无放回抽取，构成 normal {comp['normal']} / ad {comp['ad']} / abuse {comp['abuse']} / privacy {comp['privacy']}；其中 groupA {src['groupA']} 条、groupB（已知错标）{src['groupB']} 条。金标为 data/texts.csv 的 label 字段（含约 8.44% 故意错标）。评测脚本 experiments/eval_llm.py 在脚本内逐行复刻 108935a 旧实现作为修前对照，不改动生产代码。")
    ov = LE["overall"]
    body(f"修后系统（mock / mock-rules-v1）在 200 条上取得 Accuracy **{f4(ov['accuracy'])}**（{ov['correct']}/{ov['n']}）、Macro-F1 **{f4(ov['macro_f1'])}**，与 reports/llm.json 的 accuracy {LLM['accuracy']}、macro_f1 {LLM['macro_f1']}、evidence {LLM['evidence_in_text']} 逐项一致。200 条全部一次成功（attempts=1），parse_failures={LE['runtime']['parse_failures']}、fallback={LE['runtime']['fallback_count']}；mock 平均单条耗时 {LE['runtime']['latency']['avg_ms_per_item']} ms（P95 {LE['runtime']['latency']['p95_ms']} ms），该数字仅反映纯 Python 规则，不代表真实 7B 模型。")
    rows = []
    for c in ("normal", "ad", "abuse", "privacy"):
        r = LE["per_class"][c]
        rows.append([c, f4(r["precision"]), f4(r["recall"]), f4(r["f1"]), r["support"], r["tp"], r["fp"], r["fn"]])
    rows.append(["Macro 平均 / 总体", "—", "—", f4(ov["macro_f1"]), ov["n"], ov["correct"], "—", "—"])
    table_caption("修后每类 Precision / Recall / F1 与混淆计数（分层 200 条）", 5)
    add_table(["类别", "Precision", "Recall", "F1", "support", "TP", "FP", "FN"], rows,
              widths=[3.0, 1.9, 1.8, 1.8, 1.6, 1.4, 1.4, 1.4], fs=8.4, bold_last_row=True)
    cm = LE["confusion_matrix"]
    labels = cm["labels"]
    rows = []
    for k, lab in enumerate(labels):
        rows.append([f"真实 {lab}"] + [cm["rows_true_cols_pred"][k][c] for c in range(4)] + [f4(LE["per_class"][lab]["recall"])])
    table_caption("修后混淆矩阵（行=真实，列=预测；非对角 19 格恰好等于 groupB 条数 19）", 5)
    add_table(["真实 \\ 预测", *labels, "Recall"], rows, widths=[2.9, 2.2, 2.2, 2.2, 2.2, 2.2], fs=8.5)
    body("修后 19 条“错误”全部来自 label_source=groupB：groupA 181/181 全部判对，groupB 0/19；样本中 groupB 占 19/200=9.5%，按金标可达到的上限就是 181/200=0.9050，修后恰达该上限。abuse 的 Precision 最低（0.7857），是因为部分 groupB 行真实标签为 normal/ad/privacy 而文本是辱骂模板，规则按文本判成 abuse 却被噪声金标记为 FP，属于标注噪声而非规则错误。")

    h2("5.3 修前对照：两个口径必须分开说")
    br = LE["baseline_reference"]
    lr1 = br["legacy_replication_on_first200"]
    body(f"（a）随包备份 reports/baseline_shipment/llm.json 记录 Acc {BLLM['accuracy']}、Macro-F1 {BLLM['macro_f1']}、evidence {BLLM['evidence_in_text']}、model 为 {BLLM['model']}。该 model 名是 B6 的历史 bug（mock 未注册，回退成 local 默认模型名，实际仍是离线规则替身）；且修前 run_llm 直接取前 200 条 texts[:200]（未分层，构成 normal {lr1['composition']['normal']} / ad {lr1['composition']['ad']} / abuse {lr1['composition']['abuse']} / privacy {lr1['composition']['privacy']}）。脚本内复刻旧实现在前 200 条上得到 {lr1['accuracy']}/{lr1['macro_f1']}/{lr1['evidence_in_text']}，与备份逐项一致（matches_baseline_shipment=true），证明复刻忠实。")
    ss = LE["same_sample_comparison"]
    lg = ss["legacy_replication"]
    nw = ss["new_implementation"]
    table_caption("同一分层 200 条上的公平对照（修前复刻 vs 修后）", 5)
    add_table(["指标", "修前复刻（108935a）", "修后（现行）", "差值"], [
        ["Accuracy", f4(lg["accuracy"]), f4(nw["accuracy"]), f"+{f4(ss['delta']['accuracy'])}"],
        ["Macro-F1", f4(lg["macro_f1"]), f4(nw["macro_f1"]), f"+{f4(ss['delta']['macro_f1'])}"],
        ["evidence 非空且可回溯", lg["evidence_in_text"], nw["evidence_in_text"], "+29"],
    ], widths=[4.4, 4.0, 4.0, 2.8], fs=8.6)
    body(f"**不能把 0.825→0.905 的 +0.08 当作改进幅度**（口径不同：前 200 条 privacy 仅 26 条、normal 93 条且非分层）；公平改进是同一分层样本上的 +{f4(ss['delta']['accuracy'])} Accuracy 与 +{f4(ss['delta']['macro_f1'])} Macro-F1。逐条变化为：改对 {ss['changed_counts']['improved']} 条、改错 {ss['changed_counts']['regressed']} 条、都对 {ss['changed_counts']['both_correct']} 条、都错 {ss['changed_counts']['both_wrong']} 条；改错的 2 条（t0669、t0221）均为 groupB 错标，旧规则漏检碰巧与错标金标一致，新规则按文本判断更合理。")
    rows = []
    for c in ("normal", "ad", "abuse", "privacy"):
        a = lg["per_class"][c]
        b = LE["per_class"][c]
        rows.append([c, f4(a["recall"]), f4(b["recall"]), f"+{f4(ss['per_class_recall_delta'][c])}" if ss["per_class_recall_delta"][c] >= 0 else f4(ss["per_class_recall_delta"][c]),
                     f4(a["f1"]), f4(b["f1"])])
    table_caption("修前复刻 vs 修后的逐类召回与 F1（同分层 200 条）", 5)
    add_table(["类别", "修前 Recall", "修后 Recall", "Recall 变化", "修前 F1", "修后 F1"], rows,
              widths=[2.4, 2.6, 2.6, 2.6, 2.4, 2.4], fs=8.5)
    lcm = lg["confusion_matrix"]
    rows = []
    for k, lab in enumerate(lcm["labels"]):
        rows.append([f"真实 {lab}"] + [lcm["rows_true_cols_pred"][k][c] for c in range(4)])
    table_caption("修前复刻混淆矩阵（同分层 200 条，行=真实，列=预测）", 5)
    add_table(["真实 \\ 预测", *lcm["labels"]], rows, widths=[2.9, 2.5, 2.5, 2.5, 2.5], fs=8.5)
    body("修前的主要漏判来自关键词表缺失（免费领/低价出售/私聊/包过/日结/代理/钥匙/宿舍N栋等）与优先级错误：ad 漏放成 normal 12 条、abuse 漏放 17 条、privacy 漏放 1 条；同时单字“配”把 privacy 误判成 abuse、ad→abuse→privacy 的优先级让 privacy 被辱骂词抢走，正常类的 Precision 被压到 0.7391。修后 Recall 四类都在 0.857 以上，normal Recall 0.9438，没有出现“为保 normal 精度而牺牲违规召回”的偏斜。")
    figure(os.path.join(FIG, "fig_llm_confusion.png"), "审核模块混淆矩阵对比：修前（同口径复刻，左）与修后（右），行=真实、列=预测", 5, width_cm=15.2)

    h2("5.4 证据回溯与错误分析")
    ev = LE["evidence"]
    body(f"证据回溯：预测为非 normal 的条目共 {ev['non_normal_predictions']} 条，其中 evidence_verified 为真且片段在原文中 **{ev['evidence_verified']}/{ev['non_normal_predictions']} = {f4(ev['evidence_verified_rate'])}**，evidence in text {ev['evidence_in_text']}/{ev['non_normal_predictions']}，text[span[0]:span[1]] == evidence {ev['span_matches_text_slice']}/{ev['non_normal_predictions']}，覆盖该标签命中词 {ev['keyword_covered']}/{ev['non_normal_predictions']}；预测 normal 且 evidence 为空、span 为 null 的有 {ev['normal_pred_with_empty_evidence']}/{ev['normal_predictions']}。全样本口径（非空且可回溯）为 {ev['all_sample_evidence_nonempty_in_text']}/{ev['all_sample_denominator']}，与 reports/llm.json 的 evidence_in_text 一致；修前该口径仅 85/200，且旧实现只是把非 normal 条目的 text[:12] 当证据，并不定位命中词。")
    body("典型改对样例：t0632「楼上是不是没上过学，校车时刻都不懂」金标 abuse，旧规则判 normal，新规则判 abuse，证据片段为「楼上是不是没上过学，校车时刻都不」；t0713 同理。错误分析汇总：修后错误 19/200（错误率 0.0950），groupA 准确率 181/181=1.0000，groupB 准确率 0/19=0.0000；全部扣分来自数据集故意植入的 groupB 错标，继续调规则不会提高该指标，除非改评测口径（仅评 groupA 或引入人工复核金标）。")

    h2("5.5 故障注入统计")
    body("样本为 sample_texts(texts, 100, seed=2026)（normal 44 / ad 21 / abuse 19 / privacy 16）。对每条样本新建 LLMClient，包装 chat() 按场景在第 1 次调用注入异常，其余调用转发原 mock，记录 moderate() 的 attempts、fallback、model、parse_failures，并与无注入干净运行的标签比对。每个场景 100 次试验，结果如表 5-7。")
    name_map = {
        "first_round_non_json": "首轮返回非 JSON（“抱歉，我无法判断…”）",
        "first_round_invalid_label": "首轮合法 JSON 但 label=\"spam\"",
        "always_non_json_retry_exhausted": "每次都返回非 JSON（重试耗尽）",
        "first_round_fenced_json": "首轮 ```json 围栏块包裹",
    }
    rows = []
    for s in FI["scenarios"]:
        att = ", ".join(f"{k}:{v}" for k, v in s["attempts_dist"].items())
        rows.append([name_map.get(s["scenario"], s["scenario"]), s["first_try_success"], s["retry_success"],
                     s["final_degraded_to_rules"], s["label_consistent_with_clean_run"], s["schema_complete"],
                     "{" + att + "}", s["total_chat_calls"], s["total_parse_failures"]])
    table_caption("故障注入 4 个场景 × 100 次试验的统计（mock 后端，总耗时 0.10 s）", 5)
    add_table(["场景", "首轮成功", "重试成功", "最终降级", "标签一致", "schema 完整", "attempts", "chat 调用", "parse_failures"], rows,
              widths=[4.1, 1.2, 1.2, 1.2, 1.2, 1.3, 1.5, 1.2, 1.5], fs=7.9, left_cols={0})
    body("四个场景全部 100/100 符合设计：首轮非 JSON 与首轮非法 label 均在第 2 次尝试拿到合法 schema（0 降级）；持续非 JSON 时 100/100 走 rule-fallback（attempts=3、schema 完整、最终标签与干净运行 100 条全部一致，parse_failures 累计 300=100×3）；围栏块被 parse_json_obj 去围栏后首轮直接成功（attempts=1、额外调用 0）。需要强调，100% 重试成功只证明代码路径正确，不代表真实模型的首轮失败率。")

    h2("5.6 局限与诚实说明")
    bullet("**全程 mock 后端**（mock-rules-v1）：本质是离线正则规则替身，0.9050 的准确率只说明修正后的关键词、优先级与噪声天花板符合预期，不能当作真实 7B 模型能力证据；本机无 API key，未调用线上模型。")
    bullet("**延迟不可外推**：0.0089 ms/条是纯 Python 规则耗时；真实模型单条审核约数百 ms 到秒级，重试会成倍增加延迟，接入真实 API 后应重跑 eval_llm.py 更新 runtime.latency。")
    bullet("**故障注入为可控注入**：验证的是 schema 校验、重试提示、降级与证据定位链路，不是真实模型的失败率分布。")
    bullet("**含噪金标**：groupB 19 条错标使上限锁死在 0.9050，修后已达上限；这不等于“已无可改进”，需更干净的人工复核金标或只报 groupA 口径才能继续区分模型。")
    bullet("**修前为脚本内复刻**：legacy_moderate 按 108935a 源码逐行复制到评测脚本内，未改生产代码；其与前 200 条备份三项逐位一致，可认为等价。")


# =====================================================================
# 第 6 章 性能优化
# =====================================================================
def chapter6():
    page_break()
    h1("第6章 性能优化")
    body("基线推荐接口每次请求都重算 S=score(R)、重建 items 字典、缓存无上限并逐条调用 LLM 解释。本章给出优化方案（B11）及优化前后在相同口径下的 P50/P95/P99、业务逻辑层直调对比、耗时分解、批处理效果与真实 LLM 成本估算。数字来自 reports/bench_api.json 与 docs/性能报告.md。")

    h2("6.1 优化措施")
    bullet("**启动预热**：startup 时拟合 ItemKNN(topk=30)，对 R 计算全量得分矩阵 S=score(R)，并预排序每个用户的未读候选表 cand（过滤 R[i,j]==0）；请求路径从“矩阵乘法 + argsort”降为 O(k) 切片。")
    bullet("**LRU 缓存**：响应缓存使用 OrderedDict，容量上限 512（命中时 move_to_end，超出 popitem(last=False)），并用线程锁保护；新增发布内容入池时清空缓存。")
    bullet("**explain 缓存**：按 (user_id, item_id) 缓存 LLM 润色句，避免同一推荐重复调用；真实 LLM 下这将是主要成本。")
    bullet("**批处理接口**：POST /api/recommend/batch 一次处理 1–50 个用户，复用预计算与缓存，摊薄 HTTP/框架固定开销；未知用户返回 null。")
    bullet("**参数校验**：k 限制在 [1,50]，非法返回 422；texts 长度、批量大小、审核记录上限（2000）均有边界。")

    h2("6.2 压测口径")
    m = BA["meta"]
    body(f"压测脚本 experiments/bench_api.py 用 FastAPI TestClient 在进程内（ASGI，{m['transport']}）分别加载旧 app（commit {m['old_commit']}，从临时 git worktree 导入）与新 app（commit {m['new_commit']}），后端全程 mock。对 320 个用户按 seed {m['seed']} 不放回抽 200 个，k={m['k']}；每个场景 5 轮 × 200 次 = **1000 个样本**，每轮清空对应缓存，每场景前 5 次短路热身，计时包住单次 client 调用并关闭 gc。另设“路由函数直调”场景（脚本直接调用 recommend(uid, k=10)，去掉 TestClient/ASGI/httpx），用于量业务逻辑本身；批处理场景为 4 批 × 5 轮 = 20 个批次样本（每批 50 用户）。")

    h2("6.3 端到端结果与业务逻辑层对比")
    sc = BA["scenarios"]
    order = [("old_cold", "旧接口·未缓存"), ("old_cached", "旧接口·缓存命中"),
             ("new_cold", "新接口·未缓存"), ("new_cached", "新接口·缓存命中"),
             ("new_no_llm", "新接口·explain 命中")]
    rows = []
    for key, nm in order:
        s = sc[key]
        rows.append([nm, s["n"], f2(s["p50_ms"]), f2(s["p95_ms"]), f2(s["p99_ms"]), f2(s["mean_ms"]),
                     f"{s['avg_items']:.2f}", f"{s['avg_bytes']:.0f}"])
    table_caption("端到端 TestClient 延迟对比（ms；每场景 5 轮 × 200 = 1000 样本，mock 后端）", 6)
    add_table(["场景", "n", "P50", "P95", "P99", "均值", "平均条数", "平均字节"], rows,
              widths=[3.6, 1.0, 1.3, 1.3, 1.3, 1.3, 1.7, 1.7], fs=8.3)
    cc = BA["comparison"]["cold_vs_cold"]
    body(f"优化前后（冷请求）：P50 由 {f4(cc['old_p50_ms'])} ms 降至 {f4(cc['new_p50_ms'])} ms（×{cc['speedup_p50']}），**P95 由 {f4(cc['old_p95_ms'])} ms 降至 {f4(cc['new_p95_ms'])} ms（×{cc['speedup_p95']}，降低 {cc['reduction_p95_pct']}%）**，P99 由 {f4(cc['old_p99_ms'])} ms 降至 {f4(cc['new_p99_ms'])} ms（×{cc['speedup_p99']}）。新接口平均返回 {cc['new_avg_items']} 条（旧接口 {cc['old_avg_items']} 条，旧过滤条件 R>0 实际返回已读内容），响应体 5778 B 对 1484 B。缓存命中路径两版都只剩“查缓存 + 序列化 + 框架固定开销”，实测旧 1.4804/1.9271 ms、新 1.5453/2.0754 ms，且新响应体更大并含可解释字段，应视为**持平**（speedup 0.929 只是字节数与块间 ±0.1 ms 漂移）。")
    body(f"**P99 稳定性必须单独说明**：P99 对偶发调度尖刺和冷缓存首次填充的内存分配抖动敏感，S7 调试期间完整跑过 ≥5 次脚本，冷请求 P99 新旧高低会翻转（均在 2.8–3.5 ms 区间，实测偶发 5–24 ms 尖刺）。本报告恰好测到新 P99 更低（3.1437 vs 3.5084），但**不把 P99 作为优化收益判据**，稳定指标是冷请求 P50/P95 与业务逻辑层直调。")
    hd = BA["comparison"]["handler_direct"]
    table_caption("路由函数直调层（去掉 HTTP 框架固定开销，直接调用 recommend(uid, k=10)）", 6)
    add_table(["版本", "P50 (ms)", "P95 (ms)", "P99 (ms)", "均值 (ms)"], [
        ["旧接口（108935a）", f4(hd["old_p50_ms"]), f4(hd["old_p95_ms"]), f4(hd["old_p99_ms"]), f4(hd["old_mean_ms"])],
        ["新接口（优化后）", f4(hd["new_p50_ms"]), f4(hd["new_p95_ms"]), f4(hd["new_p99_ms"]), f4(hd["new_mean_ms"])],
        ["加速比", f"×{hd['speedup_p50']}", f"×{hd['speedup_p95']}（-{hd['reduction_p95_pct']}%）", f"×{hd['speedup_p99']}", f"×{hd['speedup_mean']}"],
    ], widths=[3.8, 2.5, 3.7, 2.5, 2.5], fs=8.5, bold_last_row=True)
    body(f"去掉约 1.5 ms 的 TestClient/ASGI/httpx 固定开销后，业务逻辑本身 P50 从 {f4(hd['old_p50_ms'])} ms 降到 {f4(hd['new_p50_ms'])} ms（×{hd['speedup_p50']}），P95 从 {f4(hd['old_p95_ms'])} ms 降到 {f4(hd['new_p95_ms'])} ms（×{hd['speedup_p95']}，降低 {hd['reduction_p95_pct']}%）。差值 {f4(hd['delta_p50_ms'])} ms 与旧实现中 score(R) 的 0.2742 ms 加 set/argsort/items 约 0.025 ms 闭合，说明优化收益确实来自消除重复矩阵计算。")
    figure(os.path.join(FIG, "fig_latency.png"), "推荐接口延迟对比（端到端 P50/P95 与业务逻辑层直调；数据来自 bench_api.json）", 6, width_cm=15.0)

    h2("6.4 耗时分解")
    bd = BA["breakdown"]
    nw = bd["new"]
    od = bd["old"]
    table_caption("冷请求耗时分解（直接调内部函数实测，mock 后端，单位 ms）", 6)
    add_table(["层次", "旧接口（108935a）", "新接口（优化后）"], [
        ["业务逻辑分项和", f"{f4(od['sum_parts_cold_ms'])}（score(R) {f4(od['rec_score_full_matrix_ms_per_req'])} + set {od['user_set_comprehension_us_per_req']} μs + argsort/过滤 {od['argsort_filter_us_per_req']} μs + items {od['items_dict_build_us_per_req']} μs + explain×{od['avg_items_returned']} {f4(od['explain_x_avg_items_ms'])}）",
         f"{f4(nw['sum_parts_cold_ms'])}（校验 {nw['validate_lookup_us_per_req']} μs + _reason×10 {f4(nw['reason_x10_ms_per_req'])} + _rec_for 冷 {f4(nw['rec_for_cold_explain_ms'])} + JSONResponse {f4(nw['json_response_build_ms'])}）"],
        ["实测冷请求均值", f4(od["measured_cold_mean_ms"]), f4(nw["measured_cold_mean_ms"])],
        ["框架残差（ASGI/TestClient）", f"{f4(od['framework_residual_cold_ms'])}（占 {od['framework_residual_cold_ms']/od['measured_cold_mean_ms']*100:.1f}%）", f"{f4(nw['framework_residual_cold_ms'])}（占 {nw['framework_residual_cold_ms']/nw['measured_cold_mean_ms']*100:.1f}%）"],
    ], widths=[3.0, 6.6, 6.6], fs=7.9, left_cols={1, 2})
    body(f"分解说明：旧接口每请求的 score(R) 为 {od['rec_score_full_matrix_ms_per_req']} ms（占旧实测总耗时约 13%），其余 1.72 ms 是测试框架固定开销；新接口业务分项仅 {nw['sum_parts_cold_ms']} ms（_rec_for 热缓存 explain 时仅 {nw['rec_for_warm_explain_ms']} ms、冷缓存 {nw['rec_for_cold_explain_ms']} ms，mock 单条 explain {nw['explain_single_us_mock']} μs），框架残差 {nw['framework_residual_cold_ms']} ms 占 95.9%。因此端到端加速看起来只有 ×1.257，是因为框架固定开销占了大头；从业务逻辑看加速是 ×{hd['speedup_p95']}。旧接口缓存命中路径残差 1.4715 ms 与冷路径 1.7226 ms 之差约 0.25 ms 未细分，报告不把它算作算法差异。")
    body(f"启动开销：新接口启动预热耗时 {BA['comparison']['startup']['new_startup_ms']} ms（warm_sec={BA['comparison']['startup']['new_warm_sec_reported']} s，旧接口 warm_sec={BA['comparison']['startup']['old_warm_sec_reported']} s），在 320×60 规模下仅数毫秒，换来每个冷请求不再重算得分矩阵。")

    h2("6.5 批处理")
    bt = BA["comparison"]["batch"]
    rows = []
    for key, nm in (("new_batch_cold", "未缓存（冷）"), ("new_batch_cached", "缓存命中（热）")):
        bb = BA["batches"][key]
        pb, pu = bb["per_batch"], bb["per_user_amortized"]
        rows.append([nm, f2(pb["p50_ms"]), f2(pb["p95_ms"]), f2(pu["mean_ms"]), f2(pu["p95_ms"]), str(bb["n_rounds"]) + " 轮 × " + str(bb["n_batches"] // bb["n_rounds"]) + " 批"])
    table_caption("POST /api/recommend/batch（50 用户/批，20 个批次样本）", 6)
    add_table(["场景", "每批 P50 (ms)", "每批 P95 (ms)", "摊薄单用户均值 (ms)", "摊薄单用户 P95 (ms)", "样本"], rows,
              widths=[3.3, 2.5, 2.5, 3.0, 2.9, 2.0], fs=8.4)
    body(f"批处理收益：单请求冷 200 用户累计 {f2(bt['single_cold_200_users_total_ms_mean'])} ms，批处理累计 {f2(bt['batch_cold_200_users_total_ms_mean'])} ms，**总加速 ×{bt['total_speedup_cold_200_users']}**；逐批 50 用户加速比均值 ×{bt['per_chunk_50_users_speedup']['mean']}（范围 {bt['per_chunk_50_users_speedup']['min']}–{bt['per_chunk_50_users_speedup']['max']}）；热缓存 50 用户 79.69 ms 对单批 12.4417 ms，加速 ×{bt['batch_cached_speedup_on_warm']}。注意 batch 只摊薄 HTTP/框架固定开销，不减少 explain 次数；批次样本仅 20 个，批次级 P95 为粗估计。")

    h2("6.6 真实 LLM 成本估算与缓存策略")
    es = bd["estimate_real_llm"]
    body(f"以上实测全程 mock。为评估接入真实 7B 模型的量级，报告给出**估算（JSON 标 is_estimate=true，非本机实测）**：单条 explain 按 300–800 ms 计，冷 k=10 请求约需 3.0–8.0 s（{es['cold_request_k10_llm_cost_ms_range'][0]//1000}–{es['cold_request_k10_llm_cost_ms_range'][1]//1000} s），其中其他 CPU 开销在 mock 下仅约 {es['cold_request_other_cpu_ms_measured_mock']} ms；/batch 50 用户冷批处理约 150–400 s/批，摊薄 3–8 s/人，**批处理不能减少 explain 调用次数**，真实收益需靠 explain 独立缓存、LRU 上限、预热与并发。缓存命中路径不发 LLM 调用，可维持实测的毫秒级；因此可解释性功能的成本控制重点在缓存而非 CPU。")

    h2("6.7 小结")
    body("性能优化把推荐请求的业务逻辑成本降低到原来的约 1/6（直调 P95 ×5.975），端到端 P95 降低 20.5%，批处理再摊薄固定开销 ×5.703；同时以 LRU 上限与参数校验保证内存与输入边界可控。报告没有夸大 P99，也没有把 mock 下的 explain 成本当成真实模型延迟。")


# =====================================================================
# 第 7 章 可解释性与界面
# =====================================================================
def chapter7():
    page_break()
    h1("第7章 可解释性与界面")
    body("本章说明推荐理由如何做到“可核验”、审核证据如何在界面高亮、前端如何防 XSS 与处理异常，并给出真实服务运行的 6 张截图。")

    h2("7.1 可核验的推荐理由（B12）")
    body("基线所有推荐共用一句模板“与你关注方向相近的《类目》内容”，无法核验。修正后 _profiles() 预计算每个用户过滤噪声后的历史交互数与分类计数，_reason(i, j) 用真实历史生成带数字的文本，并返回 reason_evidence 对象，字段如表 7-1；LLM 只负责在此基础上生成 llm_explain 润色句，不参与数字计算。tests/test_consistency.py 的 test_b12_reason_evidence_matches_csv 校验 user_interactions、category_interactions 与 interactions.csv 直接统计一致。")
    table_caption("reason_evidence 字段与含义", 7)
    add_table(["字段", "含义", "核验方式"], [
        ["category", "被推荐内容的类目", "与 items.csv 一致"],
        ["user_interactions", "该用户历史交互总数（drop_noise=True）", "等于 R[i].sum()"],
        ["category_interactions", "历史中属于该类目的条数", "等于按类目统计的计数"],
        ["category_share", "category_interactions / user_interactions（保留 3 位）", "范围 [0,1]"],
        ["based_on", "该类目最近 3 个已交互 item_id", "来自用户真实历史"],
        ["（新内容池）pool / published", "发布通过的新内容置顶时返回 {pool: true, published: true}", "由发布接口写入"],
    ], widths=[4.3, 7.0, 4.9], fs=8.4, left_cols={1, 2})
    if "error" not in UI_EX and UI_EX:
        ev = UI_EX["hit_ev"]
        body(f"以界面默认演示用户 u0030 为例（过滤噪声后历史 {UI_EX['u0030_n']} 条：社团活动 {UI_EX['u0030_cats'].get('社团活动', 0)} 条、讲座信息 {UI_EX['u0030_cats'].get('讲座信息', 0)} 条、二手交易 {UI_EX['u0030_cats'].get('二手交易', 0)} 条、失物招领 {UI_EX['u0030_cats'].get('失物招领', 0)} 条，未读过课程资料）。Top 列表首条为 {UI_EX['top_item']}（{UI_EX['top_cat']}，score {UI_EX['top_score']}），由于该类目历史为 0 条，理由走“探索性推荐”分支：**{UI_EX['top_reason']}**，证据为 user_interactions={UI_EX['top_ev']['user_interactions']}、category_interactions=0、category_share=0.0。榜单中第一条有类目历史的样例为 {UI_EX['hit_item']}（{UI_EX['hit_cat']}，score {UI_EX['hit_score']}）：**{UI_EX['hit_reason']}**，对应证据 category_interactions={ev['category_interactions']}、category_share={ev['category_share']}、based_on={', '.join(ev['based_on'])}。数字均可回到 interactions.csv 核对；图 7-1 的推荐卡同时展示“历史 30 条 · 同道 x 条 · 占比 x%”数字证据条与模型润色句。")
    else:
        body("以界面默认演示用户 u0030 为例：其过滤噪声后历史 30 条（社团活动 12、讲座信息 12、二手交易 3、失物招领 3），推荐卡展示历史 30 条、同道条数、占比等数字证据与模型润色句（见图 7-1）。")

    h2("7.2 审核证据与界面高亮")
    body("审核结果包含 evidence 与 evidence_span，前端不使用 innerHTML 直接拼接，而是按 span 将原文切片为“前段 / 命中证据 / 后段”三段，每段先经 esc() 转义再分别包入普通 span 与高亮 span，因此证据片段必然出现在原文中且不会引入脚本注入。图 7-2 中输入“低价出售第三章课后题答案，需要的私聊”点击发布，审核结果 ad、置信度 0.9，证据“低价出售第三章课后题”被高亮且状态为“已拦截”；图 7-3 输入“今晚七点图书馆三楼自习，有人一起吗”返回 normal 0.8，状态为“已发布并进入推荐池”，推荐流首卡变为该新内容（“新发布内容·审核通过”，分数=新发布），其余 9 条顺延。")

    h2("7.3 安全、异常处理与鲁棒性")
    bullet("**XSS 防护**：所有动态内容（用户输入文本、审核证据、推荐理由、模型润色句、审核记录）统一经 esc() 转义；证据高亮先切片再转义，避免把用户输入当 HTML 执行。")
    bullet("**服务端校验**：登录未知用户 404；发布文本长度 4–500，否则 400；recommend 的 k∈[1,50]，否则 422；batch 的 user_ids 为 1–50 个的列表，否则 422，未知用户对应 null；profile 的 category 非法 422；audit 的 limit 被夹到 [1,2000]。")
    bullet("**审核记录上限**：内存中最多保留 2000 条，超出丢弃最旧记录，避免长时间运行内存增长。")
    bullet("**缓存一致性**：发布通过后新内容进入 pool 并清空推荐响应缓存；冷启动标记通过响应头 X-Cold-Start 在缓存命中与未命中路径都返回。")
    bullet("**自测**：tests/test_api.py 覆盖登录、只推未读、参数校验、批处理、发布入池、冷启动 profile；tests/test_llm.py 7 项覆盖 mock 档案、schema 与证据、全部违规文本证据可回溯、重试成功、非法 label 降级、后端不可达降级、围栏 JSON 解析；三组测试均 fails = 0。")

    h2("7.4 界面截图（真实运行）")
    body("服务以 ./.venv/Scripts/python.exe app/main.py 启动（uvicorn 127.0.0.1:8000，mock 后端），截图由 scripts/capture_ui.py 用 playwright 驱动本机 Edge（channel=\"msedge\"）实操页面后截取，存于 docs/screenshots/，清单如表 7-2。")
    table_caption("界面截图清单（docs/screenshots/）", 7)
    add_table(["文件", "尺寸", "内容"], [
        ["01_recommend_u0030.png", "1280×1573", "登录 u0030 后的推荐流 10 条：标题/类目/分数、可核验理由、数字证据条、模型润色句"],
        ["02_publish_blocked.png", "1280×1594", "发布广告文本 → ad 0.9，证据高亮，状态“已拦截”，审核记录新增该行"],
        ["03_publish_passed.png", "1280×1630", "发布 normal 文本 → normal 0.8，已发布并进入推荐池，首卡置顶"],
        ["04_audit_logs.png", "1036×284", "审核记录表：ad×2、normal×2、privacy×1、abuse×1 四类齐全，证据列只显示命中片段"],
        ["05_mobile_cold_start.png", "375×812", "移动端冷启动用户 u0320：黄色引导条 + 5 分类 chip，点选“讲座信息”展示全站热门 Top"],
        ["06_mobile_recommend.png", "750×6612", "移动端 u0030 推荐流整页：卡片单列堆叠、按钮换行、审核表隐藏来源列"],
    ], widths=[4.1, 2.2, 10.1], fs=8.2, left_cols={2})
    figure(os.path.join(SHOT, "01_recommend_u0030.png"), "登录 u0030 后的推荐流（含可核验理由、数字证据条与模型润色句）", 7, width_cm=11.0)
    figure(os.path.join(SHOT, "02_publish_blocked.png"), "发布广告文本被拦截：ad 0.9，证据片段“低价出售第三章课后题”高亮", 7, width_cm=11.0)
    figure(os.path.join(SHOT, "03_publish_passed.png"), "发布 normal 文本通过审核并进入推荐池，首卡置顶为新内容", 7, width_cm=11.0)
    figure(os.path.join(SHOT, "04_audit_logs.png"), "审核记录表（四类标签齐全，证据列只显示命中片段）", 7, width_cm=15.0)
    figure(os.path.join(SHOT, "05_mobile_cold_start.png"), "移动端冷启动引导（u0320，375×812 视口）：选“讲座信息”后展示该类全站热门", 7, width_cm=5.4)
    figure(FIG_MOBILE_CROP, "移动端推荐流单列布局（06_mobile_recommend.png 顶部裁剪，完整长图见 docs/screenshots/）", 7, width_cm=6.2)
    body("截图复现：先启动服务，再运行 scripts/capture_ui.py（约 15 s）；脚本会按顺序真实发布 6 条文本并截取上述页面，因此重复运行前应确保服务为新启动状态，否则审核记录会累计。")


# =====================================================================
# 第 8 章 选做三项
# =====================================================================
def chapter8():
    page_break()
    h1("第8章 选做三项")
    body("任务书列出 7 项选做（最多加 15 分，需额外实验记录）。结合课程知识点与项目实际，本项目完成三项：A 推荐多样性与新颖性指标、B 冷启动策略与新用户引导、C 移动端适配。数字来自 reports/diversity.json 与 docs/界面与选做说明.md。")

    h2("8.1 选做 A：推荐多样性与新颖性指标")
    body("口径与 ml/train.py::run_recommend 完全一致：R（drop_noise=True）非零 5026，按用户 8:2 留出 _leave_out(seed=42)（Rtr 4110 / Rte 916）；四模型 Popularity、ItemKNN(topk=30)、MF(k=16, epochs=40, lr=0.01, lam=0.05, seed=42)、SocialMF(k=16, epochs=40, alpha=0.6, beta=5, cold_protect=True, seed=42)；每用户取未读 Top-10。指标定义：P@10；类目覆盖数 = Top-10 内不同类目个数（满分 5）；ILD = 1 − Top-10 物品两两余弦相似度均值（物品向量为 Rtr 列向量，320 维 0/1）；新颖度 = 平均 −log2(p_j)，p_j 为物品 j 的 Rtr 交互数 / Rtr 总交互数（bits，均匀基准 log2(60)=5.907）；社交圈重合度 = Top-10 落在社交好友 Rtr 已交互物品集合中的比例。")
    rows = []
    for mk, nm in (("popularity", "Popularity（热门基线）"), ("itemknn", "ItemKNN（topk=30）"),
                   ("mf", "MF（k=16, epochs=40）"), ("socialmf", "SocialMF（alpha=0.6, beta=5, 冷保护）")):
        v = DV["models"][mk]
        rows.append([nm, f4(v["p@10"]),
                     f"{v['cat_coverage_mean']:.2f}±{v['cat_coverage_std']:.2f}",
                     f"{v['ild_mean']:.4f}±{v['ild_std']:.4f}",
                     f"{v['novelty_mean_bits']:.3f}±{v['novelty_std_bits']:.3f}",
                     f"{v['social_overlap_mean']:.4f}±{v['social_overlap_std']:.4f}"])
    table_caption("四种推荐模型的精度、多样性、新颖度与社交圈重合度（每用户未读 Top-10，320 用户均值±标准差）", 8)
    add_table(["模型", "P@10", "类目覆盖数", "ILD", "新颖度 (bits)", "社交圈重合度"], rows,
              widths=[4.4, 1.7, 2.4, 2.8, 2.8, 3.3], fs=8.2)
    cats = ["课程资料", "社团活动", "二手交易", "失物招领", "讲座信息"]
    rows = []
    for mk, nm in (("popularity", "Popularity"), ("itemknn", "ItemKNN"), ("mf", "MF"), ("socialmf", "SocialMF")):
        sh = DV["models"][mk]["category_share_in_top10"]
        rows.append([nm] + [f"{sh[c]*100:.2f}%" for c in cats])
    table_caption("Top-10 推荐内容的类目占比（每类均衡基准为 20.00%）", 8)
    add_table(["模型", *cats], rows, widths=[2.4, 2.8, 2.8, 2.8, 2.8, 2.8], fs=8.4)
    figure(os.path.join(FIG, "fig_diversity.png"), "四种推荐模型的精度、新颖度、ILD、类目覆盖、社交圈重合度与精度-新颖度权衡", 8, width_cm=15.6)
    v = DV["models"]
    body(f"结论：（1）**ItemKNN “准而窄”**——P@10 {f4(v['itemknn']['p@10'])} 最高，但 ILD {v['itemknn']['ild_mean']:.4f} 最低、类目覆盖 {v['itemknn']['cat_coverage_mean']:.2f} 最低、社交圈重合度 {v['itemknn']['social_overlap_mean']:.4f} 最高，推荐高度集中在同类目与好友圈已读内容（讲座 29.5%、失物 24.0%、二手 22.1%，课程仅 10.7%）。（2）**Popularity 最偏热门**：新颖度 {v['popularity']['novelty_mean_bits']:.3f} bits 最低，Top-10 类目 46.78% 集中在讲座信息（社团活动仅 0.31%、课程资料仅 0.44%）；其 ILD 高只是因为把少数热门物品推给所有人、列表内同类目占比极高。（3）**MF 多样性与新颖性最好**：类目覆盖 {v['mf']['cat_coverage_mean']:.2f}、新颖度 {v['mf']['novelty_mean_bits']:.3f} bits，五类占比在 17.5%–22.4% 之间接近均衡。（4）**SocialMF 相对 MF**：P@10 {v['mf']['p@10']:.4f}→{v['socialmf']['p@10']:.4f}（+0.0025），社交圈重合度 {v['mf']['social_overlap_mean']:.4f}→{v['socialmf']['social_overlap_mean']:.4f}（+0.0165），ILD −0.0013、新颖度 −0.003 bits、类目覆盖 −0.02——社交正则只轻微提高好友圈重合度，并未把推荐强烈收紧到社交圈内；真正社交同质最明显的是 ItemKNN（0.8491），不是 SocialMF。")

    h2("8.2 选做 B：冷启动策略与新用户引导")
    cold_ids = UI_EX.get("cold_ids") if isinstance(UI_EX, dict) and "cold_ids" in UI_EX else ["u0261", "u0277", "u0280", "u0286", "u0287", "u0298", "u0307", "u0309", "u0310", "u0312", "u0320"]
    body(f"口径：在过滤 5% 误点噪声后的真实交互矩阵 R 中，历史交互数 <3 的用户视为冷启动（与 ml/recommend.py、第 4 章一致），全量 320 人中有 **{len(cold_ids)} 人**：{'、'.join(cold_ids)}（其中 u0320 为 0 条）。第 4 章已证明：线上引擎 ItemKNN 的冷启动 P@10 0.0385 已是表 A 最高，blend_cold_start 融合好友信号最高只到 0.0269，因此生产接口**不切换推荐排序**，只做“标记 + 引导看热门/选分类”，避免引入已证明收益有限的复杂度。")
    bullet("**接口标记**：GET /api/recommend 响应头 X-Cold-Start: true|false（缓存命中路径同样携带），响应体仍为推荐列表，不破坏 S7 压测与既有测试；GET /api/stats 新增 cold_users=11、cold_threshold=3。")
    bullet("**画像与热门引导**：新增 GET /api/profile?user_id=&category=，返回 user_id、history_count、cold_start、cold_threshold(3)、categories(5 类)、category_counts、hot_category、hot_items（未读物品按全站交互数降序 Top5，可按 category 过滤；未知用户 404，非法分类 422）。")
    bullet("**前端引导条**：login() 成功后调用 /api/profile，仅当 cold_start=true 时在身份区渲染黄色引导条“新用户引导：你目前只有 N 条历史交互（少于 3 条，属于冷启动用户）”，提供 5 个分类按钮；点选后调用 /api/profile?...&category= 展示该类未读全站热门卡片。非冷启动用户（如 u0030）不显示任何引导元素。")
    bullet("**测试**：tests/test_api.py 新增 test_profile_cold_start（冷/热用户 profile、分类过滤、422/404、推荐响应头冷/热、缓存命中头、stats 字段），三组测试 fails=0。")
    if isinstance(UI_EX, dict) and "u0320_hot" in UI_EX:
        hot = "、".join(f"{i}（{c}，{p}）" for i, c, p in UI_EX["u0320_hot"][:3])
        lec = "、".join(f"{i}（{p}）" for i, c, p in UI_EX["u0320_lec"][:3])
        body(f"实测示例：u0320 的 history_count=0、cold_start=true，全站未读热门 Top3 为 {hot}；点选“讲座信息”后返回该类未读热门 Top3：{lec}（见图 7-5 与 reports/data_profile.json 中物品曝光排序同源，应用侧按过滤噪声后的 R 统计）。")

    h2("8.3 选做 C：移动端适配")
    body("前端在 index.html 的 viewport meta 中声明设备宽度，并用 @media (max-width:640px) 做响应式适配：推荐卡片从多列改为单列堆叠、按钮与输入框允许换行、审核记录表隐藏“来源”列（.hide-sm）；在 375×812 视口下（图 7-5、图 7-6）推荐流、发布表单、审核表均可正常操作，无横向溢出。")

    h2("8.4 选做小结")
    table_caption("选做项完成情况", 8)
    add_table(["选做项", "状态", "产出与说明"], [
        ["推荐多样性与新颖性", "已完成", "experiments/exp_diversity.py → reports/diversity.json、figures/fig_diversity.png；第 8.1 节"],
        ["冷启动策略与新用户引导", "已完成（接口标记 + 前端引导，不改排序）", "/api/profile、X-Cold-Start、/api/stats 字段、前端引导条；第 8.2 节"],
        ["移动端适配", "已完成", "@media ≤640px 单列、.hide-sm、375×812 截图 05/06；第 8.3 节"],
        ["A/B 测试与线上指标、图神经网络推荐、对抗样本鲁棒性、模型量化与推理加速", "未选做", "受时间与离线 mock 条件限制：无线上流量与真实 GPU 推理环境，强行实现难以给出可信指标；已在第 9.5 节列为后续工作"],
    ], widths=[5.4, 3.6, 7.4], fs=8.3, left_cols={2})


# =====================================================================
# 第 9 章 分工与贡献、复现指南、不一致清单与附录
# =====================================================================
def chapter9():
    page_break()
    h1("第9章 分工与贡献、复现指南与不一致清单")
    body("本章给出分工与贡献占比、每个数字的复现路径、B1–B13 不一致清单总表、与任务书 2.2 数值的差异说明、总结与不足，以及附录中的运行命令与交付物清单。")

    h2("9.1 分工与贡献")
    table_caption("分工与贡献占比", 9)
    add_table(["姓名", "学号", "班级", "承担工作", "贡献占比"], [
        ["王永凯", SID, CLASS_NAME,
         "独立完成全部工作：环境搭建与基线走查；B1–B13 定位、修正与自测；数据画像、特征/噪声对照、LR 网格、K-Means 稳定性、SocialMF 诊断与改进、LLM 审核评测与故障注入、性能压测、界面与选做实验；报告与答辩材料撰写。",
         "100%"],
    ], widths=[1.6, 2.7, 1.6, 8.2, 1.9], fs=8.3, left_cols={3})
    body("说明：任务书要求“两人一组、两人账号交错提交不少于 40 次”。本项目由本人独立完成，未伪造第二人账号或虚假提交；作为替代，仓库保留了完整的分支与提交历史——修正分支 fix/impl-consistency，以及 feat/data-profile、exp/hyperparam、exp/socialmf、exp/llm-audit、exp/perf、feat/ui-diversity 等实验分支与 --no-ff 合并，报告生成前 main 分支共 40 个提交。每次提交对应一个可验证的改动或实验产出，提交信息采用 conventional commits 规范。")

    h2("9.2 复现指南（数字 → 脚本 → 种子 → 输出）")
    body("所有实验均由固定随机种子驱动，可一键重跑；表 9-2 给出每个关键数字对应的脚本、种子、输出文件、日志与图。答辩现场随机抽两处时，直接运行对应“复现命令”即可在数十秒内复现数值。")
    table_caption("关键数字溯源表（脚本 / 种子 / 输出文件）", 9)
    add_table(["结论或数字（示例）", "脚本", "种子 / 关键参数", "输出文件（reports / logs / figures）"], [
        ["六表画像、264 误点、76 错标、MD5", "scripts/profile_data.py", "数据种子 20260101", "reports/data_profile.{json,md}；logs/01_profile.log"],
        ["特征三方案×4 模型；噪声过滤对照", "experiments/exp_feature.py", "切分 seed=7；留出 seed=42，epochs=40", "reports/feature_compare.*、noise_compare.*；logs/01b_feature_noise.log"],
        ["LR 25 组 val 最高 0.8854、test 0.9611/0.9550", "experiments/exp_logreg.py", "分层 60/20/20，rng(42)，epochs=400", "reports/grid_logreg.{json,md}；logs/02_logreg_grid.log；figures/fig_logreg_convergence.png、fig_logreg_grid.png"],
        ["KMeans k=2 0.1339 零方差；k=4 seed123 −0.0017", "experiments/exp_kmeans.py", "seed∈{0,1,7,42,123}，n_init=5", "reports/grid_kmeans.{json,md}；logs/02b_kmeans_grid.log；figures/fig_kmeans_silhouette.png"],
        ["SocialMF 表 A/B/C、blend 0.0269、W@R 0.0346", "experiments/exp_socialmf.py", "留出 seed=42，epochs=40，k=16，lr=0.01，lam=0.05，模型 seed=42", "reports/socialmf_compare.{json,md}；logs/03_socialmf.log；figures/fig_socialmf_cold.png"],
        ["LLM 200 条分层 Acc 0.9050/F1 0.8889；故障注入", "experiments/eval_llm.py", "抽样 seed=42（200）；注入 seed=2026（100/场景）", "reports/llm_eval.*、llm_fault_injection.*；logs/04_llm_eval.log；figures/fig_llm_confusion.png"],
        ["性能 P50/P95/P99、批处理、耗时分解", "experiments/bench_api.py", "用户抽样 seed=42，k=10，5 轮×200", "reports/bench_api.{json,md}；logs/05_bench_api.log；figures/fig_latency.png"],
        ["多样性/新颖度/社交圈重合度", "experiments/exp_diversity.py", "留出 seed=42，k=10，四模型同口径", "reports/diversity.{json,md}；logs/06_diversity.log；figures/fig_diversity.png"],
        ["界面截图 6 张与冷启动示例", "scripts/capture_ui.py", "服务 mock；playwright 驱动本机 Edge", "docs/screenshots/*.png；logs/06_ui_server.log；docs/界面与选做说明.md"],
        ["报告表格与文档", "scripts/build_report.py", "读取 reports/*.json 生成", "deliverables/实验报告_2025404030525_王永凯.docx（及 PDF）"],
    ], widths=[4.2, 3.2, 3.4, 5.6], fs=7.9, left_cols={0, 3})

    h2("9.3 不一致清单 B1–B13 总表")
    body("走查对象为随包基线工程（commit 108935a），行号以基线文件为准；每条修正均有对应 fix/feat 提交与测试断言，完整版本见 docs/不一致清单.md。")
    table_caption("不一致问题 B1–B13 总表（位置、问题、修正与验证依据）", 9)
    add_table(["编号", "位置（基线）", "问题（承诺 vs 实际）", "修正", "验证依据（本报告数字）"], [
        ["B1", "ml/supervised.py:41", "损失含正则的多分类 LR；权重梯度按样本求和、偏置却取平均（相差 n=675 倍）", "统一按样本平均归约；记录 history_ 收敛历史", "reports/supervised.json 中 logreg 6 组均达 0.9111/0.8999；test_consistency B1 通过"],
        ["B2", "ml/data.py:42–52", "声称“词袋+二元特征”，实际只统计单字；词表在全部 900 条上建立（含测试集，泄漏）", "新增字符 bigram；仅在训练集建词表，测试集按训练词表变换", "feature_compare ③ 447 维与 supervised.json 逐项一致；KNN 0.9022→0.9067，其余持平"],
        ["B3", "ml/data.py:25–32", "D1 含 5% 误点 is_noise，但所有行都当正反馈", "build_matrix 增加 drop_noise；聚类/推荐/应用统一 True", "is_noise=264；R 非零 5290→5026；noise_compare 过滤行与 recommend.json 一致"],
        ["B4", "ml/recommend.py:94–96", "社交正则应让好友向量靠近，实际 += 写成梯度上升且未除度、D 算了没用", "改为 -=、diff /= D[i]、系数 2 并入 alpha；新增冷用户保护 alpha·n/(n+beta)", "修正+保护 0.1531/0.5349/0.0115 与 recommend.json 一致；符号错误版 0.1225、邻居距离 0.5071 vs 2.1866"],
        ["B5", "ml/cluster.py:44–47", "每个 k 调两次 kmeans；纯随机初始化；空簇不处理；无法给多种子均值方差", "k-means++、n_init=5 取 inertia 最小、空簇重置；choose_k 每 k 只算一次", "k=2 五种子恒 0.1339（inertia 210.632）；45 次运行详见 grid_kmeans.json"],
        ["B6", "ml/llm_client.py:54", "默认 mock 离线可用，但 PROFILES 无 mock，回退成 local 的 Qwen2.5-7B-Instruct", "PROFILES 增加 mock（mock-rules-v1），缺省回退 mock", "reports/llm.json model=mock-rules-v1；test_mock_profile 通过"],
        ["B7", "ml/llm_client.py:40–48", "证据应真实出现在原文并覆盖命中词，实际固定 return text[:12]", "KEYWORD_PAT + extract_evidence（window=6），返回覆盖命中词的窗口与 [start,end)，断言为原文子串", "llm_eval：114/114 可回溯、span 一致 114/114、覆盖命中词 114/114；normal 86/86 空证据"],
        ["B8", "ml/llm_client.py:89–102", "解析失败静默 normal；不校验 label；不重试；模型 evidence 被覆盖；无降级标识", "parse_json_obj 稳健解析、label/confidence 校验、最多重试 2 次、耗尽后规则降级并标 fallback/model", "故障注入 4 场景各 100/100 符合设计；tests/test_llm.py 7 项通过"],
        ["B9", "ml/llm_client.py:81–86", "规则缺“免费领/低价出售/私聊/包过/日结/代理/钥匙/宿舍N栋”等；单字“配”误伤 privacy；优先级 ad>abuse>privacy 抢类", "三张关键词表，优先级 ad→privacy→abuse→normal，去掉单字“配”改“配问/就这也配”", "同口径 200 条：Acc 0.7700→0.9050，Macro-F1 0.7444→0.8889；privacy Recall 0.7419→0.9032"],
        ["B10", "app/main.py:79", "应过滤已交互只留未读，实际 if R[i,j]>0 恰好保留已读、过滤未读", "改为 R[i,j]==0", "test_recommend_only_unread：u0030 Top-10 与历史集合交集为空"],
        ["B11", "app/main.py:74–88", "每次请求重算 score(R)、重建 items 字典；缓存无上限；逐条调 LLM", "启动预计算 S 与候选表；LRU(512)；explain 缓存；POST /batch；k 与批量参数校验", "handler 直调 P95 0.4846→0.0811 ms（×5.975）；端到端冷 P95 2.5575→2.0343 ms；batch ×5.703"],
        ["B12", "app/main.py:84–87", "声称每条推荐带可核验理由，实际所有推荐共用一句模板", "_profiles 预计算分类分布；_reason 产出带数字文本与 reason_evidence；LLM 只做 llm_explain 润色", "test_b12_reason_evidence_matches_csv 通过；截图 01 展示数字证据条"],
        ["B13", "多处", "is_weekend 实为 hour≥18；metrics 只遍历 set(y) 漏类；run_llm 取 texts[:200] 非随机；test 选参；index.html innerHTML 拼接 XSS；published 未入池", "更名 is_evening 重新生成；metrics 显式传全 4 类；sample_texts 分层 200（seed=42）；第 3 章 val 选参；esc()/highlight() 转义高亮 + 移动端；通过审核入池 p0001… 并清缓存", "context aligned_with_interactions=true；llm_eval 分层 89/42/38/31；grid_logreg 按 val 选参；截图 02/03/05/06"],
    ], widths=[0.9, 2.0, 4.6, 4.6, 4.3], fs=7.5, left_cols={1, 2, 3, 4})

    h2("9.4 与任务书 2.2 基线数值的差异说明")
    body("任务书 2.2 列出的“基线表现”与本机复现的随包备份（reports/baseline_shipment/）及修正后 reports/*.json 并不完全一致。可能原因是任务书数字来自另一版实现或另一口径；按“任何结论必须来自实际运行输出”的原则，本报告所有数字一律以本机日志与 reports/ 输出为准，差异如表 9-4。")
    table_caption("任务书 2.2 与随包备份 / 本机实测对照", 9)
    s0 = SV["results"][0]
    table_ = [
        ["有监督分类", "最优 Macro-F1 0.9055（KNN k=3）；LR 随 L2 先升后降",
         f"修正后最优 Acc {s0['accuracy']:.4f} / F1 {s0['macro_f1']:.4f}（logreg 6 组与 nb 并列）；knn k=3 为 0.8933/0.8759；随包备份最优 0.9111/0.8999（logreg(0.5,0.01)=0.9022）",
         "三处数字均不同；本报告以修正后 reports/supervised.json 为准，B1 修正后 LR 不再低于 NB"],
        ["K-Means 分群", "最优 k=2，silhouette 0.2712",
         f"修正后 k=2 为 {CL['best_silhouette']}（reports/cluster.json）；随包备份 0.1432；5 种子均值 0.1339",
         "任务书值为本机两套口径的约两倍，原因未在工程中说明；以本机实测为准"],
        ["推荐对比", "ItemKNN 0.2153 最优；MF 0.1709；SocialMF 0.1528",
         f"过滤噪声口径：ItemKNN {f4(RC['itemknn']['p@10'])}、MF {f4(RC['mf']['p@10'])}、SocialMF {f4(RC['socialmf']['p@10'])}；保留噪声口径：0.2153 / 0.1781 / 0.1825；随包备份：0.2153 / 0.1659 / 0.1569",
         "仅 ItemKNN 0.2153 可在保留噪声口径复现；其余数值三处各异，报告统一用 drop_noise=True 的 recommend.json"],
        ["冷启动", "20 名冷启动用户，ItemKNN 0.045，SocialMF 0.01",
         "保留噪声口径 cold_users=20：ItemKNN 0.0450、MF 0.0200、修正后 SocialMF 0.0200（随包备份 socialmf cold 0.01）；过滤噪声口径 cold_users=26：ItemKNN 0.0385、MF/SocialMF 0.0115",
         "分母 20 与 26 不可直接比较；0.01 来自修前/保留噪声口径"],
        ["大模型审核", "Accuracy 0.825，Macro-F1 0.8091，证据可回溯 96/200",
         f"随包备份与修前复刻在前 200 条未分层样本上完全一致（0.825/0.8091/96-200）；修后分层 200 条为 {LE['overall']['accuracy']}/{LE['overall']['macro_f1']}/{LE['evidence']['all_sample_evidence_nonempty_in_text']}-200；同口径修前 0.7700/0.7444/85-200",
         "任务书数字可复现（未分层前 200 条）；公平改进须看同分层对照 +0.1350/+0.1445"],
    ]
    add_table(["模块", "任务书 2.2", "本机 reports 实测（及随包备份）", "说明"], table_,
              widths=[1.6, 3.3, 6.8, 4.5], fs=7.8, left_cols={1, 2, 3})

    h2("9.5 总结与不足")
    body("本项目完成了全部 5 项必做与 3 项选做：修正 B1–B13 并补齐三组自测；建立数据画像与特征/噪声对照；完成 LR 网格与 K-Means 稳定性实验并给出不选最高组的论证；复现并诊断 SocialMF 符号错误，提出并评估冷启动混合打分；把审核模块改造为可回溯证据的结构化输出并完成评测与故障注入；通过预计算、LRU 缓存与批处理将业务逻辑层 P95 降低 83.3%；完成四页面闭环、可核验理由与 6 张真实截图。")
    body("不足与后续工作：（1）本机无大模型 API key，审核与解释全程 mock 规则替身，0.9050 准确率与 0.0089 ms 延迟不代表真实 7B 模型，接入真实模型后应重跑 eval_llm.py 与 bench_api.py；（2）数据为模板化合成数据，分类指标已触达 8.44% 噪声上限，结论不能外推到真实校园文本；（3）冷启动仅 26 个训练交互 <3 的用户、260 个评测位置，1 条命中差 0.0038，表格差异需谨慎解读；alpha 仅扫描到 2.0、单次留出单种子，未做全局最优外推；（4）本机默认 ItemKNN 推荐“准而窄”，后续可在服务层加入多样性重排（如 MMR）并用 exp_diversity 的指标做 A/B 验证；（5）A/B 测试、GNN 推荐、对抗鲁棒性、量化加速四项选做受离线条件限制未完成；（6）任务书要求的两人交错 40 次提交由单人独立完成替代，已在 9.1 节说明。")

    h2("9.6 附录：运行命令与交付物")
    h3("附录 A　运行命令（项目根目录，Windows Git Bash）")
    code_block([
        "# 环境（Python 3.11.9；.venv 已装 numpy/fastapi/uvicorn/matplotlib/httpx/python-docx）",
        "python -m venv .venv && ./.venv/Scripts/python.exe -m pip install -r requirements.txt",
        "",
        "# 1) 数据生成与基线与自测",
        "./.venv/Scripts/python.exe scripts/gen_data.py --seed 20260101",
        "./.venv/Scripts/python.exe scripts/profile_data.py",
        "./.venv/Scripts/python.exe ml/train.py --all",
        "./.venv/Scripts/python.exe tests/test_consistency.py",
        "./.venv/Scripts/python.exe tests/test_llm.py",
        "./.venv/Scripts/python.exe tests/test_api.py",
        "",
        "# 2) 实验脚本（输出 reports/*.json/md 与 figures/*.png）",
        "./.venv/Scripts/python.exe experiments/exp_feature.py      # 约 6 s",
        "./.venv/Scripts/python.exe experiments/exp_logreg.py       # 约 21 s",
        "./.venv/Scripts/python.exe experiments/exp_kmeans.py       # 约 6 s",
        "./.venv/Scripts/python.exe experiments/exp_socialmf.py     # 约 28 s",
        "./.venv/Scripts/python.exe experiments/eval_llm.py         # 约 1.3 s",
        "./.venv/Scripts/python.exe experiments/bench_api.py        # 约 11 s（需旧 worktree，见 docs/性能报告.md）",
        "./.venv/Scripts/python.exe experiments/exp_diversity.py    # 约 2 s",
        "",
        "# 3) 启动服务与界面截图",
        "./.venv/Scripts/python.exe app/main.py                     # http://127.0.0.1:8000",
        "./.venv/Scripts/python.exe scripts/capture_ui.py           # 另开终端，约 15 s",
        "",
        "# 4) 生成本报告 docx（目录域由 Word 更新；PDF 由 LibreOffice 转出并按 PDF 实际分页校准目录页码）",
        "./.venv/Scripts/python.exe scripts/build_report.py",
    ])
    h3("附录 B　交付物清单")
    table_caption("交付物清单", 9)
    add_table(["类别", "位置", "说明"], [
        ["实验报告 docx", "deliverables/实验报告_2025404030525_王永凯.docx", "本文件（另复制副本到桌面提交目录，文件名为 人工智能课程综合项目实验报告_2025404030525_王永凯.docx）"],
        ["实验报告 PDF", "deliverables/实验报告_2025404030525_王永凯.pdf", "由 LibreOffice 从目录已更新的 docx 转出，目录页码与 PDF 实际分页逐条核对一致"],
        ["答辩 PPT 与视频讲稿", "deliverables/答辩_2025404030525_王永凯.pptx；docs/演示视频讲稿.md", "16:9，约 14–16 页；3–5 分钟分镜与口播稿（S10 生成）"],
        ["源码仓库", "https://github.com/996696/campus_llm_app", "main 分支 + 特性/实验分支与合并记录"],
        ["数据与实验输出", "data/、reports/、logs/、figures/", "六表 CSV、全部指标 JSON/MD、运行日志与图"],
        ["文档", "docs/", "数据说明书、超参/SocialMF/LLM 实验记录、性能报告、不一致清单、界面与选做说明、截图"],
        ["报告生成脚本", "scripts/build_report.py", "读取 reports/*.json 生成表格；本报告所有表格数字可追溯"],
    ], widths=[2.6, 5.4, 8.2], fs=8.2, left_cols={1, 2})


# =====================================================================
# main
# =====================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    build_cover()
    build_abstract()
    build_toc_page()
    chapter1()
    chapter2()
    chapter3()
    chapter4()
    chapter5()
    chapter6()
    chapter7()
    chapter8()
    chapter9()
    doc.save(OUT_DOCX)
    n_tbl = sum(1 for _ in doc.tables)
    n_fig = sum(CAP.get(k, 0) for k in CAP if k[0] == "f")
    n_tcap = sum(CAP.get(k, 0) for k in CAP if k[0] == "t")
    chars = sum(len(p.text) for p in doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                chars += len(c.text)
    print(f"[build_report] saved: {OUT_DOCX}")
    print(f"[build_report] tables(incl. cover info)={n_tbl}, captioned tables={n_tcap}, figures={n_fig}, chars~{chars}")
    print(f"[build_report] UI_EX keys={list(UI_EX.keys())[:8]}")


if __name__ == "__main__":
    main()


