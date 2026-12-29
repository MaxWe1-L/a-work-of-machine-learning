# -*- coding: utf-8 -*-
"""
04_make_report.py
-----------------
根据 05_结果表格 中的结果文件与 04_结果图 中的图片，生成 Word 实验报告：
    01_实验报告/CIFAR-10图像分类实验报告.docx

排版规范：A4、页边距 2.5 cm；题名小二黑体；一级标题小四黑体、二级标题五号黑体；
正文五号宋体（西文 Times New Roman）、1.5 倍行距、首行缩进 2 字符、两端对齐；
图题在图下、表题在表上（小五黑体居中）；三线表（表内文字小五宋体）；
封面、摘要页、目录页不显示页码，正文从第 1 页起编号，目录为可刷新的 Word TOC 域。
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import common

ROOT = common.ROOT
FIG = common.FIG_DIR
TAB = common.TABLE_DIR
REPORT_DIR = ROOT / "01_实验报告"
OUT_PATH = REPORT_DIR / "CIFAR-10图像分类实验报告.docx"

BLACK = RGBColor(0, 0, 0)
CN_BODY = "宋体"
CN_HEAD = "黑体"
CN_KAI = "楷体"
CN_FANG = "仿宋"
EN_FONT = "Times New Roman"

BODY_SIZE = 10.5      # 五号
SMALL_SIZE = 9.0      # 小五
H1_SIZE = 12.0        # 小四
H2_SIZE = 10.5        # 五号
TITLE_SIZE = 18.0     # 小二

LABEL_CN = common.LABEL_CN
LABEL_EN = common.LABEL_EN


# ==========================================================================
# 基础格式工具
# ==========================================================================
def set_rfonts(run_or_style_rpr, cn, en):
    """在 rPr 上显式设置中西文字体（同时去掉主题字体属性，避免主题字体覆盖显式字体）。"""
    rFonts = run_or_style_rpr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        run_or_style_rpr.append(rFonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rFonts.get(qn(attr)) is not None:
            del rFonts.attrib[qn(attr)]
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)
    rFonts.set(qn("w:cs"), en)


def set_first_line_chars(pPr, chars=200, twips=420):
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    ind.set(qn("w:firstLineChars"), str(chars))
    ind.set(qn("w:firstLine"), str(twips))
    ind.set(qn("w:left"), "0")
    ind.set(qn("w:right"), "0")


def clear_indent(pPr):
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    for attr in ("w:firstLineChars", "w:firstLine", "w:left", "w:leftChars",
                 "w:right", "w:rightChars"):
        ind.set(qn(attr), "0")


def style_font(style, cn, en, size, bold=False):
    style.font.name = en
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = BLACK
    rPr = style.element.get_or_add_rPr()
    set_rfonts(rPr, cn, en)
    color = rPr.find(qn("w:color"))
    if color is not None:
        for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
            if color.get(qn(attr)) is not None:
                del color.attrib[qn(attr)]
    # 去掉主题字号/主题加粗等可能覆盖显式设置的属性
    for tag in ("w:szCs",):
        el = rPr.find(qn(tag))
        if el is not None:
            rPr.remove(el)


def style_para(style, align=None, before=0, after=0, line=1.5, first_line=True,
               keep_next=False):
    pf = style.paragraph_format
    if align is not None:
        pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    pf.keep_with_next = keep_next
    pPr = style.element.get_or_add_pPr()
    if first_line:
        set_first_line_chars(pPr)
    else:
        clear_indent(pPr)
    normalize_order(pPr)


def init_styles(doc):
    st = doc.styles

    # Normal：正文 五号宋体，1.5 倍行距，首行缩进 2 字符，两端对齐
    normal = st["Normal"]
    style_font(normal, CN_BODY, EN_FONT, BODY_SIZE)
    style_para(normal, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, line=1.5,
               first_line=True)

    # Title：小二黑体 加粗 居中
    title = st["Title"]
    style_font(title, CN_HEAD, EN_FONT, TITLE_SIZE, bold=True)
    style_para(title, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=18, line=1.5,
               first_line=False)
    # 去掉 Word 默认 Title 的下边框
    pPr = title.element.get_or_add_pPr()
    for b in pPr.findall(qn("w:pBdr")):
        pPr.remove(b)

    # Subtitle
    sub = st["Subtitle"]
    style_font(sub, CN_KAI, EN_FONT, 14.0, bold=False)
    style_para(sub, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=12, line=1.5,
               first_line=False)

    # Heading 1-3
    h_cfg = [(1, H1_SIZE, 12, 6), (2, H2_SIZE, 6, 3), (3, H2_SIZE, 6, 3)]
    for lvl, size, before, after in h_cfg:
        h = st[f"Heading {lvl}"]
        style_font(h, CN_HEAD, EN_FONT, size, bold=True)
        style_para(h, align=WD_ALIGN_PARAGRAPH.LEFT, before=before, after=after, line=1.5,
                   first_line=False, keep_next=True)
        # 去掉 Word 默认标题的蓝色和边框
        pPr = h.element.get_or_add_pPr()
        for b in pPr.findall(qn("w:pBdr")):
            pPr.remove(b)

    # Caption：小五黑体 居中，无缩进
    try:
        cap = st["Caption"]
    except KeyError:
        cap = st.add_style("Caption", WD_STYLE_TYPE.PARAGRAPH)
        cap.base_style = normal
    style_font(cap, CN_HEAD, EN_FONT, SMALL_SIZE, bold=False)
    style_para(cap, align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=6, line=1.0,
               first_line=False)


def para_fmt(p, align=None, before=0, after=0, line=None, first_indent=None,
             keep_next=False):
    pf = p.paragraph_format
    if align is not None:
        pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if line is not None:
        pf.line_spacing = line
    pf.keep_with_next = keep_next
    pPr = p._p.get_or_add_pPr()
    if first_indent is True:
        set_first_line_chars(pPr)
    elif first_indent is False:
        clear_indent(pPr)
    normalize_order(pPr)


TOKEN_RE = re.compile(r"(\*\*.+?\*\*|_\{.+?\}|\^\{.+?\})")

# OOXML 子元素的规定顺序（Word 对顺序敏感，手动 append 的元素需要按此顺序重排）
ORDER = {
    "w:pPr": ["w:pStyle", "w:keepNext", "w:keepLines", "w:pageBreakBefore", "w:framePr",
              "w:widowControl", "w:numPr", "w:suppressLineNumbers", "w:pBdr", "w:shd",
              "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
              "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN",
              "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
              "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
              "w:textDirection", "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl",
              "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange"],
    "w:tblPr": ["w:tblStyle", "w:tblpPr", "w:tblOverlap", "w:bidiVisual",
                "w:tblStyleRowBandSize", "w:tblStyleColBandSize", "w:tblW", "w:jc",
                "w:tblCellSpacing", "w:tblInd", "w:tblBorders", "w:shd", "w:tblLayout",
                "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription",
                "w:tblPrChange"],
    "w:trPr": ["w:cnfStyle", "w:divId", "w:gridBefore", "w:gridAfter", "w:wBefore",
               "w:wAfter", "w:cantSplit", "w:trHeight", "w:tblHeader", "w:tblCellSpacing",
               "w:jc", "w:hidden", "w:ins", "w:del", "w:trPrChange"],
    "w:tcPr": ["w:cnfStyle", "w:tcW", "w:gridSpan", "w:hMerge", "w:vMerge", "w:tcBorders",
               "w:shd", "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText",
               "w:vAlign", "w:hideMark", "w:headers", "w:cellIns", "w:cellDel",
               "w:cellMerge", "w:tcPrChange"],
    "w:sectPr": ["w:headerReference", "w:footerReference", "w:footnotePr", "w:endnotePr",
                 "w:type", "w:pgSz", "w:pgMar", "w:paperSrc", "w:pgBorders", "w:lnNumType",
                 "w:pgNumType", "w:cols", "w:formProt", "w:vAlign", "w:noEndnote",
                 "w:titlePg", "w:textDirection", "w:bidi", "w:rtlGutter", "w:docGrid",
                 "w:printerSettings", "w:sectPrChange"],
}


def normalize_order(el):
    """把 el 的直接子元素按 ORDER 中规定的顺序稳定排序。"""
    for key, names in ORDER.items():
        if el.tag == qn(key):
            rank = {qn(n): i for i, n in enumerate(names)}
            children = list(el)
            children_sorted = sorted(children, key=lambda c: rank.get(c.tag, len(names)))
            if [id(c) for c in children] != [id(c) for c in children_sorted]:
                for c in children:
                    el.remove(c)
                for c in children_sorted:
                    el.append(c)
            return el
    return el


def normalize_tree(root):
    keys = {qn(k) for k in ORDER}
    for el in root.iter():
        if el.tag in keys:
            normalize_order(el)


def add_rich(p, text, cn=CN_BODY, en=EN_FONT, size=BODY_SIZE, bold=False,
             color=BLACK):
    """支持 **加粗**、_{下标}、^{上标} 的简单行内标记。"""
    for tok in TOKEN_RE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("_{") and tok.endswith("}"):
            r = p.add_run(tok[2:-1])
            r.font.subscript = True
            r.bold = bold
        elif tok.startswith("^{") and tok.endswith("}"):
            r = p.add_run(tok[2:-1])
            r.font.superscript = True
            r.bold = bold
        else:
            r = p.add_run(tok)
            r.bold = bold
        r.font.name = en
        r.font.size = Pt(size)
        r.font.color.rgb = color
        set_rfonts(r._element.get_or_add_rPr(), cn, en)
    return p


def add_body(doc, text, first_indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
             size=BODY_SIZE, after=0, before=0):
    p = doc.add_paragraph()
    para_fmt(p, align=align, before=before, after=after, line=1.5,
             first_indent=first_indent)
    add_rich(p, text, size=size)
    return p


def add_h(doc, level, text):
    p = doc.add_paragraph(style=f"Heading {level}")
    add_rich(p, text)
    return p


def add_caption(doc, text, keep_next=False):
    p = doc.add_paragraph(style="Caption")
    p.paragraph_format.keep_with_next = keep_next
    add_rich(p, text, cn=CN_HEAD, size=SMALL_SIZE)
    return p


def add_note(doc, text, align=WD_ALIGN_PARAGRAPH.LEFT):
    """表注 / 图注：小五宋体、单倍行距、无缩进。"""
    p = doc.add_paragraph()
    para_fmt(p, align=align, before=0, after=6, line=1.0, first_indent=False)
    add_rich(p, text, cn=CN_BODY, size=SMALL_SIZE)
    return p


def add_formula(doc, text, number):
    """居中公式行：公式居中，编号右对齐（用制表位实现）。"""
    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=3, after=3, line=1.5,
             first_indent=False)
    from docx.enum.text import WD_TAB_ALIGNMENT
    pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(15.8), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run("\t")
    r.font.size = Pt(BODY_SIZE)
    add_rich(p, text)
    r2 = p.add_run("\t（" + str(number) + "）")
    r2.font.name = EN_FONT
    r2.font.size = Pt(BODY_SIZE)
    set_rfonts(r2._element.get_or_add_rPr(), CN_BODY, EN_FONT)
    return p


# ==========================================================================
# 图片与三线表
# ==========================================================================
def add_figure(doc, fig_name, caption, width_cm=15.0):
    path = FIG / fig_name
    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=0, line=1.0,
             first_indent=False, keep_next=True)
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    add_caption(doc, caption, keep_next=False)
    return p


def _set_cell_borders(cell, bottom=None, top=None):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for side, sz in (("top", top), ("bottom", bottom)):
        el = borders.find(qn(f"w:{side}"))
        if el is None:
            el = OxmlElement(f"w:{side}")
            borders.append(el)
        if sz is None:
            el.set(qn("w:val"), "nil")
        else:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")


def _cell_shade(cell, fill="F2F2F2"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def add_table(doc, caption, headers, rows, widths_cm, aligns,
              font_size=SMALL_SIZE, note=None, header_bold=True):
    """三线表：表题在上；顶线/底线 1 磅、表头下线 0.5 磅，无竖线；行不跨页、表头重复。"""
    add_caption(doc, caption, keep_next=True)
    n_col = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=n_col)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    tbl = table._tbl
    tblPr = tbl.tblPr
    # 表格宽度
    total_tw = int(sum(widths_cm) / 2.54 * 1440)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(total_tw))
    tblW.set(qn("w:type"), "dxa")

    layout = tblPr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblPr.append(layout)
    layout.set(qn("w:type"), "fixed")

    borders = OxmlElement("w:tblBorders")
    for side, val, sz in (("top", "single", 12), ("bottom", "single", 12),
                          ("left", "nil", 0), ("right", "nil", 0),
                          ("insideH", "nil", 0), ("insideV", "nil", 0)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        if val != "nil":
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)

    # 单元格边距（左右 0.19 cm）
    mar = OxmlElement("w:tblCellMar")
    for side in ("top", "bottom"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "28")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "108")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)

    # 列宽
    grid = tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, wcm in zip(grid.findall(qn("w:gridCol")), widths_cm):
            gc.set(qn("w:w"), str(int(wcm / 2.54 * 1440)))
    for i, wcm in enumerate(widths_cm):
        for cell in table.columns[i].cells:
            cell.width = Cm(wcm)

    align_map = {"center": WD_ALIGN_PARAGRAPH.CENTER, "left": WD_ALIGN_PARAGRAPH.LEFT,
                 "right": WD_ALIGN_PARAGRAPH.RIGHT}

    def fill_row(row_idx, values, is_header=False):
        row = table.rows[row_idx]
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if is_header:
            th = OxmlElement("w:tblHeader")
            trPr.append(th)
        for j, val in enumerate(values):
            cell = row.cells[j]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            para_fmt(p, align=align_map["center"] if is_header else align_map[aligns[j]],
                     before=0, after=0, line=1.0, first_indent=False)
            add_rich(p, str(val), size=font_size, bold=(is_header and header_bold))
            if is_header:
                _cell_shade(cell, "F2F2F2")
                _set_cell_borders(cell, bottom=6, top=12)
            else:
                _set_cell_borders(cell, bottom=None, top=None)

    fill_row(0, headers, is_header=True)
    for i, r in enumerate(rows):
        fill_row(i + 1, r, is_header=False)
    normalize_tree(tbl)

    if note:
        add_note(doc, note)
    else:
        # 表后留一点空隙
        sp = doc.add_paragraph()
        para_fmt(sp, first_indent=False, line=1.0, before=0, after=0)
        sp.paragraph_format.space_after = Pt(2)
    return table


# ==========================================================================
# 封面、摘要、目录、页码
# ==========================================================================
def add_page_field(paragraph):
    run = paragraph.add_run()
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "1"
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    r = run._r
    r.append(fld1)
    r.append(instr)
    r.append(fld2)
    r.append(t)
    r.append(fld3)


def add_toc(doc, levels="1-2"):
    p = doc.add_paragraph()
    para_fmt(p, before=6, after=0, line=1.0, first_indent=False)
    run = p.add_run()
    r = run._r
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    fld1.set(qn("w:dirty"), "true")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f' TOC \\o "{levels}" \\h \\z \\u '
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    r.append(fld1)
    r.append(instr)
    r.append(fld2)

    run2 = p.add_run("目录内容将在打开文档时自动更新；若未显示，请右键单击此处并选择“更新域”。")
    run2.font.size = Pt(BODY_SIZE)
    run2.font.name = EN_FONT
    set_rfonts(run2._element.get_or_add_rPr(), CN_BODY, EN_FONT)

    run3 = p.add_run()
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    run3._r.append(fld3)


def build_cover(doc):
    # 上方留白
    for _ in range(4):
        p = doc.add_paragraph()
        para_fmt(p, first_indent=False, line=1.0, after=0)
        r = p.add_run(" ")
        r.font.size = Pt(12)

    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, after=6, line=1.0)
    r = p.add_run("北京化工大学")
    r.font.name = EN_FONT
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = BLACK
    set_rfonts(r._element.get_or_add_rPr(), CN_HEAD, EN_FONT)

    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, after=30, line=1.0)
    r = p.add_run("课程大作业实验报告")
    r.font.name = EN_FONT
    r.font.size = Pt(16)
    r.font.color.rgb = BLACK
    set_rfonts(r._element.get_or_add_rPr(), CN_HEAD, EN_FONT)

    p = doc.add_paragraph(style="Title")
    add_rich(p, "基于经典机器学习与深度学习的", cn=CN_HEAD, size=22)
    p2 = doc.add_paragraph(style="Title")
    p2.paragraph_format.space_after = Pt(6)
    add_rich(p2, "CIFAR-10 图像分类实验报告", cn=CN_HEAD, size=22)

    p = doc.add_paragraph(style="Subtitle")
    add_rich(p, "——数据集分类与预测实践", cn=CN_KAI, size=14)

    for _ in range(5):
        p = doc.add_paragraph()
        para_fmt(p, first_indent=False, line=1.0, after=0)
        r = p.add_run(" ")
        r.font.size = Pt(12)

    items = ["课程名称：", "学生姓名：", "学　　号：", "专业班级：", "指导教师："]
    for it in items:
        p = doc.add_paragraph()
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, before=4, after=4,
                 line=1.5)
        add_rich(p, it + "______________", cn=CN_KAI, size=14)

    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, before=24, after=0,
             line=1.0)
    add_rich(p, "2026 年 12 月", cn=CN_KAI, size=14)


def build_abstract(doc, abstract_text, keywords_text):
    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, before=0, after=12,
             line=1.5)
    add_rich(p, "摘　要", cn=CN_HEAD, size=14, bold=True)

    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=True, line=1.5, after=6)
    add_rich(p, "**摘　要：**", cn=CN_HEAD, size=9)
    add_rich(p, abstract_text, cn=CN_FANG, size=9)

    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=True, line=1.5, after=0)
    add_rich(p, "**关键词：**", cn=CN_HEAD, size=9)
    add_rich(p, keywords_text, cn=CN_FANG, size=9)


def build_toc(doc):
    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, before=0, after=12,
             line=1.5)
    add_rich(p, "目　　录", cn=CN_HEAD, size=16, bold=True)
    add_toc(doc, "1-2")


def setup_sections(doc):
    """页面尺寸、页边距、页码：封面/摘要/目录不显示页码，正文从 1 起。"""
    for i, sec in enumerate(doc.sections):
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.5)
        sec.header_distance = Cm(1.5)
        sec.footer_distance = Cm(1.5)

    # 第 1 节（封面）、第 2 节（摘要）、第 3 节（目录）：页脚为空
    for sec in doc.sections[:3]:
        sec.footer.is_linked_to_previous = False
        for p in sec.footer.paragraphs:
            p.text = ""

    # 第 4 节（正文）：页脚居中页码，并从 1 开始编号
    body_sec = doc.sections[3]
    body_sec.footer.is_linked_to_previous = False
    fp = body_sec.footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_field(fp)
    # 页码：从 1 开始
    sectPr = body_sec._sectPr
    pgNum = sectPr.find(qn("w:pgNumType"))
    if pgNum is None:
        pgNum = OxmlElement("w:pgNumType")
        sectPr.append(pgNum)
    pgNum.set(qn("w:start"), "1")
    normalize_order(sectPr)


def enable_update_fields(doc):
    settings = doc.settings.element
    uf = OxmlElement("w:updateFields")
    uf.set(qn("w:val"), "true")
    compat = settings.find(qn("w:compat"))
    if compat is not None:
        compat.addprevious(uf)
    else:
        settings.append(uf)
    tfl = settings.find(qn("w:themeFontLang"))
    if tfl is not None:
        tfl.set(qn("w:eastAsia"), "zh-CN")

# ==========================================================================
# 第一章 ~ 第三章
# ==========================================================================
def chapter1(doc):
    add_h(doc, 1, "1 引言")
    add_h(doc, 2, "1.1 实验背景与任务")
    add_body(doc, "CIFAR-10 由 Krizhevsky 于 2009 年整理发布^{[1]}，包含飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船和卡车 10 个类别的 32×32 彩色图像，训练集 50000 张、测试集 10000 张。与手写数字等简单数据集相比，CIFAR-10 的图像分辨率低、类内姿态与背景变化大，猫与狗、鸟与鹿、汽车与卡车等类别在轮廓和颜色上又比较接近，因此常被用来检验特征表达能力和分类器的判别能力。")
    add_body(doc, "本次大作业要求在该数据集上完成基础题与附加题两部分。基础题（80 分）要求选用不少于 3 类经典有监督机器学习方法完成分类，并加入 1 类无监督方法作为对比，给出准确率、精确率、召回率、分类报告、训练过程的准确率与损失曲线以及多分类混淆矩阵，再选择表现最好的方法做降维、特征选择或调参优化。附加题（20 分）要求使用 1 类深度学习方法完成同一任务，同样给出评价指标、训练曲线与优化结果。本报告的全部实验均选择 CIFAR-10 分类任务，基础题与附加题全部完成。")
    add_h(doc, 2, "1.2 技术路线与实验环境")
    add_body(doc, "实验分两个阶段进行。第一阶段对应基础题：先从 50000 张训练图像中提取 HOG 与颜色特征，按类别分层划分为 45000 张训练子集和 5000 张验证子集，比较逻辑回归、线性支持向量机、随机森林和多层感知机四种有监督模型；同时用 PCA 降维后的 KMeans 聚类作为无监督对照；最后以验证集结果选出最优模型，从特征方案、超参数和训练数据三个方面进行优化。第二阶段对应附加题：在相同的训练、验证、测试划分上训练一个小型卷积神经网络，通过逐步加入 BatchNorm、数据增强与正则化做消融实验，并与经典方法比较。官方测试集 10000 张只在模型确定后用于最终评估，不参与训练与调参。")
    add_body(doc, "实验软件环境如表 1 所示。全部代码用 Python 编写，经典模型使用 scikit-learn^{[2]}，卷积神经网络使用 PyTorch^{[3]}；运行环境为 2 核 CPU、4 GB 内存的 Linux 虚拟机，没有使用 GPU。所有随机种子固定为 42，以保证结果可复现。")
    add_table(doc, "表1  实验环境与主要软件版本",
              ["项目", "配置或版本"],
              [["操作系统", "Linux x86_64，2 核 CPU，4 GB 内存"],
               ["Python", "3.12.11"],
               ["NumPy / pandas", "2.5.5 / 2.2.3"],
               ["scikit-learn", "1.10.0"],
               ["scikit-image", "0.26.0"],
               ["PyTorch / torchvision", "2.16.0+cpu / 0.29.2+cpu"],
               ["Matplotlib", "3.11.0"]],
              [4.8, 11.2], ["center", "left"])


def chapter2(doc):
    add_h(doc, 1, "2 数据集与特征工程")
    add_h(doc, 2, "2.1 CIFAR-10 数据集")
    add_body(doc, "CIFAR-10 训练集 50000 张、测试集 10000 张，10 个类别各占十分之一，即训练集每类 5000 张、测试集每类 1000 张，类别完全均衡，各类的编号、名称与样本数如表 2 所示。每张图像为 32×32 像素的 RGB 三通道彩色图。官方以 Python pickle 格式或按类别存放的 PNG 图片发布数据，本实验从 fast.ai 公开镜像的 cifar10.tgz 读取 PNG 原图，由 00_prepare_data.py 统一整理为 cifar10_train.npz 和 cifar10_test.npz 两个文件，像素保留原始的 0～255 整数，未做归一化，以便各模型按需要预处理。")
    add_table(doc, "表2  CIFAR-10 类别编码与样本数",
              ["编号", "英文名", "中文名", "训练集", "测试集"],
              [[str(i), LABEL_EN[i], LABEL_CN[i], "5000", "1000"] for i in range(10)],
              [2.4, 4.2, 3.0, 3.2, 3.2],
              ["center", "left", "center", "right", "right"],
              note="注：训练集每类 5000 张、测试集每类 1000 张，类别完全均衡。")
    add_body(doc, "图 1 给出训练集中每个类别随机抽取的 10 张样例图像。可以看到，同一类别的物体在颜色、姿态、大小和背景上差异很大，部分图像的目标只占画面的一小部分，人眼也需要仔细分辨；图 2 显示训练集与测试集的类别分布，各类样本数完全相同，因此后续用准确率和宏平均指标评价模型不会受到类别不平衡的影响。")
    add_figure(doc, "fig01_cifar10_samples.png", "图1  CIFAR-10 训练集各类别样例图像（每类 10 张）", 14.5)
    add_figure(doc, "fig02_class_distribution.png", "图2  CIFAR-10 训练集与测试集类别分布", 14.0)

    add_h(doc, 2, "2.2 数据划分与预处理")
    add_body(doc, "模型选择和早停都需要一份不参与训练的验证集。本实验对训练集 50000 张按类别分层随机抽样，划出 45000 张作为训练子集、5000 张作为验证子集（随机种子 42），划分索引保存在 data_split_indices.npz 中，四个经典模型、优化实验和 CNN 全部沿用同一份划分，保证不同方法之间可以直接比较。官方测试集 10000 张只在最终评估时使用。")
    add_body(doc, "预处理只做特征标准化：对每一个特征维度，用训练子集上估计的均值 μ 和标准差 σ 做 z-score 变换，见式（1），验证集与测试集使用同一组 μ、σ，避免测试集信息泄漏。标准化对 MLP 的影响最明显：HOG 和颜色直方图的取值都在 0～1 附近，但各维度的方差差别很大，未标准化时不同方向的梯度尺度不一致，收敛明显变慢。")
    add_formula(doc, "x′ = (x − μ) / σ", 1)

    add_h(doc, 2, "2.3 手工特征构造")
    add_body(doc, "经典机器学习模型不能直接处理 32×32×3 的原始像素矩阵，需要先把每张图像转换成固定长度的向量。本实验构造三种互补的特征并拼接为 756 维，组成与维度如表 3 所示。")
    add_body(doc, "（1）灰度 HOG 特征（324 维）。先把图像转为灰度图，以 8×8 像素为一个 cell，统计 cell 内 9 个方向区间的梯度幅值直方图，再以 2×2 个 cell 组成一个 block 做 L2-Hys 归一化^{[4]}。32×32 图像得到 4×4 个 cell、3×3 个 block，每个 block 36 维，共 324 维。HOG 描述局部边缘与形状轮廓，对光照变化和小幅平移不敏感。")
    add_body(doc, "（2）全局颜色直方图（48 维）。把 R、G、B 每个通道的 0～255 量化为 16 个区间，统计各区间的像素比例，三个通道共 48 维，描述图像的总体色调。")
    add_body(doc, "（3）空间网格颜色特征（384 维）。把 32×32 图像平均划分为 4×4 共 16 个 8×8 的小格，每格每通道统计 8 个颜色区间的直方图，共 16×3×8=384 维。它保留了颜色在画面中的大致位置，弥补了全局直方图丢失空间信息的缺点。")
    add_body(doc, "三类特征拼接后得到 756 维特征向量。需要说明的是，这些特征只描述粗粒度的轮廓与颜色分布，不包含像素级的纹理细节，这也是后文经典模型的准确率停留在 60% 左右的主要原因。")
    add_table(doc, "表3  手工特征组成与维度",
              ["特征", "提取方式", "维度"],
              [["灰度 HOG", "8×8 像素 cell，2×2 cell block，9 个方向，L2-Hys 归一化", "324"],
               ["全局颜色直方图", "RGB 每通道 16 个区间，按像素数归一化", "48"],
               ["空间网格颜色", "4×4 网格，每格每通道 8 个颜色区间", "384"],
               ["合计", "三类特征按列拼接", "756"]],
              [3.6, 10.0, 2.4], ["center", "left", "right"])


def chapter3(doc):
    add_h(doc, 1, "3 基础题：经典机器学习方法")
    add_body(doc, "CIFAR-10 分类是一个 10 类的有监督多分类问题：给定 N 个带标签的训练样本，学习从图像特征到类别的映射，并在未见过的测试样本上评价泛化能力。本章按“模型形式—训练目标—适用性”介绍所用的四种有监督模型和一种无监督对照，模型原理可参考周志华《机器学习》^{[5]}。四种有监督模型共享同一份 756 维标准化特征、同一训练子集和验证集。")

    add_h(doc, 2, "3.1 逻辑回归")
    add_body(doc, "逻辑回归是多分类问题中最基础的线性模型。它对每个类别 c 保留一组权重 w_{c} 和偏置 b_{c}，先计算线性打分 z_{c} = w_{c}^{T}x + b_{c}，再用 Softmax 函数把 10 个打分转换为概率，如式（2）所示。")
    add_formula(doc, "p(y = c | x) = exp(z_{c}) / Σ_{k=1}^{10} exp(z_{k})", 2)
    add_body(doc, "训练目标是最小化交叉熵损失并加 L2 正则，使用 L-BFGS 求解。实验取 C=1.0（L2 正则强度为 1/C），最大迭代 1000 次。逻辑回归训练速度快、结果稳定，但决策边界是特征空间中的超平面，只能利用各维特征的线性组合，无法表达特征之间的交互。")

    add_h(doc, 2, "3.2 线性支持向量机")
    add_body(doc, "线性支持向量机寻找使间隔最大的超平面，其优化形式与正则化逻辑回归相近，区别在于用合页损失代替交叉熵，只有落在间隔内的样本才产生损失^{[6]}。多分类通过一对多（One-vs-Rest）策略拆成 10 个二分类问题，取打分最大的类别作为预测结果。实验采用 LinearSVC，惩罚系数 C=0.1，收敛阈值 tol=1e-2，最大迭代 2000 次，dual=False。相比默认的 C=1，较小的 C 允许更多样本落入间隔内；由于 756 维特征中噪声维度较多，正则化更强时验证集表现更好。线性 SVM 的决策边界同样由权重向量决定，表达能力与逻辑回归处于同一量级。")

    add_h(doc, 2, "3.3 随机森林")
    add_body(doc, "随机森林是 Bagging 集成方法^{[7]}：每次对训练集做有放回重采样，并随机抽取一部分特征（分类任务默认取 sqrt(756)≈27 维）训练一棵 CART 决策树，重复 300 次后以投票方式输出类别。样本随机与特征随机降低了单棵树的方差，使集成模型比单棵树稳定。本实验中随机森林直接使用未标准化的 756 维特征，树生长到叶节点纯净为止，不限制深度。")
    add_body(doc, "树模型的分裂是单个特征上的阈值判断，对特征尺度不敏感；但 HOG 与颜色直方图是连续、稠密且各维语义相近的特征，单次分裂提供的信息有限，需要很深的树才能区分相近类别，容易过拟合。这一点在后文的测试结果中表现得比较明显。")

    add_h(doc, 2, "3.4 多层感知机")
    add_body(doc, "多层感知机（MLP）是前馈神经网络。本实验使用两层隐藏层：输入 756 维，隐藏层 256→128，输出 10 类。隐藏层先做线性变换再经 ReLU 激活，输出层用 Softmax 给出概率，训练目标为带 L2 正则的交叉熵损失，见式（3）。")
    add_formula(doc, "L = −(1/N) Σ_{i=1}^{N} Σ_{c=1}^{10} y_{i,c} ln p_{i,c} + (α/2)‖W‖^{2}", 3)
    add_body(doc, "式中 y_{i,c} 为样本 i 的独热标签，p_{i,c} 为预测概率，α 为正则系数，本实验取 1e-4。权重用 Adam 优化^{[8]}，初始学习率 1e-3，批大小 256；每个 epoch 结束后在训练子集和验证集上分别计算损失与准确率，训练最多 40 个 epoch，若验证准确率连续 8 个 epoch 没有提高则早停，并恢复验证准确率最高时的权重。相比线性模型，MLP 通过隐藏层的非线性组合能表达特征之间的交互，这是它取得最好成绩的直接原因；代价是参数多、可解释性差，需要验证集防止过拟合。")

    add_h(doc, 2, "3.5 无监督对照：PCA 与 KMeans 聚类")
    add_body(doc, "KMeans 把样本划分为 k=10 个簇，使簇内平方误差之和最小。算法用 k-means++ 初始化簇中心^{[9]}，再交替执行“分配样本—更新中心”，独立重复 10 次取最好结果。756 维特征上直接计算欧氏距离容易受高维噪声影响，因此先用 PCA 降到 50 维（累计解释方差比 56.44%），再在 50 维空间聚类。")
    add_body(doc, "聚类结果用以下指标与真实标签比较：聚类准确率（聚类 ACC）先用匈牙利算法求簇与类别的最佳一一匹配，再计算匹配后的准确率；纯度（purity）统计每个簇中占多数的真实类别占全部样本的比例；调整兰德指数（ARI）和归一化互信息（NMI）衡量聚类划分与真实标签的一致性，完全一致时为 1，随机划分时接近 0；轮廓系数（silhouette）衡量簇内紧凑与簇间分离的程度，取值在 −1 到 1 之间，越接近 1 越好。t-SNE^{[10]} 把 50 维特征降到二维，用于绘制聚类结果与真实类别的对照图。")


# ==========================================================================
# 结果读取
# ==========================================================================
def load_results():
    R = {}
    R["classical"] = pd.read_csv(TAB / "classical_metrics.csv")
    R["kmeans"] = pd.read_csv(TAB / "kmeans_metrics.csv").iloc[0].to_dict()
    R["mlp_hist"] = pd.read_csv(TAB / "mlp_training_history.csv")
    R["lc"] = pd.read_csv(TAB / "learning_curve.csv")
    R["feat"] = pd.read_csv(TAB / "feature_ablation.csv")
    R["grid"] = pd.read_csv(TAB / "hyperparam_search.csv")
    R["opt_sum"] = pd.read_csv(TAB / "optimization_summary.csv")
    with open(TAB / "optimization_config.json", encoding="utf-8") as f:
        R["opt_cfg"] = json.load(f)
    R["opt_hist"] = pd.read_csv(TAB / "optimized_mlp_history.csv")
    keys = ["logistic_regression", "linear_svm", "random_forest", "mlp", "optimized_mlp"]
    R["reports"] = {k: pd.read_csv(TAB / f"report_{k}.csv", index_col=0) for k in keys}
    R["cms"] = {k: pd.read_csv(TAB / f"confusion_matrix_{k}.csv", index_col=0) for k in keys}
    # 附加题 CNN 结果
    R["cnn_summary"] = pd.read_csv(TAB / "cnn_runs_summary.csv")
    cnn_modes = ["baseline", "bn", "bn_aug", "optimized"]
    R["cnn_hists"] = {m: pd.read_csv(TAB / f"cnn_{m}_history.csv") for m in cnn_modes}
    R["cnn_reports"] = {m: pd.read_csv(TAB / f"cnn_{m}_report.csv", index_col=0) for m in cnn_modes}
    R["cnn_cms"] = {m: pd.read_csv(TAB / f"cnn_{m}_confusion.csv", index_col=0) for m in cnn_modes}
    # 超参数设置从 03_cnn.py 读取，保证报告与训练代码同源
    import importlib.util
    spec = importlib.util.spec_from_file_location("cnn_exp", str(Path(__file__).with_name("03_cnn.py")))
    cnn_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cnn_exp)
    R["cnn_cfg"] = cnn_exp.CONFIGS
    return R


def pct(x, nd=2):
    return f"{x * 100:.{nd}f}"


# ==========================================================================
# 第四章：基础题结果与分析
# ==========================================================================
def chapter4(doc, R):
    cls = R["classical"].set_index("model_key")
    km = R["kmeans"]
    rep = R["reports"]
    cms = R["cms"]

    add_h(doc, 1, "4 基础题：实验结果与分析")
    add_h(doc, 2, "4.1 评价指标")
    add_body(doc, "分类效果用准确率（Accuracy）、精确率（Precision）、召回率（Recall）和 F1 分数衡量。对第 c 个类别，三项指标的定义见式（4）～（6）：TP_{c} 是被正确判为第 c 类的样本数，FP_{c} 是其他类别被误判为第 c 类的样本数，FN_{c} 是第 c 类被误判为其他类别的样本数。准确率是全部 10000 张测试图中预测正确的比例；对 10 个类别的精确率、召回率和 F1 取算术平均，得到宏平均（macro）指标。由于 CIFAR-10 各类样本数相同，宏平均与按样本数加权的平均结果一致。")
    add_formula(doc, "P_{c} = TP_{c} / (TP_{c} + FP_{c})", 4)
    add_formula(doc, "R_{c} = TP_{c} / (TP_{c} + FN_{c})", 5)
    add_formula(doc, "F1_{c} = 2P_{c}R_{c} / (P_{c} + R_{c})", 6)

    add_h(doc, 2, "4.2 四种有监督模型的总体对比")
    add_body(doc, "表 4 汇总了四种模型在 10000 张测试集上的整体结果，图 3 左侧为对应的柱状对比。多层感知机（MLP）表现最好，测试准确率 {0}%、宏平均 F1 为 {1}；逻辑回归次之，准确率 {2}%、宏平均 F1 为 {3}；线性 SVM 为 {4}% 和 {5}；随机森林最低，为 {6}% 和 {7}。四种模型的精确率与召回率都相差很小（不超过 0.5 个百分点），说明在类别均衡的测试集上模型没有明显偏向某一类。".format(
        pct(cls.loc["mlp", "accuracy"]), f'{cls.loc["mlp", "macro_f1"]:.4f}',
        pct(cls.loc["logistic_regression", "accuracy"]), f'{cls.loc["logistic_regression", "macro_f1"]:.4f}',
        pct(cls.loc["linear_svm", "accuracy"]), f'{cls.loc["linear_svm", "macro_f1"]:.4f}',
        pct(cls.loc["random_forest", "accuracy"]), f'{cls.loc["random_forest", "macro_f1"]:.4f}'))
    add_table(doc, "表4  四种有监督模型在测试集上的总体性能",
              ["模型", "准确率/%", "宏平均精确率/%", "宏平均召回率/%", "宏平均 F1/%", "训练时间/s", "测试时间/s"],
              [[name,
                pct(cls.loc[k, "accuracy"]), pct(cls.loc[k, "macro_precision"]),
                pct(cls.loc[k, "macro_recall"]), pct(cls.loc[k, "macro_f1"]),
                f'{cls.loc[k, "train_time_s"]:.1f}', f'{cls.loc[k, "test_time_s"]:.2f}']
               for k, name in [("logistic_regression", "逻辑回归"), ("linear_svm", "线性 SVM"),
                               ("random_forest", "随机森林"), ("mlp", "MLP（256,128）")]],
              [3.3, 2.2, 2.3, 2.3, 2.2, 2.0, 1.9],
              ["left", "right", "right", "right", "right", "right", "right"],
              note="注：训练时间为在 45000 张训练子集上拟合模型的时间；测试时间为对 10000 张测试图像预测的时间。")

    add_body(doc, "从训练开销看，逻辑回归训练只需 {0} s，线性 SVM 用时 {1} s，随机森林 300 棵树用时 {2} s，MLP 逐 epoch 训练并在第 12 个 epoch 触发早停，总共只用了 {3} s。MLP 训练时间最短而准确率最高，说明在这份 756 维特征上，特征之间的非线性组合带来的收益远大于单纯的线性划分。".format(
        f'{cls.loc["logistic_regression", "train_time_s"]:.1f}', f'{cls.loc["linear_svm", "train_time_s"]:.1f}',
        f'{cls.loc["random_forest", "train_time_s"]:.1f}', f'{cls.loc["mlp", "train_time_s"]:.1f}'))
    add_body(doc, "随机森林在四种模型中最低（{0}%），原因与 3.3 节的分析一致：它每次分裂只在一个特征上取阈值，而 HOG 与颜色直方图的各维取值连续、语义相近，300 棵深树在 45000 个训练样本上很容易记住噪声。后文的学习曲线也印证了这一点：训练样本从 4500 增加到 45000 时，随机森林的验证准确率只从 49.74% 提高到 56.50%，增幅是四种模型中最小的。".format(pct(cls.loc["random_forest", "accuracy"])))
    add_figure(doc, "fig03_model_comparison.png", "图3  四种有监督模型的测试集表现与无监督 KMeans 指标对比", 15.5)

    add_h(doc, 2, "4.3 分类报告：各类别的表现差异")
    add_body(doc, "表 5 列出四种模型在 10 个类别上的 F1 分数（完整分类报告的精确率、召回率见 05_结果表格/report_*.csv）。类别之间的难度差异很明显：汽车、船、卡车、青蛙、飞机、马这几个类别的 F1 普遍较高，MLP 在汽车、船、卡车、青蛙上分别达到 {0}、{1}、{2}、{3}；而猫、狗、鸟、鹿四个类别明显偏低，MLP 在猫、狗、鸟、鹿上的 F1 只有 {4}、{5}、{6}、{7}。".format(
        f'{rep["mlp"].loc["automobile", "f1-score"]:.3f}', f'{rep["mlp"].loc["ship", "f1-score"]:.3f}',
        f'{rep["mlp"].loc["truck", "f1-score"]:.3f}', f'{rep["mlp"].loc["frog", "f1-score"]:.3f}',
        f'{rep["mlp"].loc["cat", "f1-score"]:.3f}', f'{rep["mlp"].loc["dog", "f1-score"]:.3f}',
        f'{rep["mlp"].loc["bird", "f1-score"]:.3f}', f'{rep["mlp"].loc["deer", "f1-score"]:.3f}'))
    add_body(doc, "以表现最好的 MLP 为例，马的精确率为 {0}、召回率为 {1}，狗为 {2} 和 {3}，这两类的精确率明显高于召回率，说明模型在犹豫时更倾向于把样本判成别的类别；青蛙则相反，召回率 {4} 高于精确率 {5}，说明有较多其他类别的样本被误判成青蛙。".format(
        f'{rep["mlp"].loc["horse", "precision"]:.3f}', f'{rep["mlp"].loc["horse", "recall"]:.3f}',
        f'{rep["mlp"].loc["dog", "precision"]:.3f}', f'{rep["mlp"].loc["dog", "recall"]:.3f}',
        f'{rep["mlp"].loc["frog", "recall"]:.3f}', f'{rep["mlp"].loc["frog", "precision"]:.3f}'))
    add_table(doc, "表5  四种模型在 10 个类别上的 F1 分数",
              ["类别", "逻辑回归", "线性 SVM", "随机森林", "MLP"],
              [[LABEL_CN[i], f'{rep["logistic_regression"].loc[LABEL_EN[i], "f1-score"]:.3f}',
                f'{rep["linear_svm"].loc[LABEL_EN[i], "f1-score"]:.3f}',
                f'{rep["random_forest"].loc[LABEL_EN[i], "f1-score"]:.3f}',
                f'{rep["mlp"].loc[LABEL_EN[i], "f1-score"]:.3f}'] for i in range(10)]
              + [["宏平均"] + [f'{rep[k].loc["macro avg", "f1-score"]:.3f}' for k in
                               ["logistic_regression", "linear_svm", "random_forest", "mlp"]]],
              [3.2, 3.2, 3.2, 3.2, 3.2],
              ["center", "right", "right", "right", "right"])

    add_h(doc, 2, "4.4 混淆矩阵分析")
    add_body(doc, "图 4～图 7 是四种模型在测试集上的混淆矩阵，每行按真实类别归一化为百分比，对角线元素即各类的召回率。四种模型的高频混淆对高度一致，主要有四组。")
    add_body(doc, "第一组是猫与狗互混，这是最主要的错误来源。逻辑回归把 {0}% 的猫判成狗、{1}% 的狗判成猫；线性 SVM 为 {2}% 与 {3}%；随机森林为 {4}% 与 {5}%；MLP 为 {6}% 与 {7}%。第二组是鸟与鹿、鹿与青蛙：鸟和鹿常出现在草地或树林背景中，目标较小、轮廓相近；鹿与青蛙的颜色分布（棕黄与绿色）在 32×32 分辨率下也容易混淆，随机森林有 {8}% 的鹿被判成青蛙。第三组是飞机与船：两者常以大面积的蓝色天空或海面为背景，颜色直方图几乎相同，线性模型把 {9}% 的飞机判成船。第四组是卡车与汽车，同属车辆，形状与颜色接近，随机森林把 {10}% 的卡车判成汽车。".format(
        *(f'{cms["logistic_regression"].loc["cat", "dog"] / cms["logistic_regression"].loc["cat"].sum() * 100:.1f}',
          f'{cms["logistic_regression"].loc["dog", "cat"] / cms["logistic_regression"].loc["dog"].sum() * 100:.1f}',
          f'{cms["linear_svm"].loc["cat", "dog"] / cms["linear_svm"].loc["cat"].sum() * 100:.1f}',
          f'{cms["linear_svm"].loc["dog", "cat"] / cms["linear_svm"].loc["dog"].sum() * 100:.1f}',
          f'{cms["random_forest"].loc["cat", "dog"] / cms["random_forest"].loc["cat"].sum() * 100:.1f}',
          f'{cms["random_forest"].loc["dog", "cat"] / cms["random_forest"].loc["dog"].sum() * 100:.1f}',
          f'{cms["mlp"].loc["cat", "dog"] / cms["mlp"].loc["cat"].sum() * 100:.1f}',
          f'{cms["mlp"].loc["dog", "cat"] / cms["mlp"].loc["dog"].sum() * 100:.1f}',
          f'{cms["random_forest"].loc["deer", "frog"] / cms["random_forest"].loc["deer"].sum() * 100:.1f}',
          f'{cms["logistic_regression"].loc["airplane", "ship"] / cms["logistic_regression"].loc["airplane"].sum() * 100:.1f}',
          f'{cms["random_forest"].loc["truck", "automobile"] / cms["random_forest"].loc["truck"].sum() * 100:.1f}')))
    add_body(doc, "猫的召回率在四种模型中都是最低的（逻辑回归 40.0%、线性 SVM 31.9%、随机森林 27.2%、MLP 49.5%），而青蛙的召回率普遍偏高（MLP 达到 79.8%）。这说明在 756 维手工特征下，模型主要依靠背景颜色和大致轮廓做判断，对动物面部、纹理等细节没有感知能力，遇到颜色斑驳、姿态多变的猫和狗时只能依赖“周围是不是草地、天空”这类线索。")
    add_figure(doc, "fig04_confusion_logistic_regression.png", "图4  逻辑回归在测试集上的混淆矩阵", 11.8)
    add_figure(doc, "fig05_confusion_linear_svm.png", "图5  线性 SVM 在测试集上的混淆矩阵", 11.8)
    add_figure(doc, "fig06_confusion_random_forest.png", "图6  随机森林在测试集上的混淆矩阵", 11.8)
    add_figure(doc, "fig07_confusion_mlp.png", "图7  MLP 在测试集上的混淆矩阵", 11.8)

    add_h(doc, 2, "4.5 MLP 的训练过程")
    h = R["mlp_hist"]
    add_body(doc, "图 8 给出 MLP 每个 epoch 的训练/验证损失与准确率。第 1 个 epoch 结束时训练准确率 {0}、验证准确率 {1}；验证准确率在第 {2} 个 epoch 达到最高 {3}%，此时验证损失 {4}（验证损失最低出现在第 {5} 个 epoch，为 {6}）。此后训练准确率一路升到第 {7} 个 epoch 的 {8}%，训练损失降到 {9}，而验证损失从 1.03 持续上升到 {10}，验证准确率在 64% 附近徘徊。".format(
        pct(h.loc[0, "train_acc"]), pct(h.loc[0, "val_acc"]), int(h.loc[h["val_acc"].idxmax(), "epoch"]),
        pct(h["val_acc"].max()), f'{h.loc[h["val_acc"].idxmax(), "val_loss"]:.4f}',
        int(h.loc[h["val_loss"].idxmin(), "epoch"]), f'{h["val_loss"].min():.4f}',
        int(h.loc[len(h) - 1, "epoch"]), pct(h.loc[len(h) - 1, "train_acc"]),
        f'{h.loc[len(h) - 1, "train_loss"]:.4f}', f'{h.loc[len(h) - 1, "val_loss"]:.4f}'))
    add_body(doc, "训练在连续 8 个 epoch 验证准确率没有提高后于第 12 个 epoch 触发早停，程序恢复了第 4 个 epoch 的权重，在测试集上得到 65.49% 的准确率。训练损失快速下降、验证损失转为上升，是典型的过拟合：756 维特征配合 256-128 的网络容量足以把 45000 个训练样本几乎全部记住，但泛化能力在第 4 个 epoch 之后就没有再提升。这也提示后续优化可以从增强正则（增大 L2 系数 α）和扩大有效训练样本入手。")
    add_figure(doc, "fig08_mlp_training_curve.png", "图8  MLP 训练与验证的损失、准确率变化曲线（虚线为最优 epoch=4）", 15.5)

    add_h(doc, 2, "4.6 无监督聚类对照")
    add_body(doc, "按 3.5 节的设置，在 756 维标准化特征的 PCA 50 维表示上运行 KMeans（k=10），测试集上的聚类指标如表 6 所示：聚类 ACC 为 {0}%、纯度 {1}%，ARI 只有 {2}、NMI 为 {3}，轮廓系数 {4}。作为对照，随机给 10000 张图分配 10 个簇的聚类准确率约为 10%，KMeans 的 26% 说明特征中存在微弱的类别结构，但远不足以支撑无监督识别。".format(
        pct(km["clustering_acc"]), pct(km["purity"]), f'{km["ari"]:.4f}', f'{km["nmi"]:.4f}', f'{km["silhouette"]:.4f}'))
    add_table(doc, "表6  无监督 KMeans（PCA 50 维）在测试集上的聚类指标",
              ["指标", "含义", "数值"],
              [["PCA 降维维数", "756 维标准化特征降到 50 维", "50"],
               ["累计解释方差比", "前 50 个主成分保留的方差比例", pct(km["pca_explained_var"]) + "%"],
               ["聚类 ACC", "匈牙利算法匹配后的准确率", pct(km["clustering_acc"]) + "%"],
               ["纯度 Purity", "各簇多数类占比之和", pct(km["purity"]) + "%"],
               ["ARI", "调整兰德指数，随机划分为 0", f'{km["ari"]:.4f}'],
               ["NMI", "归一化互信息", f'{km["nmi"]:.4f}'],
               ["轮廓系数", "簇内紧凑度与簇间分离度", f'{km["silhouette"]:.4f}']],
              [3.6, 8.4, 4.0], ["center", "left", "right"])
    add_body(doc, "图 9 把测试集分层抽样的 3000 张图用 t-SNE 降到二维：左图按真实类别着色，十个类别的点几乎均匀混在一起，没有形成独立的团簇；右图按 KMeans 的簇着色，簇的形状清晰，但对应到左图看，划分依据是背景色调（大片绿、大片蓝、灰白）而不是物体类别。轮廓系数只有 0.043，也说明簇与簇之间没有明显间隔。因此在本实验的特征与距离度量下，无监督聚类无法学到语义类别，有监督方法 60%～65% 的准确率来自标签提供的监督信息。")
    add_figure(doc, "fig09_kmeans_tsne.png", "图9  KMeans 聚类结果与真实类别的 t-SNE 可视化对比（3000 张测试样本）", 15.5)

    add_h(doc, 2, "4.7 学习曲线")
    lc = R["lc"]
    lc_piv = lc.pivot(index="model", columns="train_size", values="val_acc")
    add_body(doc, "为观察样本量对模型的影响，在 4500、13500、27000、45000 四个训练子集上分别重新训练四种模型，验证集准确率如图 10 所示（模型参数与 3 节一致，未使用早停，MLP 固定训练 20 个 epoch）。四个模型的验证准确率都随样本量增加而上升：MLP 从 {0}% 升到 {1}%，逻辑回归从 {2}% 升到 {3}%，线性 SVM 从 {4}% 升到 {5}%，随机森林从 {6}% 升到 {7}%。".format(
        pct(lc_piv.loc["MLP", 4500]), pct(lc_piv.loc["MLP", 45000]),
        pct(lc_piv.loc["逻辑回归", 4500]), pct(lc_piv.loc["逻辑回归", 45000]),
        pct(lc_piv.loc["线性SVM", 4500]), pct(lc_piv.loc["线性SVM", 45000]),
        pct(lc_piv.loc["随机森林", 4500]), pct(lc_piv.loc["随机森林", 45000])))
    add_body(doc, "从曲线形状看，4500 张样本时四种模型的差距不大（随机森林 49.74% 甚至高于逻辑回归的 45.46%）；样本量增加到 45000 张后，MLP 和两种线性模型的优势逐渐拉开，而随机森林在 27000 张之后基本进入平台期（54.64%→56.50%）。所有曲线在 45000 张时仍有上升趋势但斜率已明显变缓，说明在 756 维手工特征的框架下，继续增加训练数据只能带来有限的提升，特征表达才是主要的瓶颈。")
    add_figure(doc, "fig10_learning_curves.png", "图10  四种有监督模型的学习曲线（验证集 5000 张）", 13.5)


# ==========================================================================
# 第五章：最优模型优化
# ==========================================================================
def chapter5(doc, R):
    feat = R["feat"]
    grid = R["grid"]
    cfg = R["opt_cfg"]
    rep_opt = R["reports"]["optimized_mlp"]
    cm_opt = R["cms"]["optimized_mlp"]
    hist = R["opt_hist"]

    add_h(doc, 1, "5 基础题：最优模型的优化")
    add_h(doc, 2, "5.1 优化思路")
    add_body(doc, "基础题中 MLP 的测试准确率最高（{0}%，验证集 {1}%），因此选它作为优化对象。优化围绕三个方向展开：一是特征层面，比较不同特征组合、PCA 降维、SelectKBest 特征选择以及原始像素输入，判断 756 维特征是否还有压缩或替换的空间；二是模型层面，对隐藏层结构和 L2 正则系数 α 做网格搜索，再在最优组合上细化学习率与批大小；三是数据层面，把训练图像水平翻转后重新提取特征，将训练样本从 45000 扩充到 90000。每个方案的取舍都以 5000 张验证集准确率为依据，测试集只在最后评估一次。".format(
        pct(cfg["baseline_test_acc"]), pct(0.6528)))

    add_h(doc, 2, "5.2 特征方案对比")
    add_body(doc, "表 7 与图 11 是 10 种特征方案在相同 MLP 配置（hidden=(256,128)、α=1e-4、lr=1e-3、batch=256）下的结果。单独使用 HOG 时测试准确率为 {0}%，单独使用全局颜色直方图只有 {1}%，两者拼接后提高到 {2}%，再加入 384 维空间网格颜色特征后达到 {3}%，是十种方案中最高的，这说明轮廓、整体色调和颜色的空间分布三类信息确实互补。".format(
        pct(feat.loc[0, "test_acc"]), pct(feat.loc[1, "test_acc"]), pct(feat.loc[2, "test_acc"]), pct(feat.loc[3, "test_acc"])))
    add_body(doc, "降维与特征选择没有带来提升。PCA 保留 256 个主成分时累计解释方差为 {0}%，但测试准确率降到 {1}%；降到 128 维和 64 维后分别为 {2}% 和 {3}%。原因是 PCA 保留的是方差最大的方向，而方差大并不等于对类别判别有用，前几个主成分往往与整体亮度、背景色调相关。SelectKBest 按单特征与标签的方差分析 F 值选特征，取 500 维时测试准确率 {4}%，与保留全部 756 维的 {5}% 接近，取 300 维时降到 {6}%。直接把 3072 维原始像素（除以 255 归一化）输入 MLP 的效果最差，只有 {7}%，说明没有空间结构先验的浅层全连接网络很难从原始像素中学到有效的表示。".format(
        pct(cfg["pca256_explained_var"]), pct(feat.loc[4, "test_acc"]), pct(feat.loc[5, "test_acc"]),
        pct(feat.loc[6, "test_acc"]), pct(feat.loc[8, "test_acc"]), pct(feat.loc[3, "test_acc"]),
        pct(feat.loc[7, "test_acc"]), pct(feat.loc[9, "test_acc"])))
    add_body(doc, "综合来看，756 维组合特征在这套特征中已经是最优方案，验证准确率 {0}% 略高于 SelectKBest(500) 的 {1}%，因此后续优化保持 756 维特征不变，把重点转向超参数与训练样本。".format(
        pct(feat.loc[3, "val_acc"]), pct(feat.loc[8, "val_acc"])))
    rows = [[r["feature_scheme"], str(int(r["dim"])), pct(r["val_acc"]), pct(r["test_acc"]),
             str(int(r["best_epoch"])), f'{r["time_s"]:.1f}'] for _, r in feat.iterrows()]
    add_table(doc, "表7  不同特征方案下 MLP 的验证与测试准确率",
              ["特征方案", "维度", "验证准确率/%", "测试准确率/%", "最优轮次", "训练时间/s"],
              rows, [6.2, 1.5, 2.3, 2.3, 1.7, 2.0],
              ["left", "right", "right", "right", "center", "right"],
              note="注：各方案使用相同的 MLP 结构（256,128）、α=1e-4、lr=1e-3、batch=256 与早停规则。")
    add_figure(doc, "fig11_feature_ablation.png", "图11  不同特征方案下 MLP 的验证准确率对比（按验证准确率排序）", 14.5)

    add_h(doc, 2, "5.3 超参数搜索")
    add_body(doc, "第一轮固定 lr=1e-3、batch=256，对 4 种隐藏层结构 × 3 个 α 值共 12 种组合做网格搜索，结果如表 8 与图 12 所示。隐藏层从 (128,64) 加到 (256,128) 时，验证准确率从 64.6%～65.1% 提高到 65.3%～65.5%；继续加宽到 (512,256) 后提升最明显，α=1e-4、0.01、0.1 分别达到 {0}%、{1}% 和 {2}%。三层结构 (512,256,128) 没有更好（{3}%～{4}%），训练时间却明显增加，说明在 756 维输入上两层隐藏层已经足够。".format(
        pct(grid.loc[6, "val_acc"]), pct(grid.loc[7, "val_acc"]), pct(grid.loc[8, "val_acc"]),
        pct(grid.loc[9, "val_acc"]), pct(grid.loc[11, "val_acc"])))
    add_body(doc, "正则系数的影响与网络容量有关。小网络 (128,64) 对 α 不敏感（64.62%～65.08%）；大网络 (512,256) 中 α=0.01 的验证准确率 {0}% 明显高于 α=1e-4 的 {1}% 和 α=0.1 的 {2}%。α 太小（1e-4）时网络在第 10 个 epoch 就达到最优，验证准确率 66.92%，随后开始过拟合；α 增大到 0.01 后，模型一直训练到第 35 个 epoch 才有最优结果，验证准确率提高到 {0}%；α 继续增大到 0.1 时正则过强，第 5 个 epoch 就停止提升（66.74%）。".format(
        pct(grid.loc[7, "val_acc"]), pct(grid.loc[6, "val_acc"]), pct(grid.loc[8, "val_acc"])))
    add_body(doc, "第二轮在第一轮最优组合 hidden=(512,256)、α=0.01 上细化学习率与批大小：学习率 5e-4 的验证准确率为 {0}%（最优 epoch 18），2e-3 为 {1}%（最优 epoch 3），批大小 128 为 {2}%；都不如 lr=1e-3、batch=256 的 {3}%。因此最终超参数确定为 hidden=(512,256)、α=0.01、lr=1e-3、batch=256，对应测试准确率 {4}%、宏平均 F1 {5}。".format(
        pct(grid.loc[12, "val_acc"]), pct(grid.loc[13, "val_acc"]), pct(grid.loc[14, "val_acc"]),
        pct(grid.loc[7, "val_acc"]), pct(grid.loc[7, "test_acc"]), f'{grid.loc[7, "test_acc"]:.4f}'))
    g_rows = [[r["hidden"], f'{r["alpha"]:g}', f'{r["lr"]:g}', f'{int(r["batch"])}',
               pct(r["val_acc"]), pct(r["test_acc"]), str(int(r["best_epoch"])), f'{r["time_s"]:.1f}']
              for _, r in grid.iterrows()]
    add_table(doc, "表8  MLP 超参数搜索结果（前 12 行为网格搜索，后 3 行为细化实验）",
              ["隐藏层结构", "α", "学习率", "批大小", "验证准确率/%", "测试准确率/%", "最优轮次", "训练时间/s"],
              g_rows, [3.1, 1.5, 1.7, 1.6, 2.3, 2.3, 1.6, 1.9],
              ["center", "right", "right", "right", "right", "right", "center", "right"])
    add_figure(doc, "fig12_hyperparam_search.png", "图12  隐藏层结构与正则系数 α 的验证准确率热力图（验证集 5000 张）", 13.0)

    add_h(doc, 2, "5.4 水平翻转数据增强")
    add_body(doc, "CIFAR-10 的物体类别对水平翻转不敏感，左右翻转后的图像仍属于同一类别。本实验把 45000 张训练图逐张左右翻转，重新提取 756 维特征，与原特征拼接成 90000 个训练样本（标签不变），验证集和测试集保持原样。")
    add_body(doc, "在基线超参（256,128、α=1e-4）下，加入翻转样本把验证准确率从 65.28% 提高到 {0}%，测试准确率从 65.49% 提高到 {1}%，提升了 {2} 个百分点，这是本次优化中最直接的增益之一。但在最优超参（512,256、α=0.01）下，翻转增强的验证准确率为 {3}%、测试准确率 {4}%，与不加增强的 {5}% 和 {6}% 基本持平（验证准确率还低 0.12 个百分点）。".format(
        pct(R["opt_sum"].loc[3, "val_acc"]), pct(R["opt_sum"].loc[3, "test_acc"]),
        f'{(R["opt_sum"].loc[3, "test_acc"] - R["opt_sum"].loc[0, "test_acc"]) * 100:.2f}',
        pct(R["opt_sum"].loc[4, "val_acc"]), pct(R["opt_sum"].loc[4, "test_acc"]),
        pct(R["opt_sum"].loc[2, "val_acc"]), pct(R["opt_sum"].loc[2, "test_acc"])))
    add_body(doc, "这一现象可以这样理解：小网络容量不足，训练样本翻倍相当于提供了更多约束，因此增益明显；当网络加宽、L2 正则增强后，模型的拟合能力已被限制在合适范围内，此时限制性能的主要因素是 756 维手工特征本身的信息量，再增加同类样本并不能让特征变得更有判别力。按验证集准确率取优的规则（{0}% > {1}%），最终模型选择不带增强的最优超参方案。".format(
        pct(R["opt_sum"].loc[2, "val_acc"]), pct(R["opt_sum"].loc[4, "val_acc"])))

    add_h(doc, 2, "5.5 优化结果汇总")
    add_body(doc, "优化过程汇总于表 9。最终模型的测试准确率从 {0}% 提升到 {1}%，提高 {2} 个百分点；宏平均 F1 从 {3} 提高到 {4}，宏平均精确率 {5}、宏平均召回率 {6}。图 13 是优化前后的对比，图 14 是优化后 MLP 的混淆矩阵，图 15 是最终模型的训练曲线。".format(
        pct(cfg["baseline_test_acc"]), pct(cfg["final_test_acc"]),
        f'{(cfg["final_test_acc"] - cfg["baseline_test_acc"]) * 100:.2f}',
        f'{cfg["baseline_macro_f1"]:.4f}', f'{cfg["final_macro_f1"]:.4f}',
        f'{cfg["final_macro_precision"]:.4f}', f'{cfg["final_macro_recall"]:.4f}'))
    opt_rows = [
        ["0. 基线 MLP", "756 维特征，hidden=(256,128)，α=1e-4，lr=1e-3，batch=256", "—", pct(cfg["baseline_test_acc"])],
        ["1. 特征方案对比", "10 种方案中 756 维组合特征的验证准确率最高", pct(feat["val_acc"].max()), "—"],
        ["2. 超参数搜索最优", "hidden=(512,256)，α=0.01，lr=1e-3，batch=256", pct(cfg["final_val_acc"]), pct(cfg["final_test_acc"])],
        ["3. 基线超参 + 翻转增强", "训练样本 45000→90000", pct(R["opt_sum"].loc[3, "val_acc"]), pct(R["opt_sum"].loc[3, "test_acc"])],
        ["4. 最优超参 + 翻转增强", "训练样本 45000→90000", pct(R["opt_sum"].loc[4, "val_acc"]), pct(R["opt_sum"].loc[4, "test_acc"])],
        ["5. 最终模型（第 2 行）", "按验证集准确率最高选取", pct(cfg["final_val_acc"]), pct(cfg["final_test_acc"])],
    ]
    add_table(doc, "表9  基础题 MLP 的优化过程汇总",
              ["步骤", "方案说明", "验证准确率/%", "测试准确率/%"],
              opt_rows, [3.8, 7.4, 2.4, 2.4],
              ["left", "left", "right", "right"])
    add_figure(doc, "fig13_opt_before_after.png", "图13  优化前后 MLP 在测试集上的准确率与宏平均 F1 对比", 11.5)
    add_figure(doc, "fig14_opt_confusion_mlp.png", "图14  优化后 MLP 在测试集上的混淆矩阵", 11.8)
    add_figure(doc, "fig15_opt_training_curve.png", "图15  优化后 MLP 的训练与验证曲线（虚线为最优 epoch=35）", 15.5)

    add_body(doc, "优化后的混淆矩阵（图 14）与基线 MLP 的结构相似，但错误更集中：猫→狗 {0}%、狗→猫 {1}%，其余混淆对的比例大多降到 10% 以下（鹿→鸟 {2}%、鸟→鹿 {3}%、飞机→船 {4}%）。各类召回率分别为：飞机 {5}%、汽车 {6}%、鸟 {7}%、猫 {8}%、鹿 {9}%、狗 {10}%、青蛙 {11}%、马 {12}%、船 {13}%、卡车 {14}%，提升覆盖了绝大多数类别，猫仍然是最难的一类。".format(
        f'{cm_opt.loc["cat", "dog"] / cm_opt.loc["cat"].sum() * 100:.1f}',
        f'{cm_opt.loc["dog", "cat"] / cm_opt.loc["dog"].sum() * 100:.1f}',
        f'{cm_opt.loc["deer", "bird"] / cm_opt.loc["deer"].sum() * 100:.1f}',
        f'{cm_opt.loc["bird", "deer"] / cm_opt.loc["bird"].sum() * 100:.1f}',
        f'{cm_opt.loc["airplane", "ship"] / cm_opt.loc["airplane"].sum() * 100:.1f}',
        *[f'{cm_opt.loc[c].iloc[i] / cm_opt.loc[c].sum() * 100:.1f}' for i, c in enumerate(LABEL_EN)]))
    h_opt = R["opt_hist"]
    add_body(doc, "从图 15 的训练曲线看，α=0.01 的 L2 正则并没有完全消除过拟合：训练准确率在第 20 个 epoch 达到 {0}%，验证损失在第 {1} 个 epoch 降到最低 {2} 后持续上升，第 {3} 个 epoch 达到最大值 {4}，之后缓慢回落到 {5}，而验证准确率仍在提高（第 {6} 个 epoch 达到最高 {7}%）。验证损失上升而准确率不降，说明模型对训练样本的预测越来越“自信”，错分样本被赋予高置信度使交叉熵变大，但类别之间的排序并没有变差。若要继续提升，可以考虑 Dropout、标签平滑，或改用能直接学习图像特征的卷积网络，这正是附加题的出发点。".format(
        pct(h_opt.loc[19, "train_acc"]),
        int(h_opt.loc[h_opt["val_loss"].idxmin(), "epoch"]), f'{h_opt["val_loss"].min():.3f}',
        int(h_opt.loc[h_opt["val_loss"].idxmax(), "epoch"]), f'{h_opt["val_loss"].max():.3f}',
        f'{h_opt.loc[len(h_opt) - 1, "val_loss"]:.3f}',
        int(h_opt["val_acc"].idxmax() + 1), pct(h_opt["val_acc"].max())))


# ==========================================================================
# 第六章：附加题——卷积神经网络
# ==========================================================================
def chapter6(doc, R):
    cs = R["cnn_summary"].set_index("mode")
    cfg = R["cnn_cfg"]
    rep = R["cnn_reports"]["optimized"]
    cm = R["cnn_cms"]["optimized"]
    hists = R["cnn_hists"]
    rep_mlp = R["reports"]["optimized_mlp"]
    cm_mlp = R["cms"]["optimized_mlp"]
    modes = ["baseline", "bn", "bn_aug", "optimized"]
    sfx = {m: cs.loc[m, "name_cn"] for m in modes}
    tb, tbn, taug, topt = [cs.loc[m, "test_acc"] for m in modes]
    vb, vbn, vaug, vopt = [cs.loc[m, "best_val_acc"] for m in modes]
    e_b, e_bn, e_aug, e_opt = [cs.loc[m, "train_time_s"] / cs.loc[m, "epochs"] for m in modes]

    add_h(doc, 1, "6 附加题：基于卷积神经网络的图像分类")
    add_h(doc, 2, "6.1 网络结构与训练设置")
    add_body(doc, "基础题的实验表明，手工特征配合浅层全连接模型只能把准确率做到 {0}% 左右，想继续提升必须让模型自己从像素中学习特征。本节使用 PyTorch 搭建一个小型卷积神经网络（下称 SmallCNN），在完全相同的数据划分（45000 张训练、5000 张验证、10000 张测试）上从零开始训练，不使用任何预训练权重。".format(
        pct(R["opt_cfg"]["final_test_acc"])))
    add_body(doc, "SmallCNN 的结构如图 16 所示，由 3 个卷积块和 2 层全连接组成。每个卷积块包含一个 3×3 卷积（通道数依次为 32、64、128，填充 1 保持特征图尺寸不变）、ReLU 激活和 2×2 最大池化，特征图边长从 32 依次降到 16、8、4；第三个卷积块的输出为 128×4×4=2048 维，展平后接 256 维隐藏层（ReLU）和 10 维输出层，经 Softmax 得到 10 个类别的概率。基线配置共有约 {0} 万个可训练参数，其中 2048×256 的全连接层占了大部分。".format(
        f'{cs.loc["baseline", "n_params"] / 1e4:.0f}'))
    add_body(doc, "图像在送入网络前按训练集逐通道的均值 (0.4914, 0.4822, 0.4465) 与标准差 (0.2470, 0.2435, 0.2616) 做标准化，这两个数值是 CIFAR-10 训练集上常用的统计量。优化器统一使用 Adam（学习率 1e-3，批大小 128），损失函数为交叉熵。为了看清每一项改进带来的作用，实验按“逐步加码”的方式设置了四个配置：bn 只在基线 CNN 的每个卷积后加入 BatchNorm；bn_aug 在 bn 的基础上对训练图像做随机裁剪与水平翻转；optimized 在 bn_aug 的基础上再加入 Dropout、权重衰减、余弦退火学习率和标签平滑，并把训练轮数增加到 25。四个配置的网络结构与超参数如表 10 所示。")

    def yn(b):
        return "是" if b else "—"

    rows10 = []
    for m in modes:
        c = cfg[m]
        rows10.append([sfx[m], yn(c["use_bn"]), yn(c["augment"]),
                       "0.3" if c["dropout"] else "—",
                       "5×10^{-4}" if c["weight_decay"] else "—",
                       yn(c["cosine"]), "0.1" if c["label_smoothing"] else "—",
                       str(int(c["epochs"]))])
    add_table(doc, "表10  附加题四个 CNN 配置的超参数设置",
              ["配置", "BN", "数据增强", "Dropout", "权重衰减", "余弦退火", "标签平滑", "训练轮数"],
              rows10, [3.9, 1.1, 1.5, 1.3, 1.5, 1.5, 1.3, 1.4],
              ["left", "center", "center", "center", "center", "center", "center", "center"],
              note="注：四个配置均使用 Adam 优化器、学习率 1e-3、批大小 128；数据增强为 4 像素反射填充后随机裁剪 32×32，并以 0.5 的概率水平翻转；余弦退火在 25 轮内把学习率从 1e-3 按余弦曲线降到 0。")
    add_figure(doc, "fig16_cnn_architecture.png", "图16  优化后 SmallCNN 的网络结构示意图", 15.8)

    add_body(doc, "四个配置使用相同的随机种子（42）和相同的数据划分，每轮训练结束后在 5000 张验证集上评估，训练结束后恢复验证准确率最高那一轮的权重，再在 10000 张测试集上评估一次。表 11 汇总了四个配置的结果，图 17 是它们的训练与验证曲线，图 18 是测试准确率与宏平均 F1 的消融对比。")
    rows11 = [[sfx[m], str(int(cs.loc[m, "best_epoch"])), pct(cs.loc[m, "best_val_acc"]),
               pct(cs.loc[m, "test_acc"]), pct(cs.loc[m, "macro_precision"]),
               pct(cs.loc[m, "macro_recall"]), pct(cs.loc[m, "macro_f1"]),
               f'{cs.loc[m, "train_time_s"]:.0f}'] for m in modes]
    add_table(doc, "表11  四个 CNN 配置在验证集与测试集上的结果",
              ["配置", "最优轮次", "验证准确率/%", "测试准确率/%", "宏精确率/%", "宏召回率/%", "宏 F1/%", "训练时间/s"],
              rows11, [3.3, 1.4, 2.1, 2.1, 2.0, 2.0, 1.6, 1.6],
              ["left", "center", "right", "right", "right", "right", "right", "right"],
              note="注：训练时间为在 2 核 CPU 上训练全部轮次的总时间；最优轮次是验证准确率最高的一轮，测试准确率用该轮权重计算。")

    add_h(doc, 2, "6.2 逐步优化的消融分析")
    hb, hbn, haug, hopt = [hists[m] for m in modes]
    gap = lambda h: (h.iloc[-1]["train_acc"] - h.iloc[-1]["val_acc"]) * 100
    add_body(doc, "先看 BatchNorm 的作用。基线 CNN 训练 15 轮，验证准确率在第 {0} 轮达到最高 {1}%，测试准确率 {2}%；只加入 BN 后（配置 bn），验证准确率和测试准确率分别提高到 {3}% 和 {4}%，测试准确率提高了 {5:.2f} 个百分点。图 17 中，基线 CNN 的训练损失一路下降、训练准确率最终达到 {6}%，验证损失却在第 {7} 轮之后开始回升，训练与验证准确率相差 {8:.1f} 个百分点，是典型的过拟合；BN 在每一层把卷积输出按批标准化，第 1 轮的验证准确率就从基线的 {9}% 提高到 {10}%，15 轮后训练准确率为 {11}%，与验证准确率的差距缩小到 {12:.1f} 个百分点。".format(
        int(cs.loc["baseline", "best_epoch"]), pct(vb), pct(tb), pct(vbn), pct(tbn),
        (tbn - tb) * 100,
        pct(hb.iloc[-1]["train_acc"]), int(hb["val_loss"].idxmin()) + 1, gap(hb),
        pct(hb.iloc[0]["val_acc"]), pct(hbn.iloc[0]["val_acc"]),
        pct(hbn.iloc[-1]["train_acc"]), gap(hbn)))

    add_body(doc, "再在 BN 的基础上加入数据增强（配置 bn_aug）。训练时每张图像都先在四周反射填充 4 个像素，再随机裁剪回 32×32，并以 0.5 的概率左右翻转，验证与测试图像不做变换。测试准确率从 {0}% 提高到 {1}%，提升 {2:.2f} 个百分点。数据增强每轮给模型看的都是经过随机变换的图像，所以训练准确率降到 {3}%，但验证准确率升到 {4}%，训练与验证的差距缩小到 {5:.1f} 个百分点：增强没有提高模型的拟合能力，而是让模型不再能死记训练样本，从而把学到的规律推广到没见过的图像。".format(
        pct(tbn), pct(taug), (taug - tbn) * 100,
        pct(haug.iloc[-1]["train_acc"]), pct(vaug), gap(haug)))

    add_body(doc, "最后在 bn_aug 的基础上一起加入 Dropout(0.3)、权重衰减 5×10^{{-4}}、余弦退火与标签平滑 0.1，并把训练轮数由 15 增加到 25（配置 optimized）。测试准确率达到 {0}%，宏平均 F1 为 {1}，比 bn_aug 再提高 {2:.2f} 个百分点，比基线 CNN 累计提高 {3:.2f} 个百分点。这四项措施分别从不同角度限制过拟合、改善优化：Dropout 在训练时随机丢弃全连接层 30% 的神经元，迫使网络不依赖少数特征；权重衰减在损失中加入权重的 L2 惩罚，限制卷积核与全连接权重的数值大小；标签平滑把 one-hot 标签改成 (1-0.1) 的目标概率与 0.1 的均匀分布混合，防止模型对训练样本过度自信；余弦退火让学习率在 25 轮内从 1e-3 平滑降到 0，后期的小步长使验证准确率还能继续缓慢提高，最优轮次出现在第 {4} 轮。由于这四项措施是同时加入的，各自的单独贡献无法从这次实验里分离，只能看它们的整体效果。".format(
        pct(topt), f'{cs.loc["optimized", "macro_f1"]:.4f}', (topt - taug) * 100, (topt - tb) * 100,
        int(cs.loc["optimized", "best_epoch"])))

    add_body(doc, "表 11 的训练时间也值得注意：基线每轮约 {0:.0f} s，加入 BN 后每轮约 {1:.0f} s，bn_aug 每轮约 {2:.0f} s，优化后 CNN 25 轮共用 {3:.0f} s。在 2 核 CPU 上 BN 的前向与反向都要额外计算批次的均值与方差，数据增强也要在读取数据时做随机变换，所以单轮开销明显高于基线；但从表 11 的结果看，这些开销换来的准确率提升远大于把同样的时间用来训练基线 CNN。".format(
        e_b, e_bn, e_aug, cs.loc["optimized", "train_time_s"]))
    add_figure(doc, "fig17_cnn_training_curves.png", "图17  四个 CNN 配置的训练损失、验证损失、训练准确率与验证准确率曲线", 15.0)
    add_figure(doc, "fig18_cnn_ablation.png", "图18  CNN 逐步优化的消融实验（测试集 10000 张）", 14.0)

    add_h(doc, 2, "6.3 优化后 CNN 的分类结果")
    cls_names = [LABEL_EN[i] for i in range(10)]
    f1s = {c: rep.loc[c, "f1-score"] for c in cls_names}
    rec = {c: rep.loc[c, "recall"] for c in cls_names}
    prec = {c: rep.loc[c, "precision"] for c in cls_names}
    best3 = sorted(cls_names, key=lambda c: -f1s[c])[:5]
    top5_cn = "、".join(LABEL_CN[LABEL_EN.index(c)] for c in best3)
    better_cnt = sum(1 for c in cls_names if f1s[c] > rep_mlp.loc[c, "f1-score"])
    add_body(doc, "表 12 给出优化后 CNN 在 10 个类别上的精确率、召回率与 F1，最后一列同时列出优化后 MLP 的 F1 作为对照，图 19 是对应的混淆矩阵。优化后 CNN 的 F1 在{0}这五个类别上最高，介于 {1:.3f} 和 {2:.3f} 之间；猫和狗仍是 F1 最低的两个类别，分别为 {3:.3f} 和 {4:.3f}，相比优化后 MLP 的 {5:.3f} 和 {6:.3f} 分别提高了 {7:.3f} 和 {8:.3f}。在 10 个类别中，CNN 的 F1 有 {9} 个类别高于优化后 MLP，宏平均 F1 从 {10:.4f} 提高到 {11:.4f}。".format(
        top5_cn, f1s[best3[-1]], f1s[best3[0]],
        f1s["cat"], f1s["dog"], rep_mlp.loc["cat", "f1-score"], rep_mlp.loc["dog", "f1-score"],
        f1s["cat"] - rep_mlp.loc["cat", "f1-score"], f1s["dog"] - rep_mlp.loc["dog", "f1-score"],
        better_cnt, R["opt_cfg"]["final_macro_f1"], cs.loc["optimized", "macro_f1"]))
    rows12 = [[LABEL_CN[i], f'{prec[LABEL_EN[i]]:.3f}', f'{rec[LABEL_EN[i]]:.3f}',
               f'{f1s[LABEL_EN[i]]:.3f}', f'{rep_mlp.loc[LABEL_EN[i], "f1-score"]:.3f}'] for i in range(10)]
    rows12.append(["宏平均", f'{rep.loc["macro avg", "precision"]:.3f}', f'{rep.loc["macro avg", "recall"]:.3f}',
                   f'{rep.loc["macro avg", "f1-score"]:.3f}', f'{rep_mlp.loc["macro avg", "f1-score"]:.3f}'])
    add_table(doc, "表12  优化后 CNN 在 10 个类别上的分类结果（附优化后 MLP 的 F1 对照）",
              ["类别", "精确率", "召回率", "F1", "优化后 MLP 的 F1"],
              rows12, [2.8, 2.8, 2.8, 2.8, 3.4],
              ["center", "right", "right", "right", "right"])

    cmn = cm.div(cm.sum(axis=1), axis=0) * 100
    pairs = sorted([(cmn.loc[a, b], a, b) for i, a in enumerate(LABEL_EN)
                    for j, b in enumerate(LABEL_EN) if i != j], reverse=True)
    other = [(v, a, b) for v, a, b in pairs if {a, b} != {"cat", "dog"}][:3]
    p3 = "、".join(f"{LABEL_CN[LABEL_EN.index(a)]}→{LABEL_CN[LABEL_EN.index(b)]} {v:.1f}%"
                   for v, a, b in other)
    m2c = cm_mlp.loc["cat", "dog"] / cm_mlp.loc["cat"].sum() * 100
    d2c = cm_mlp.loc["dog", "cat"] / cm_mlp.loc["dog"].sum() * 100
    a2s = cm_mlp.loc["airplane", "ship"] / cm_mlp.loc["airplane"].sum() * 100
    add_body(doc, "从混淆矩阵看，优化后 CNN 最主要的错误仍然是猫与狗互混：{0}% 的猫被判成狗，{1}% 的狗被判成猫；其余比例较高的混淆对为 {2}。作为对照，优化后 MLP 的猫→狗、狗→猫、飞机→船分别为 {3}%、{4}% 和 {5}%，CNN 对应为 {6}%、{7}% 和 {8}%。这些高频混淆对与基础题的结论一致——猫和狗姿态多变、颜色相近，飞机和船常共享大片蓝色背景——但 CNN 的错误比例普遍更低，说明它从像素中学到了比颜色直方图更细的纹理和轮廓信息。".format(
        f'{cmn.loc["cat", "dog"]:.1f}', f'{cmn.loc["dog", "cat"]:.1f}', p3,
        f'{m2c:.1f}', f'{d2c:.1f}', f'{a2s:.1f}',
        f'{cmn.loc["cat", "dog"]:.1f}', f'{cmn.loc["dog", "cat"]:.1f}', f'{cmn.loc["airplane", "ship"]:.1f}'))
    add_figure(doc, "fig19_cnn_confusion_optimized.png", "图19  优化后 CNN 在测试集上的混淆矩阵（行归一化为百分比）", 11.8)
    add_body(doc, "图 20 从测试集的错误样本中随机抽取了 20 张，标出真实类别、预测类别与模型对预测类别的置信度。可以看到不少错例的目标很小、被遮挡，或主体颜色与背景接近（例如草地里的鹿、雪地里的狗），还有个别图像画质模糊，即使人眼也难以判断。32×32 的分辨率本身只保留了几百个像素的细节，这部分信息损失是任何模型都无法弥补的，剩余错误中相当一部分属于此类。")
    add_figure(doc, "fig20_cnn_misclassified.png", "图20  优化后 CNN 在测试集上的部分错例（随机抽取 20 张）", 14.0)

    add_h(doc, 2, "6.4 与经典方法的总体对比")
    cls = R["classical"].set_index("model_key")
    gbest = R["grid"]
    gmask = (gbest["hidden"] == "(512, 256)") & (np.isclose(gbest["alpha"], 0.01)) & \
            (np.isclose(gbest["lr"], 0.001)) & (gbest["batch"] == 256)
    mlp_opt_time = float(gbest.loc[gmask, "time_s"].iloc[0])
    rows13 = [
        ["逻辑回归", "756 维手工特征", pct(cls.loc["logistic_regression", "accuracy"]),
         f'{cls.loc["logistic_regression", "macro_f1"]:.4f}', f'{cls.loc["logistic_regression", "train_time_s"]:.1f}'],
        ["线性 SVM", "756 维手工特征", pct(cls.loc["linear_svm", "accuracy"]),
         f'{cls.loc["linear_svm", "macro_f1"]:.4f}', f'{cls.loc["linear_svm", "train_time_s"]:.1f}'],
        ["随机森林", "756 维手工特征", pct(cls.loc["random_forest", "accuracy"]),
         f'{cls.loc["random_forest", "macro_f1"]:.4f}', f'{cls.loc["random_forest", "train_time_s"]:.1f}'],
        ["MLP（基础）", "756 维手工特征", pct(cls.loc["mlp", "accuracy"]),
         f'{cls.loc["mlp", "macro_f1"]:.4f}', f'{cls.loc["mlp", "train_time_s"]:.1f}'],
        ["MLP（优化后）", "756 维手工特征", pct(R["opt_cfg"]["final_test_acc"]),
         f'{R["opt_cfg"]["final_macro_f1"]:.4f}', f'{mlp_opt_time:.1f}'],
        ["CNN（基线）", "32×32×3 原始像素", pct(tb), f'{cs.loc["baseline", "macro_f1"]:.4f}',
         f'{cs.loc["baseline", "train_time_s"]:.0f}'],
        ["CNN（优化后）", "32×32×3 原始像素", pct(topt), f'{cs.loc["optimized", "macro_f1"]:.4f}',
         f'{cs.loc["optimized", "train_time_s"]:.0f}'],
    ]
    add_body(doc, "表 13 把全文所有模型放在一起比较。优化后 CNN 的测试准确率为 {0}%，比优化后 MLP（{1}%）高 {2:.2f} 个百分点，比基础题中表现最好的单个经典模型 MLP（{3}%）高 {4:.2f} 个百分点；宏平均 F1 为 {5:.4f}，同样高于所有经典模型（最高的优化后 MLP 为 {6:.4f}）。".format(
        pct(topt), pct(R["opt_cfg"]["final_test_acc"]), (topt - R["opt_cfg"]["final_test_acc"]) * 100,
        pct(cls.loc["mlp", "accuracy"]), (topt - cls.loc["mlp", "accuracy"]) * 100,
        cs.loc["optimized", "macro_f1"], R["opt_cfg"]["final_macro_f1"]))
    add_table(doc, "表13  经典模型与卷积神经网络的总体对比",
              ["模型", "输入", "测试准确率/%", "宏平均 F1/%", "训练时间/s"],
              rows13, [3.6, 4.2, 2.6, 2.4, 2.4],
              ["left", "left", "right", "right", "right"],
              note="注：训练时间为在 2 核 CPU 上拟合模型的时间；CNN 为训练 15 轮（优化后 25 轮）的总时间，含每轮结束后的验证评估。")
    add_body(doc, "两者的代价同样明显：优化后 CNN 在 2 核 CPU 上训练 25 轮用了 {0:.0f} s（约 {1:.0f} 分钟），是优化后 MLP（{2:.1f} s）的 {3:.0f} 倍；而经典模型的优势在于训练快、对硬件要求低，逻辑回归 19 s 就能达到 60.44%。此外，CNN 的优势来自“端到端的表示学习”：卷积核的局部连接和权重共享天然适合图像，浅层卷积提取边缘与色块，深层卷积组合出纹理与部件形状，这些特征不需要人工设计。".format(
        cs.loc["optimized", "train_time_s"], cs.loc["optimized", "train_time_s"] / 60, mlp_opt_time,
        cs.loc["optimized", "train_time_s"] / mlp_opt_time))
    add_body(doc, "需要客观看待的是，{0}% 的准确率距离当前 CIFAR-10 的最好结果（95% 以上）仍有很大差距。本文的 SmallCNN 只有 3 个卷积块、约 60 万参数，训练轮数最多 25 轮，也没有使用 GPU 和预训练模型；作为一个在 CPU 上不到一小时就能跑完的教学实验，它足以说明卷积结构与数据增强、正则化方法的有效性，也印证了“特征表达决定性能上限”这一贯穿全文的结论。".format(pct(topt)))


def abstract_text(R):
    cls = R["classical"].set_index("model_key")
    opt = R["opt_cfg"]
    cs = R["cnn_summary"].set_index("mode")
    return ("本文以 CIFAR-10 彩色图像数据集为对象，完成课程大作业的基础题与附加题。基础题把每张 32×32 图像表示为 HOG、全局颜色直方图与空间网格颜色拼接的 756 维特征，在 45000 张训练、5000 张验证、10000 张测试的统一划分下，比较逻辑回归、线性 SVM、随机森林和多层感知机四种有监督模型，并以 PCA 降维后的 KMeans 聚类作无监督对照。测试集上 MLP 表现最好，准确率为 {0}%、宏平均 F1 为 {1}，逻辑回归、线性 SVM 和随机森林分别为 {2}%、{3}% 和 {4}%；KMeans 的聚类准确率只有 {5}%（ARI {6}）。随后以 MLP 为对象，从特征方案、隐藏层结构与正则系数、学习率与批大小以及水平翻转数据增强四个方面优化，最终模型的测试准确率提高到 {7}%、宏平均 F1 为 {8}。附加题用 PyTorch 训练含 3 个卷积块的小型卷积神经网络，依次加入 BatchNorm、随机裁剪与水平翻转、Dropout、权重衰减、余弦退火和标签平滑，测试准确率由基线配置的 {9}% 提高到 {10}%、宏平均 F1 为 {11}，比最优经典模型高 {12:.2f} 个百分点。实验说明，手工特征配合浅层全连接网络即可达到 60% 以上的准确率，但要进一步突破，依赖于能直接从像素中学习层次化表示的卷积神经网络。".format(
        pct(cls.loc["mlp", "accuracy"]), f'{cls.loc["mlp", "macro_f1"]:.4f}',
        pct(cls.loc["logistic_regression", "accuracy"]), pct(cls.loc["linear_svm", "accuracy"]),
        pct(cls.loc["random_forest", "accuracy"]),
        pct(R["kmeans"]["clustering_acc"]), f'{R["kmeans"]["ari"]:.4f}',
        pct(opt["final_test_acc"]), f'{opt["final_macro_f1"]:.4f}',
        pct(cs.loc["baseline", "test_acc"]), pct(cs.loc["optimized", "test_acc"]),
        f'{cs.loc["optimized", "macro_f1"]:.4f}',
        (cs.loc["optimized", "test_acc"] - opt["final_test_acc"]) * 100))


KEYWORDS = "CIFAR-10；图像分类；特征工程；多层感知机；卷积神经网络；聚类分析"


# ==========================================================================
# 主流程
# ==========================================================================
def main():
    R = load_results()
    doc = Document()
    init_styles(doc)

    build_cover(doc)
    doc.add_section(WD_SECTION.NEW_PAGE)
    build_abstract(doc, abstract_text(R), KEYWORDS)
    doc.add_section(WD_SECTION.NEW_PAGE)
    build_toc(doc)
    doc.add_section(WD_SECTION.NEW_PAGE)

    chapter1(doc)
    chapter2(doc)
    chapter3(doc)
    chapter4(doc, R)
    chapter5(doc, R)
    chapter6(doc, R)
    chapter7(doc, R)
    doc.add_page_break()
    add_references(doc)
    appendix(doc)

    setup_sections(doc)
    enable_update_fields(doc)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_PATH))
    print("saved:", OUT_PATH)


# ==========================================================================
# 第七章、参考文献、附录
# ==========================================================================
def chapter7(doc, R):
    cls = R["classical"].set_index("model_key")
    cfg = R["opt_cfg"]
    add_h(doc, 1, "7 实验总结")
    add_h(doc, 2, "7.1 主要结论")
    add_body(doc, "本文在 CIFAR-10 上完成了从手工特征到端到端学习的对比实验，主要结论有以下四点。")
    add_body(doc, "（1）在 756 维 HOG 与颜色特征上，四种经典有监督模型的测试准确率排序为 MLP（{0}%）> 逻辑回归（{1}%）> 线性 SVM（{2}%）> 随机森林（{3}%）。线性模型依靠特征的线性组合已经能达到 60%，MLP 通过隐藏层的非线性组合把准确率提高约 5 个百分点；随机森林在这类连续、稠密的特征上表现最差，学习曲线也最先进入平台期。".format(
        pct(cls.loc["mlp", "accuracy"]), pct(cls.loc["logistic_regression", "accuracy"]),
        pct(cls.loc["linear_svm", "accuracy"]), pct(cls.loc["random_forest", "accuracy"])))
    add_body(doc, "（2）以验证集为准的优化把 MLP 的测试准确率从 {0}% 提高到 {1}%（宏平均 F1 从 {2} 提高到 {3}）。增益主要来自网络加宽与 L2 正则的匹配：hidden 从 (256,128) 加宽到 (512,256)、α 从 1e-4 增大到 0.01，验证准确率提高 2.0 个百分点以上；在基线超参下加入水平翻转样本也能把测试准确率从 65.49% 提高到 67.59%，但在大网络加强正则的组合下没有额外收益。PCA 降维、SelectKBest 特征选择和原始像素输入都没有超过 756 维组合特征，说明这段时期限制性能的是特征表达而不是特征维度。".format(
        pct(cfg["baseline_test_acc"]), pct(cfg["final_test_acc"]),
        f'{cfg["baseline_macro_f1"]:.4f}', f'{cfg["final_macro_f1"]:.4f}'))
    add_body(doc, "（3）无监督 KMeans（PCA 50 维）的聚类准确率只有 {0}%，ARI 为 {1}，轮廓系数 {2}，t-SNE 图显示簇是按背景颜色和亮度划分的。没有标签时，这组手工特征和欧氏距离无法把图像按语义类别分开。".format(
        pct(R["kmeans"]["clustering_acc"]), f'{R["kmeans"]["ari"]:.4f}', f'{R["kmeans"]["silhouette"]:.4f}'))
    cnn_opt = R["cnn_summary"].set_index("mode").loc["optimized"]
    cnn_base = R["cnn_summary"].set_index("mode").loc["baseline"]
    add_body(doc, "（4）附加题的小型 CNN 在相同数据划分上从基线配置的 {0}% 逐步优化到 {1}%，比优化后的最优经典模型（{2}%）高出 {3} 个百分点。卷积核的局部连接与权重共享直接作用在原始像素上，能学到手工特征无法描述的局部纹理与形状组合，这是它明显优于 HOG 与颜色特征的根本原因。".format(
        pct(cnn_base["test_acc"]), pct(cnn_opt["test_acc"]), pct(cfg["final_test_acc"]),
        f'{(cnn_opt["test_acc"] - cfg["final_test_acc"]) * 100:.2f}'))

    add_h(doc, 2, "7.2 不足与改进")
    add_body(doc, "（1）算力有限。全部实验在 2 核 CPU、4 GB 内存的虚拟机上完成，CNN 只用了 3 个卷积块的轻量结构，训练轮数最多 {0} 轮。若使用 GPU 和更深的网络（如 ResNet^{{18}}），或对训练集做更充分的增强，准确率还有提升空间。".format(
        int(cnn_opt["epochs"])))
    add_body(doc, "（2）特征层面，经典模型只用了 HOG 与颜色特征，缺少描述纹理的特征（如 LBP、SIFT 词袋编码等）；PCA 保留的是方差最大的方向而不是判别能力最强的方向，可以改用 LDA 或做特征白化；特征层面的数据增强也只尝试了水平翻转。")
    add_body(doc, "（3）模型与训练层面，超参数搜索只覆盖了隐藏层结构、正则系数、学习率和批大小，没有尝试 Dropout、标签平滑或学习率衰减；验证集只有 5000 张，在确定超参数之后可以把验证集并入训练集（55000 张）再训练一次，充分利用数据。")

    add_h(doc, 2, "7.3 实验体会")
    add_body(doc, "这次大作业把课堂上的分类模型、集成学习、神经网络和聚类串成了一条完整的实验链路。最直接的感受是两点：一是“准确率”背后要有可比较的划分，训练、验证、测试各司其职，早停、调参都只看验证集，测试集只用一次，否则很容易自我高估；二是每种方法的强弱都和特征有关，同样一份 756 维手工特征，线性模型可以到 60%，MLP 可以到 65% 以上，而树模型反而最弱，换成 CNN 直接学习像素后准确率又上一个台阶。")
    add_body(doc, "另一个收获是实验细节对结果的影响不小：随机种子与分层划分、特征标准化的拟合范围、MLP 早停后恢复最优权重、PCA 的累计解释方差、特征缓存的复用，这些看起来琐碎的环节决定了结果能否复现、比较是否公平。后续如果继续深入，希望在 GPU 环境下训练更深的卷积网络，并尝试迁移学习与更强的手工特征，看看 CIFAR-10 的准确率还能走到哪一步。")


REFERENCES = [
    "Krizhevsky A. Learning multiple layers of features from tiny images[R]. Toronto: University of Toronto, 2009.",
    "Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",
    "Paszke A, Gross S, Massa F, et al. PyTorch: An imperative style, high-performance deep learning library[C]//Advances in Neural Information Processing Systems 32. 2019: 8024-8035.",
    "Dalal N, Triggs B. Histograms of oriented gradients for human detection[C]//Proceedings of the 2005 IEEE Computer Society Conference on Computer Vision and Pattern Recognition. 2005: 886-893.",
    "周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.",
    "Cortes C, Vapnik V. Support-vector networks[J]. Machine Learning, 1995, 20(3): 273-297.",
    "Breiman L. Random forests[J]. Machine Learning, 2001, 45(1): 5-32.",
    "Kingma D P, Ba J. Adam: A method for stochastic optimization[C]//International Conference on Learning Representations. 2015.",
    "Arthur D, Vassilvitskii S. k-means++: The advantages of careful seeding[C]//Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms. 2007: 1027-1035.",
    "van der Maaten L, Hinton G. Visualizing data using t-SNE[J]. Journal of Machine Learning Research, 2008, 9(11): 2579-2605.",
    "LeCun Y, Bottou L, Bengio Y, et al. Gradient-based learning applied to document recognition[J]. Proceedings of the IEEE, 1998, 86(11): 2278-2324.",
    "Krizhevsky A, Sutskever I, Hinton G E. ImageNet classification with deep convolutional neural networks[C]//Advances in Neural Information Processing Systems 25. 2012: 1097-1105.",
    "Ioffe S, Szegedy C. Batch normalization: Accelerating deep network training by reducing internal covariate shift[C]//Proceedings of the 32nd International Conference on Machine Learning. 2015: 448-456.",
    "Srivastava N, Hinton G, Krizhevsky A, et al. Dropout: A simple way to prevent neural networks from overfitting[J]. Journal of Machine Learning Research, 2014, 15(1): 1929-1958.",
    "Szegedy C, Vanhoucke V, Ioffe S, et al. Rethinking the inception architecture for computer vision[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 2818-2826.",
    "Loshchilov I, Hutter F. SGDR: Stochastic gradient descent with warm restarts[C]//International Conference on Learning Representations. 2017.",
    "Shorten C, Khoshgoftaar T M. A survey on image data augmentation for deep learning[J]. Journal of Big Data, 2019, 6(1): 60.",
    "He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 770-778.",
]


def add_references(doc):
    p = doc.add_paragraph(style="Heading 1")
    add_rich(p, "参考文献")
    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph()
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=2, line=1.15,
                 first_indent=False)
        pPr = p._p.get_or_add_pPr()
        ind = pPr.find(qn("w:ind"))
        if ind is None:
            ind = OxmlElement("w:ind")
            pPr.append(ind)
        ind.set(qn("w:left"), "480")
        ind.set(qn("w:hanging"), "480")
        normalize_order(pPr)
        add_rich(p, f"[{i}]  {ref}", size=SMALL_SIZE)


def add_cmd(doc, text):
    p = doc.add_paragraph()
    para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=2, after=2, line=1.15,
             first_indent=False)
    pPr = p._p.get_or_add_pPr()
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    ind.set(qn("w:left"), "420")
    normalize_order(pPr)
    r = p.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(SMALL_SIZE)
    set_rfonts(r._element.get_or_add_rPr(), CN_BODY, "Consolas")
    return p


def appendix(doc):
    # 附录单独起页
    doc.add_page_break()
    p = doc.add_paragraph(style="Heading 1")
    add_rich(p, "附录A  程序文件与运行说明")
    add_body(doc, "本大作业的交付物按“01_实验报告、02_程序代码、03_数据文件、04_结果图、05_结果表格”五个目录组织。程序文件及主要输出如表 A.1 所示。")
    add_table(doc, "表A.1  程序文件清单与主要输出",
              ["文件", "主要功能", "主要输出"],
              [["common.py", "公共模块：路径常量、数据读取、HOG 与颜色特征提取（带缓存）、指标计算、混淆矩阵绘图", "~/.cache/cifar_hw/feat_*.npy"],
               ["00_prepare_data.py", "解析 CIFAR-10 原始数据并整理为统一 npz，绘制类别样例与分布图", "cifar10_train.npz、cifar10_test.npz、图1、图2"],
               ["01_classical_models.py", "四类有监督模型训练与评估、PCA+KMeans 无监督对照、MLP 训练曲线", "表4～表6、图3～图8 及对应 CSV"],
               ["01b_learning_curve.py", "四种模型在 4 个训练样本量上的学习曲线（独立进程运行）", "learning_curve.csv、图10"],
               ["02_optimize_best.py", "MLP 的特征方案对比、超参数搜索与水平翻转数据增强", "表7～表9、图11～图15"],
               ["03_cnn.py", "PyTorch 小型 CNN 的四个配置训练与汇总（--mode baseline/bn/bn_aug/optimized/summarize）", "表10～表13、图16～图20"],
               ["04_make_report.py", "读取结果表格与结果图，生成本实验报告", "CIFAR-10图像分类实验报告.docx"]],
              [3.4, 8.0, 4.6], ["left", "left", "left"], font_size=8.5)
    add_body(doc, "复现时在 02_程序代码 目录下按以下顺序执行（依赖安装见 requirements.txt）：")
    add_cmd(doc, "pip install -r requirements.txt")
    add_cmd(doc, "python 00_prepare_data.py --raw_dir /path/to/cifar10.tgz")
    add_cmd(doc, "python 01_classical_models.py")
    add_cmd(doc, "python 01b_learning_curve.py")
    add_cmd(doc, "python 02_optimize_best.py")
    add_cmd(doc, "python 03_cnn.py --mode baseline  # 之后依次 --mode bn / bn_aug / optimized / summarize")
    add_cmd(doc, "python 04_make_report.py")
    add_body(doc, "数据文件 03_数据文件/cifar10_train.npz 与 cifar10_test.npz 分别存放 50000 张训练图和 10000 张测试图的像素（uint8，形状 50000×32×32×3 与 10000×32×32×3）及标签（int64，0～9）；04_结果图 存放 fig01～fig20 共 20 张结果图；05_结果表格 存放全部指标 CSV、分类报告、混淆矩阵、预测结果与实验配置 JSON。")

if __name__ == "__main__":
    main()
