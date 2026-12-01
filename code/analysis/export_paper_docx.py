"""把 docs/论文稿件/LaTeX/main.tex 导出为 Word 论文（docs/论文稿件/Word稿/基于EEG神经标志的音乐风格安抚效应量化研究.docx）。

流程：
1. 读取 main.aux 的标签编号，预处理 LaTeX：\\ref 换成编号，图/表标题加「图 N」「表 N」前缀，
   编号公式追加 (N)，附录改为不编号的「附录 A」标题；
2. pandoc（latex -> docx）+ 中文参考样式（宋体正文、黑体标题、1.5 倍行距）；
3. python-docx 后处理：三线表、图片与标题居中、页码。

前置条件：docs/论文稿件/LaTeX/main.tex 已用 xelatex 编译两遍（main.aux 为最新）。
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "论文稿件" / "LaTeX"  # tex、aux、figures/ 所在目录（pandoc 在此目录下解析图片）
TEX = DOCS / "main.tex"
AUX = DOCS / "main.aux"
OUT_DOCX = ROOT / "docs" / "论文稿件" / "Word稿" / "基于EEG神经标志的音乐风格安抚效应量化研究.docx"

BODY_FONT = "宋体"
HEAD_FONT = "黑体"
LATIN_FONT = "Times New Roman"


# ---------------------------------------------------------------- LaTeX 预处理

def read_labels(aux_path: Path) -> dict[str, str]:
    """从 main.aux 读取 label -> 编号。"""
    if not aux_path.exists():
        raise FileNotFoundError(f"未找到 {aux_path}，请先用 xelatex 编译 main.tex")
    labels: dict[str, str] = {}
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux_path.read_text(encoding="utf-8")):
        labels[m.group(1)] = m.group(2)
    return labels


def _prefix_captions(tex: str, labels: dict[str, str]) -> str:
    """给带 label 的 figure/table 标题加编号前缀。"""
    env_re = re.compile(r"\\begin\{(figure|table|minipage)\}.*?\\end\{\1\}", re.S)

    def fix_block(block: str, kind: str) -> str:
        cap = re.search(r"\\caption\{", block)
        lab = re.search(r"\\label\{([^}]*)\}", block)
        if not cap or not lab or lab.group(1) not in labels:
            return block
        word = "表" if kind == "table" else "图"
        num = labels[lab.group(1)]
        return block[: cap.end()] + f"{word} {num}　" + block[cap.end():]

    out, pos = [], 0
    for m in env_re.finditer(tex):
        kind = m.group(1)
        block = m.group(0)
        if kind == "figure" and block.count("\\begin{minipage}") > 1:
            parts = re.split(r"(\\begin\{minipage\}.*?\\end\{minipage\})", block, flags=re.S)
            block = "".join(fix_block(p, "figure") if p.startswith("\\begin{minipage}") else p for p in parts)
        else:
            block = fix_block(block, "table" if kind == "table" else "figure")
        out.append(tex[pos:m.start()])
        out.append(block)
        pos = m.end()
    out.append(tex[pos:])
    return "".join(out)


def _number_equations(tex: str) -> str:
    counter = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal counter
        counter += 1
        return f"\\[\n{m.group(1).strip()} \\qquad ({counter})\n\\]"

    return re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", repl, tex, flags=re.S)


def _split_minipage_figures(tex: str) -> str:
    """pandoc 会把并排 minipage 合成一张图并丢标题，Word 版拆成独立的图。"""
    fig_re = re.compile(r"\\begin\{figure\}(\[[^\]]*\])?(.*?)\\end\{figure\}", re.S)

    def repl(m: re.Match[str]) -> str:
        body = m.group(2)
        pages = re.findall(r"\\begin\{minipage\}\{[^}]*\}(.*?)\\end\{minipage\}", body, re.S)
        if len(pages) < 2:
            return m.group(0)
        out = []
        for page in pages:
            page = re.sub(r"width=\\linewidth", r"width=0.6\\linewidth", page)
            out.append("\\begin{figure}[H]\n" + page.strip() + "\n\\end{figure}")
        return "\n\n".join(out)

    return fig_re.sub(repl, tex)


def preprocess(tex: str, labels: dict[str, str]) -> str:
    tex = _split_minipage_figures(tex)
    tex = _prefix_captions(tex, labels)
    tex = _number_equations(tex)

    def ref(m: re.Match[str]) -> str:
        key = m.group(1)
        if key not in labels:
            raise KeyError(f"main.aux 中没有标签 {key}")
        return labels[key]

    tex = re.sub(r"~?\\ref\{([^}]*)\}", lambda m: ref(m), tex)
    tex = tex.replace("\\tableofcontents", "").replace("\\newpage", "")
    tex = re.sub(r"\\vspace\{[^}]*\}", "", tex)
    tex = tex.replace("\\appendix", "")
    tex = re.sub(r"\\section\{阶段一 SVM 五分类模型\}", r"\\section*{附录 A　阶段一 SVM 五分类模型}", tex)
    tex = re.sub(r"\\date\{[^}]*\}", "", tex)
    return tex


# ---------------------------------------------------------------- 参考样式

def _set_run_fonts(style, east: str, latin: str = LATIN_FONT) -> None:
    style.font.name = latin
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rfonts.set(qn(attr), latin)
    rfonts.set(qn("w:eastAsia"), east)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]


def build_reference_doc(path: Path) -> None:
    with open(path, "wb") as fh:
        subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                       check=True, stdout=fh)
    doc = Document(str(path))
    st = doc.styles
    black = RGBColor(0, 0, 0)

    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Abstract", "Definition", "Definition Term"):
        if name not in [s.name for s in st]:
            continue
        s = st[name]
        _set_run_fonts(s, BODY_FONT)
        s.font.size = Pt(12)
        s.font.color.rgb = black
        pf = s.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        pf.space_before = Pt(0)
        pf.space_after = Pt(3)
        if name in ("Body Text", "First Paragraph", "Abstract"):
            pf.first_line_indent = Pt(24)
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    heads = {"Title": 18, "Heading 1": 16, "Heading 2": 14, "Heading 3": 12, "Heading 4": 12}
    style_names = {s.name: s for s in st}
    for name, size in heads.items():
        s = style_names.get(name) or style_names[name.lower()]
        _set_run_fonts(s, HEAD_FONT)
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.italic = False
        s.font.color.rgb = black
        pf = s.paragraph_format
        pf.space_before = Pt(12 if name != "Heading 4" else 6)
        pf.space_after = Pt(6)
        pf.first_line_indent = Pt(0)
        if name == "Title":
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.space_after = Pt(18)

    for name in ("Caption", "Table Caption", "Image Caption"):
        if name in style_names:
            s = style_names[name]
            _set_run_fonts(s, BODY_FONT)
            s.font.size = Pt(10.5)
            s.font.italic = False
            s.font.color.rgb = black
            s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            s.paragraph_format.first_line_indent = Pt(0)
            s.paragraph_format.space_after = Pt(8)

    for sec in doc.sections:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.5)
        sec.top_margin = sec.bottom_margin = Cm(2.5)
    doc.save(str(path))


# ---------------------------------------------------------------- 后处理

TBL_PR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
                "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders",
                "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription"]
TC_PR_ORDER = ["cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders", "shd", "noWrap",
               "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark"]


def _reorder_children(parent, order: list[str]) -> None:
    """按 OOXML schema 顺序重排子元素（未知元素放最后）。"""
    rank = {qn(f"w:{name}"): i for i, name in enumerate(order)}
    children = list(parent)
    for child in children:
        parent.remove(child)
    for child in sorted(children, key=lambda c: rank.get(c.tag, len(order))):
        parent.append(child)


def _three_line_table(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is not None:
        tbl_pr.remove(borders)
    borders = OxmlElement("w:tblBorders")
    for edge, size in (("top", 12), ("left", 0), ("bottom", 12), ("right", 0), ("insideH", 0), ("insideV", 0)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if size else "nil")
        if size:
            el.set(qn("w:sz"), str(size))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        borders.append(el)
    tbl_pr.append(borders)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    if table.rows:
        for cell in table.rows[0].cells:
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_borders = OxmlElement("w:tcBorders")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:space"), "0")
            bottom.set(qn("w:color"), "000000")
            tc_borders.append(bottom)
            tc_pr.append(tc_borders)
    _reorder_children(tbl_pr, TBL_PR_ORDER)
    for row in table.rows:
        for cell in row.cells:
            _reorder_children(cell._tc.get_or_add_tcPr(), TC_PR_ORDER)
            for p in cell.paragraphs:
                p.paragraph_format.first_line_indent = Pt(0)
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                for r in p.runs:
                    r.font.size = Pt(10.5)


def _add_page_number(doc: Document) -> None:
    for sec in doc.sections:
        p = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                fld = OxmlElement("w:fldChar")
                fld.set(qn("w:fldCharType"), tag)
                run._r.append(fld)
            else:
                instr = OxmlElement("w:instrText")
                instr.set(qn("xml:space"), "preserve")
                instr.text = text
                run._r.append(instr)


def postprocess(path: Path) -> None:
    doc = Document(str(path))
    for table in doc.tables:
        _three_line_table(table)
    for p in doc.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
        if p.text.startswith("关键词："):
            p.paragraph_format.first_line_indent = Pt(0)
    m_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    for rpr in doc.element.body.iter(f"{{{m_ns}}}rPr"):
        if rpr.find(f"{{{m_ns}}}nor") is not None:
            for sty in rpr.findall(f"{{{m_ns}}}sty"):
                rpr.remove(sty)
    for sec in doc.sections:
        sec.header_distance = Cm(1.5)
        sec.footer_distance = Cm(1.5)
        sec.gutter = Cm(0)
    _add_page_number(doc)
    doc.save(str(path))


# ---------------------------------------------------------------- 主流程

def main() -> None:
    labels = read_labels(AUX)
    tex = preprocess(TEX.read_text(encoding="utf-8"), labels)
    leftover = re.findall(r"\\ref\{", tex)
    if leftover:
        raise RuntimeError("仍有未替换的 \\ref")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ref_doc = tmp_dir / "reference.docx"
        build_reference_doc(ref_doc)
        tex_path = DOCS / ".paper_for_docx.tex"
        tex_path.write_text(tex, encoding="utf-8")
        try:
            cmd = [
                "pandoc", str(tex_path), "-f", "latex", "-t", "docx",
                "--reference-doc", str(ref_doc),
                "--resource-path", f"{DOCS / 'figures'}:{DOCS}",
                "--number-sections",
                "-M", "abstract-title=摘要",
                "-o", str(OUT_DOCX),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(DOCS))
            if res.returncode != 0:
                sys.stderr.write(res.stderr)
                raise RuntimeError("pandoc 转换失败")
            if res.stderr.strip():
                print("[pandoc]", res.stderr.strip())
        finally:
            tex_path.unlink(missing_ok=True)

    postprocess(OUT_DOCX)
    print(f"Saved {OUT_DOCX}")


if __name__ == "__main__":
    main()
