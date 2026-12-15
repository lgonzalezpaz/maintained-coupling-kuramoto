#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_manuscript_docx.py
========================
Builds journal-ready Word (.docx) documents matching the exact formatting of
the uploaded BioSystems manuscript (`manuscript.docx`) and `for-paper` skill:
  - A4 (21.0 x 29.7 cm), 2.54 cm margins on all sides
  - Times New Roman 12 pt black body text, JUSTIFY aligned, double-spaced (2.0),
    continuous left-margin line numbers, top-right page numbers
  - Title centered (16 pt bold), Authors centered (12 pt), Affiliations justified (9.5 pt)
  - Native editable Office Math Markup Language (<m:oMathPara> Cambria Math)
    inside borderless 3-column mathematical grids with right-aligned equation numbers
  - Inline high-resolution figures (300 DPI PNG) and formatted Grid tables
  - Change-tracking parser: `<red>...</red>` renders in RGB(204, 0, 0) when
    `mark_red=True` and strips cleanly to black RGB(0, 0, 0) when `mark_red=False`

Outputs written to `deliverables_BIOSYS_revision/` and root directory:
  1. Manuscript_Clean.docx (and manuscript.docx)
  2. Manuscript_Marked_Red.docx
  3. Supplementary_Material_Clean.docx (and Supplementary_Material.docx)
  4. Supplementary_Material_Marked_Red.docx
  5. Cover_Letter_and_Response_to_Reviewers.docx
  6. Cover_Letter.docx
  7. Response_to_Reviewers.docx
"""

from __future__ import annotations

import pathlib
import re
import shutil
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_BREAK
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from omml_equations import build_equation_omml

ROOT = pathlib.Path(__file__).resolve().parent
DELIV_DIR = ROOT / "deliverables_BIOSYS_revision"
DELIV_DIR.mkdir(exist_ok=True)
SERIF = "Times New Roman"
BODY_PT = 12.0
RED_RGB = RGBColor(204, 0, 0)
BLACK_RGB = RGBColor(0, 0, 0)


def setup_document(doc: Document, line_numbers: bool = True, body_spacing: float = 2.0):
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    for margin_attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, margin_attr, Cm(2.54))

    normal_style = doc.styles["Normal"]
    normal_style.font.name = SERIF
    normal_style.font.size = Pt(BODY_PT)
    normal_style.font.color.rgb = BLACK_RGB
    normal_style.element.rPr.rFonts.set(qn("w:eastAsia"), SERIF)

    pf = normal_style.paragraph_format
    pf.line_spacing = body_spacing
    pf.space_after = Pt(0)
    pf.first_line_indent = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    if line_numbers:
        sectPr = section._sectPr
        ln = OxmlElement("w:lnNumType")
        ln.set(qn("w:countBy"), "1")
        ln.set(qn("w:restart"), "continuous")
        ln.set(qn("w:distance"), "360")
        sectPr.append(ln)

    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _add_page_number_field(hdr, "PAGE", size=10)


def _add_page_number_field(par, instr: str, size: int = 10):
    r = par.add_run()
    r.font.name = SERIF
    r.font.size = Pt(size)
    for tag, attr, txt in (
        ("w:fldChar", "w:fldCharType", "begin"),
        ("w:instrText", None, f" {instr} "),
        ("w:fldChar", "w:fldCharType", "end"),
    ):
        e = OxmlElement(tag)
        if attr:
            e.set(qn(attr), txt)
        else:
            e.set(qn("xml:space"), "preserve")
            e.text = txt
        r._r.append(e)


RED_SPLIT_RE = re.compile(r"(<red>.*?</red>)", flags=re.S)
BOLD_SPLIT_RE = re.compile(r"(\*\*(?:(?!\*\*).)+\*\*)")
TOKEN_RE = re.compile(r"(\*[^*\n]+\*|\^[^^\s\n]+\^|~[^~\s\n]+~|`[^`\n]+`)")


def _add_styled_run(
    par,
    txt: str,
    size: float,
    italic: bool,
    bold: bool,
    sup: bool,
    sub: bool,
    mono: bool,
    rgb: RGBColor,
):
    if not txt:
        return
    r = par.add_run(txt.replace("\u0001", "*"))
    r.font.name = "Consolas" if mono else SERIF
    r.font.size = Pt(size - 1 if mono else size)
    r.font.color.rgb = rgb
    r.bold = bold
    r.italic = italic
    r.font.superscript = sup
    r.font.subscript = sub
    if sup or sub:
        r.font.size = Pt(size * 0.78)


def _emit_styled_segment(
    par,
    text: str,
    size: float,
    italic_all: bool,
    bold_all: bool,
    rgb: RGBColor,
    sup_all: bool = False,
    sub_all: bool = False,
):
    text = text.replace("\\*", "\u0001")
    for bold_part in BOLD_SPLIT_RE.split(text):
        if not bold_part:
            continue
        if bold_part.startswith("**") and bold_part.endswith("**") and len(bold_part) > 4:
            _emit_styled_segment(
                par,
                bold_part[2:-2],
                size,
                italic_all=italic_all,
                bold_all=True,
                rgb=rgb,
                sup_all=sup_all,
                sub_all=sub_all,
            )
            continue

        for part in TOKEN_RE.split(bold_part):
            if not part:
                continue
            if part.startswith("*") and part.endswith("*") and len(part) > 2:
                _emit_styled_segment(
                    par,
                    part[1:-1],
                    size,
                    italic_all=True,
                    bold_all=bold_all,
                    rgb=rgb,
                    sup_all=sup_all,
                    sub_all=sub_all,
                )
            elif part.startswith("^") and part.endswith("^") and len(part) > 2:
                _emit_styled_segment(
                    par,
                    part[1:-1],
                    size,
                    italic_all=italic_all,
                    bold_all=bold_all,
                    rgb=rgb,
                    sup_all=True,
                    sub_all=sub_all,
                )
            elif part.startswith("~") and part.endswith("~") and len(part) > 2:
                _emit_styled_segment(
                    par,
                    part[1:-1],
                    size,
                    italic_all=italic_all,
                    bold_all=bold_all,
                    rgb=rgb,
                    sup_all=sup_all,
                    sub_all=True,
                )
            elif part.startswith("`") and part.endswith("`") and len(part) > 2:
                _add_styled_run(
                    par, part[1:-1], size, italic=italic_all, bold=bold_all, sup=sup_all, sub=sub_all, mono=True, rgb=rgb
                )
            else:
                _add_styled_run(
                    par, part, size, italic=italic_all, bold=bold_all, sup=sup_all, sub=sub_all, mono=False, rgb=rgb
                )


def add_formatted_runs(
    par,
    text: str,
    size: float = BODY_PT,
    italic_all: bool = False,
    bold_all: bool = False,
    mark_red: bool = False,
    force_red: bool = False,
):
    """Parse `<red>...</red>` segments and inline markdown emphasis/sub/superscripts."""
    for seg in RED_SPLIT_RE.split(text):
        if not seg:
            continue
        is_red_seg = seg.startswith("<red>") and seg.endswith("</red>")
        seg_clean = seg[5:-6] if is_red_seg else seg
        rgb = RED_RGB if (mark_red and (is_red_seg or force_red)) else BLACK_RGB
        _emit_styled_segment(par, seg_clean, size, italic_all, bold_all, rgb)


def add_para(
    doc: Document,
    text: str,
    size: float = BODY_PT,
    spacing: float = 2.0,
    after: float = 10.0,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    bold: bool = False,
    italic: bool = False,
    space_before: float = 0.0,
    mark_red: bool = False,
    force_red: bool = False,
):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = spacing
    pf.space_after = Pt(after)
    pf.space_before = Pt(space_before)
    if align is not None:
        pf.alignment = align
    add_formatted_runs(
        p, text, size=size, bold_all=bold, italic_all=italic, mark_red=mark_red, force_red=force_red
    )
    return p


def add_heading(doc: Document, text: str, level: int, mark_red: bool = False):
    size = {1: 14.0, 2: 12.0, 3: 11.5}.get(level, 12.0)
    return add_para(
        doc,
        text,
        size=size,
        spacing=1.15,
        after=6.0,
        space_before=14.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        bold=True,
        mark_red=mark_red,
    )


def _remove_table_borders(tbl):
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for b_name in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{b_name}")
        b.set(qn("w:val"), "none")
        b.set(qn("w:sz"), "0")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "auto")
        borders.append(b)
    tblPr.append(borders)


def add_equation(doc: Document, body: str, number: str, is_red: bool = False, mark_red: bool = False):
    """Render equation using native Word OMML (`<m:oMathPara>`) centered in 3-column grid."""
    use_red = bool(mark_red and is_red)
    color_hex = "CC0000" if use_red else None
    omml_el = build_equation_omml(number, color_hex=color_hex) if number else None
    if omml_el is not None:
        tbl = doc.add_table(rows=1, cols=3)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        _remove_table_borders(tbl)

        widths = [Cm(1.6), Cm(12.7), Cm(1.6)]
        row = tbl.rows[0]
        for cell, w in zip(row.cells, widths):
            cell.width = w
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

        for c_idx in (0, 1, 2):
            p = row.cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.15

        p_center = row.cells[1].paragraphs[0]
        p_center.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_center._p.append(omml_el)

        p_right = row.cells[2].paragraphs[0]
        p_right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        add_formatted_runs(p_right, number, size=BODY_PT, mark_red=mark_red, force_red=is_red)
        return tbl

    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(8)
    pf.space_after = Pt(8)
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.tab_stops.add_tab_stop(Cm(7.95), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(15.9), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    add_formatted_runs(p, body, size=BODY_PT, mark_red=mark_red, force_red=is_red)
    p.add_run("\t")
    add_formatted_runs(p, number, size=BODY_PT, mark_red=mark_red, force_red=is_red)
    return p


def add_table(doc: Document, rows: list[list[str]], mark_red: bool = False):
    if not rows:
        return None
    hdr, body = rows[0], rows[1:]
    t = doc.add_table(rows=1, cols=len(hdr))
    t.style = "Table Grid"
    t.autofit = True
    for c, txt in zip(t.rows[0].cells, hdr):
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.space_after = Pt(2)
        add_formatted_runs(p, txt, size=8.5, bold_all=True, mark_red=mark_red)
    for row in body:
        cells = t.add_row().cells
        for c, txt in zip(cells, row):
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_after = Pt(2)
            add_formatted_runs(p, txt, size=8.5, mark_red=mark_red)
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.line_spacing = 1.0
    p_sp.paragraph_format.space_after = Pt(4)
    return t


def embed_figure_image(doc: Document, png_path: pathlib.Path, width_cm: float = 15.9):
    if png_path.exists():
        pf = doc.add_paragraph()
        pf.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.paragraph_format.line_spacing = 1.0
        pf.paragraph_format.space_before = Pt(8)
        pf.paragraph_format.space_after = Pt(4)
        pf.add_run().add_picture(str(png_path), width=Cm(width_cm))


def _strip_red_tags(s: str) -> str:
    return s.replace("<red>", "").replace("</red>", "")


def convert_markdown_to_docx(
    md_path: pathlib.Path,
    out_path: pathlib.Path,
    embed_figures: bool = True,
    line_numbers: bool = True,
    body_spacing: float = 2.0,
    mark_red: bool = False,
):
    md = md_path.read_text(encoding="utf-8")
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    lines = md.split("\n")

    doc = Document()
    setup_document(doc, line_numbers=line_numbers, body_spacing=body_spacing)

    fig_map = {
        "Figure 1.": ROOT / "Figure1.png",
        "Figure 2.": ROOT / "Figure2.png",
        "Figure 3.": ROOT / "Figure3.png",
        "Supplementary Figure S1.": ROOT / "FigureS1.png",
        "Supplementary Figure S2.": ROOT / "FigureS2.png",
        "Supplementary Figure S3.": ROOT / "FigureS3.png",
        "Supplementary Figure S4.": ROOT / "FigureS4.png",
    }

    i = 0
    state = None
    tbl_buf = []

    while i < len(lines):
        ln = lines[i].rstrip()

        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not re.fullmatch(r"[-: ]+", "".join(cells)):
                tbl_buf.append(cells)
            i += 1
            if not (i < len(lines) and lines[i].rstrip().startswith("|")):
                add_table(doc, tbl_buf, mark_red=mark_red)
                tbl_buf = []
            continue

        if not ln.strip() or ln.strip() == "---":
            i += 1
            continue

        if ln.strip() == "===PAGEBREAK===":
            p_brk = doc.add_paragraph()
            p_brk.add_run().add_break(WD_BREAK.PAGE)
            i += 1
            continue

        if ln.startswith("# "):
            add_para(
                doc,
                ln[2:],
                size=16.0,
                spacing=1.15,
                after=12.0,
                align=WD_ALIGN_PARAGRAPH.CENTER,
                bold=True,
                mark_red=mark_red,
            )
            state = "title"
            i += 1
            continue

        if ln.startswith("## "):
            h = ln[3:]
            add_heading(doc, h, 1, mark_red=mark_red)
            h_clean = _strip_red_tags(h).lower()
            if h_clean.startswith("abstract"):
                state = "abstract"
            elif h_clean.startswith("references"):
                state = "refs"
            else:
                state = "body"
            i += 1
            continue

        if ln.startswith("### "):
            add_heading(doc, ln[4:].strip(), 2, mark_red=mark_red)
            i += 1
            continue

        ln_stripped_red = _strip_red_tags(ln).lstrip()
        if ln_stripped_red.startswith("> "):
            is_red_eq = "<red>" in ln
            body = ln_stripped_red[2:]
            body_clean = body
            m = re.search(r"\s{2,}(\([S]?\d+\))\s*$", body_clean)
            if m:
                num = m.group(1)
                body_clean = body_clean[: m.start()]
                add_equation(doc, body_clean.strip().rstrip(","), num, is_red=is_red_eq, mark_red=mark_red)
            else:
                raw_quote = ln[2:] if ln.startswith("> ") else ln_stripped_red[2:]
                if is_red_eq and not ln.startswith("> "):
                    raw_quote = f"<red>{body_clean}</red>"
                p = add_para(
                    doc,
                    raw_quote.strip(),
                    size=10.5,
                    spacing=1.25,
                    after=8.0,
                    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                    italic=True,
                    mark_red=mark_red,
                )
                p.paragraph_format.left_indent = Cm(0.8)
            i += 1
            continue

        if state == "title":
            plain = _strip_red_tags(ln)
            if "Alvarado" in plain or "González" in plain:
                add_para(
                    doc, ln, size=12.0, spacing=1.15, after=10.0, align=WD_ALIGN_PARAGRAPH.CENTER, mark_red=mark_red
                )
            else:
                add_para(
                    doc, ln, size=9.5, spacing=1.15, after=4.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY, mark_red=mark_red
                )
            i += 1
            continue

        if state == "abstract":
            plain = _strip_red_tags(ln)
            if plain.startswith("**Keywords:**") or plain.startswith("Keywords:"):
                add_para(
                    doc, ln, size=9.5, spacing=1.15, after=12.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY, mark_red=mark_red
                )
            else:
                add_para(
                    doc, ln, size=10.5, spacing=1.15, after=10.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY, mark_red=mark_red
                )
            i += 1
            continue

        if state == "refs":
            m = re.match(r"^(?:<red>)?(\d+)\.\s+(.*)$", ln)
            if m:
                is_red_ref = ln.startswith("<red>")
                ref_body = m.group(2)
                ref_str = f"<red>{m.group(1)}.\t{ref_body}" if (is_red_ref and not ref_body.endswith("</red>")) else f"{m.group(1)}.\t{ref_body}"
                if is_red_ref and "</red>" not in ref_str:
                    ref_str += "</red>"
                p = add_para(
                    doc,
                    f"<red>{m.group(1)}.\t{ref_body}" if (is_red_ref and not ln.endswith("</red>")) else (f"<red>{m.group(1)}.\t{ref_body[:-6]}</red>" if is_red_ref and ref_body.endswith("</red>") else f"{m.group(1)}.\t{ref_body}"),
                    size=9.5,
                    spacing=1.15,
                    after=4.0,
                    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                    mark_red=mark_red,
                )
                p.paragraph_format.left_indent = Cm(0.9)
                p.paragraph_format.first_line_indent = Cm(-0.9)
                i += 1
                continue

        plain_line = _strip_red_tags(ln).lstrip("* ")
        if (
            plain_line.startswith("[")
            or plain_line.startswith("Figure ")
            or plain_line.startswith("Table ")
            or plain_line.startswith("Supplementary Figure")
            or plain_line.startswith("Supplementary Table")
        ):
            if embed_figures and (
                plain_line.startswith("Figure ") or plain_line.startswith("Supplementary Figure")
            ):
                for prefix, png_file in fig_map.items():
                    if plain_line.startswith(prefix):
                        embed_figure_image(doc, png_file, width_cm=15.9)
                        break
            add_para(
                doc, ln, size=10.5, spacing=1.15, after=10.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY, mark_red=mark_red
            )
            i += 1
            continue

        add_para(doc, ln, spacing=body_spacing, after=10.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY, mark_red=mark_red)
        i += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"Saved: {out_path} ({out_path.stat().st_size:,} bytes)")


def sync_legacy_figure_filenames():
    pairs = [
        ("Figure1.png", "Figure 1.png"),
        ("Figure2.png", "Figure 2.png"),
        ("Figure3.png", "Figure 3.png"),
        ("FigureS1.png", "Figure S1.png"),
        ("FigureS2.png", "Figure S2.png"),
        ("FigureS3.png", "Figure S3.png"),
        ("FigureS4.png", "Figure S4.png"),
    ]
    for src_name, dst_name in pairs:
        src = ROOT / src_name
        dst = ROOT / dst_name
        if src.exists():
            shutil.copy2(src, dst)


def build_all():
    sync_legacy_figure_filenames()

    # 1. Clean Manuscript (matches exact BioSystems submission format)
    clean_ms = DELIV_DIR / "Manuscript_Clean.docx"
    convert_markdown_to_docx(
        ROOT / "Manuscript.md", clean_ms, embed_figures=True, line_numbers=True, body_spacing=2.0, mark_red=False
    )
    shutil.copy2(clean_ms, ROOT / "Manuscript.docx")
    shutil.copy2(clean_ms, ROOT / "Manuscript_Complete_with_Figures.docx")
    shutil.copy2(clean_ms, DELIV_DIR / "manuscript.docx")

    # 2. Marked-Red Manuscript showing every revision in #CC0000
    red_ms = DELIV_DIR / "Manuscript_Marked_Red.docx"
    convert_markdown_to_docx(
        ROOT / "Manuscript.md", red_ms, embed_figures=True, line_numbers=True, body_spacing=2.0, mark_red=True
    )

    # 3. Clean & Marked-Red Supplementary Material
    clean_supp = DELIV_DIR / "Supplementary_Material_Clean.docx"
    red_supp = DELIV_DIR / "Supplementary_Material_Marked_Red.docx"
    convert_markdown_to_docx(
        ROOT / "Supplementary_Material.md", clean_supp, embed_figures=True, line_numbers=True, body_spacing=1.5, mark_red=False
    )
    convert_markdown_to_docx(
        ROOT / "Supplementary_Material.md", red_supp, embed_figures=True, line_numbers=True, body_spacing=1.5, mark_red=True
    )
    shutil.copy2(clean_supp, ROOT / "Supplementary Material.docx")
    shutil.copy2(clean_supp, ROOT / "Supplementary_Material.docx")
    shutil.copy2(clean_supp, DELIV_DIR / "Supplementary_Material.docx")

    # 4. Cover Letter, Response to Reviewers, and Combined Document
    if (ROOT / "Cover_Letter.md").exists():
        convert_markdown_to_docx(
            ROOT / "Cover_Letter.md", DELIV_DIR / "Cover_Letter.docx", embed_figures=False, line_numbers=False, body_spacing=1.25, mark_red=False
        )
    if (ROOT / "Response_to_Reviewers.md").exists():
        convert_markdown_to_docx(
            ROOT / "Response_to_Reviewers.md", DELIV_DIR / "Response_to_Reviewers.docx", embed_figures=False, line_numbers=False, body_spacing=1.25, mark_red=False
        )
        shutil.copy2(DELIV_DIR / "Response_to_Reviewers.docx", ROOT / "Response_to_Reviewers.docx")
    if (ROOT / "Cover_Letter.md").exists() and (ROOT / "Response_to_Reviewers.md").exists():
        combined_md = ROOT / "_Combined_Cover_and_Response.md"
        cl_txt = (ROOT / "Cover_Letter.md").read_text(encoding="utf-8")
        rr_txt = (ROOT / "Response_to_Reviewers.md").read_text(encoding="utf-8")
        combined_md.write_text(cl_txt.rstrip() + "\n\n===PAGEBREAK===\n\n" + rr_txt, encoding="utf-8")
        convert_markdown_to_docx(
            combined_md, DELIV_DIR / "Cover_Letter_and_Response_to_Reviewers.docx", embed_figures=False, line_numbers=False, body_spacing=1.25, mark_red=False
        )
        combined_md.unlink()


if __name__ == "__main__":
    build_all()
