#!/usr/bin/env python3
"""Build clean Word drafts for Paper 1 submission attachments."""

from pathlib import Path
import re

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT.parent / "submission_ready" / "Powder_Technology_upload_ready" / "forms"
SOURCE = ROOT.parent / "submission_ready" / "Powder_Technology_upload_ready" / "source"
TITLE = (
    "Serial pore-path selection separates fine-particle breakthrough from "
    "packed-bed structural response"
)


def set_font(run, name="Arial", size=10.5, bold=False, italic=False, colour=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if colour:
        run.font.color.rgb = RGBColor(*colour)


def configure(document, landscape=False):
    section = document.sections[0]
    if landscape:
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width, section.page_height = section.page_height, section.page_width
        margin = Inches(0.6)
    else:
        margin = Inches(0.78)
    section.top_margin = margin
    section.bottom_margin = margin
    section.left_margin = margin
    section.right_margin = margin
    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.05


def add_title(document, text):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(8)
    set_font(paragraph.add_run(text), size=16, bold=True)


def build_highlights():
    lines = [
        line.strip()
        for line in (FORMS / "highlights_powder_technology_ready_draft.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if len(lines) != 5 or any(len(line) > 85 for line in lines):
        raise ValueError("Highlights require exactly five lines of at most 85 characters")
    document = Document()
    configure(document)
    add_title(document, "Highlights")
    journal = document.add_paragraph()
    journal.alignment = WD_ALIGN_PARAGRAPH.CENTER
    journal.paragraph_format.space_after = Pt(14)
    set_font(journal.add_run("Journal: Powder Technology"), size=10, colour=(70, 70, 70))
    for line in lines:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(8)
        set_font(paragraph.add_run(line), size=11)
    document.save(FORMS / "highlights_powder_technology_ready_draft.docx")


def build_cover_letter():
    source = (FORMS / "cover_letter_powder_technology_ready_draft.md").read_text(
        encoding="utf-8"
    )
    blocks = [block.strip() for block in source.split("\n\n") if block.strip()]
    document = Document()
    configure(document)
    for index, block in enumerate(blocks):
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(6 if index else 10)
        if index == 1:
            paragraph.paragraph_format.space_after = Pt(12)
        for line_index, line in enumerate(block.splitlines()):
            clean = line.replace("  ", "").replace("*", "")
            if line_index:
                paragraph.add_run().add_break()
            run = paragraph.add_run(clean)
            set_font(run, size=10.2, italic=("Powder Technology" in clean and index == 1))
    document.save(FORMS / "cover_letter_powder_technology_ready_draft.docx")


def build_graphical_abstract():
    caption = " ".join(
        (FORMS / "graphical_abstract_caption_ready_draft.md")
        .read_text(encoding="utf-8")
        .split()
    )
    image = ROOT / "results" / "figures" / "graphical_abstract_paper1_current.png"
    if not image.is_file():
        raise FileNotFoundError(image)
    document = Document()
    configure(document, landscape=True)
    add_title(document, "Graphical abstract")
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(6)
    set_font(subtitle.add_run(TITLE), size=10.5, bold=True)
    picture = document.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.space_after = Pt(7)
    picture.add_run().add_picture(str(image), width=Inches(9.35))
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(0)
    set_font(paragraph.add_run(caption), size=9.2)
    document.save(FORMS / "graphical_abstract_powder_technology_ready_draft.docx")


def extract_captions(path):
    """Return balanced LaTeX caption bodies in source order."""
    text = path.read_text(encoding="utf-8")
    captions = []
    marker = r"\caption{"
    cursor = 0
    while True:
        start = text.find(marker, cursor)
        if start < 0:
            break
        body_start = start + len(marker)
        depth = 1
        index = body_start
        while index < len(text) and depth:
            if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
                depth += 1
            elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
                depth -= 1
            index += 1
        if depth:
            raise ValueError(f"Unclosed caption in {path}")
        captions.append(text[body_start : index - 1])
        cursor = index
    return captions


def caption_plaintext(text):
    replacements = {
        r"\BTC{}": "BTC",
        r"\BTC": "BTC",
        r"\dfdp": "d_f/d_p",
        r"\ug": "u_g",
        r"\FdW": "F_d/W",
        r"\times": " x ",
        r"\%": "%",
        "--": "-",
        "~": " ",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = re.sub(r"\\SI\{([^{}]+)\}\{([^{}]+)\}", r"\1 \2", text)
    text = re.sub(r"\\num\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\text\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\citep\{[^{}]+\}", "", text)
    text = text.replace("$", "")
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\\([A-Za-z]+)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_figure_captions():
    caption_sources = [
        SOURCE / "main_methods_journal_compact.tex",
        SOURCE / "main_results_journal_compact.tex",
    ]
    captions = []
    for source in caption_sources:
        captions.extend(extract_captions(source))
    if len(captions) != 11:
        raise ValueError(f"Expected 11 main-text figure captions, found {len(captions)}")

    document = Document()
    configure(document)
    add_title(document, "Figure captions")
    journal = document.add_paragraph()
    journal.alignment = WD_ALIGN_PARAGRAPH.CENTER
    journal.paragraph_format.space_after = Pt(14)
    set_font(journal.add_run(f"Journal: Powder Technology\n{TITLE}"), size=10,
             colour=(70, 70, 70))
    for number, caption in enumerate(captions, start=1):
        if number == 6:
            document.add_page_break()
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(7)
        paragraph.paragraph_format.keep_together = True
        set_font(paragraph.add_run(f"Figure {number}. "), size=10.2, bold=True)
        set_font(paragraph.add_run(caption_plaintext(caption)), size=10.2)
    document.save(FORMS / "figure_captions_powder_technology.docx")


def main():
    build_highlights()
    build_cover_letter()
    build_graphical_abstract()
    build_figure_captions()


if __name__ == "__main__":
    main()
