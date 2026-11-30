"""A small Markdown → PDF renderer (reportlab) for the generated reports.

Supports headings (#, ##, ###), paragraphs, bullet lists, pipe tables,
images, fenced code blocks, horizontal rules, **bold**, *italic*, `code`
and $…$ (rendered as italic text).
"""
from __future__ import annotations

import os
import re
from typing import List

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

_STYLES = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=_STYLES["BodyText"], fontName="Helvetica", fontSize=9, leading=12)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.2, leading=9)
H1 = ParagraphStyle("h1", parent=_STYLES["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=21,
                    textColor=colors.HexColor("#1e3a8a"), spaceAfter=8)
H2 = ParagraphStyle("h2", parent=_STYLES["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=16,
                    textColor=colors.HexColor("#1e3a8a"), spaceBefore=10, spaceAfter=5)
H3 = ParagraphStyle("h3", parent=_STYLES["Heading3"], fontName="Helvetica-Bold", fontSize=10.5, leading=13,
                    spaceBefore=6, spaceAfter=3)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=7.8, leading=10, textColor=colors.HexColor("#374151"),
                         alignment=TA_CENTER)
CODE = ParagraphStyle("code", parent=BODY, fontName="Courier", fontSize=7.2, leading=9)

_GREEK = str.maketrans({"−": "-", "≤": "<=", "≥": ">=", "→": "->", "←": "<-", "↔": "<->", "⊕": "(+)", "▽": "nabla",
                        "≈": "~", "σ": "sigma", "λ": "lambda", "ρ": "rho", "φ": "phi",
                        "π": "pi", "Σ": "Sum", "Δ": "Delta", "∞": "inf", "θ": "theta", "ε": "eps", "μ": "mu",
                        "α": "alpha", "β": "beta", "δ": "delta", "κ": "kappa", "ω": "omega", "∂": "d", "△": "triangle",
                        "⇄": "<->", "∘": "o", "∈": "in", "⊆": "subset", "∪": "U", "√": "sqrt", "³": "^3",
                        "ᵏ": "^k", "⁻": "^-", "₀": "0", "₁": "1", "₂": "2", "ⁿ": "^n", "≠": "!=",
                        "✓": "yes",
                        "✗": "no", "⁰": "0", "ʳ": "r", "‖": "||", "\u0302": "^", "\u0304": "_bar", "∣": "|",
                        "∇": "grad ", "∅": "{}", "↦": "|->", "ĥ": "h^", "★": "*", "⁴": "^4", "⁵": "^5"})


def _clean(text: str) -> str:
    return text.translate(_GREEK)


def _inline(text: str) -> str:
    text = _clean(text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", text)
    text = re.sub(r"\$([^$]+)\$", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    return text


def _table(lines: List[str], width: float):
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        rows.append(cells)
    if not rows:
        return None
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    style = SMALL if ncol > 5 else BODY
    data = [[Paragraph(_inline(c), style) for c in r] for r in rows]
    t = Table(data, colWidths=[width / ncol] * ncol, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#9ca3af")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def markdown_to_pdf(md: str, pdf_path: str, base_dir: str, title: str = "Report") -> str:
    doc = SimpleDocTemplate(pdf_path, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.5 * cm, title=title, author="Claude (Anthropic) for the repository owner")
    width = A4[0] - 3.2 * cm
    story = []
    lines = md.splitlines()
    i = 0
    para: List[str] = []

    def flush():
        if para:
            story.append(Paragraph(_inline(" ".join(para)), BODY))
            story.append(Spacer(1, 4))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("```"):
            flush()
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(_clean(lines[i]))
                i += 1
            story.append(Preformatted("\n".join(block), CODE))
            story.append(Spacer(1, 4))
        elif s.startswith("# "):
            flush()
            story.append(Paragraph(_inline(s[2:]), H1))
        elif s.startswith("## "):
            flush()
            if story:
                story.append(PageBreak()) if s.startswith("## E") else None
            story.append(Paragraph(_inline(s[3:]), H2))
        elif s.startswith("### "):
            flush()
            story.append(Paragraph(_inline(s[4:]), H3))
        elif s.startswith("|"):
            flush()
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            t = _table(block, width)
            if t is not None:
                story.append(t)
                story.append(Spacer(1, 6))
            continue
        elif s.startswith("!["):
            flush()
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s)
            if m:
                path = os.path.join(base_dir, m.group(2))
                if os.path.exists(path):
                    from reportlab.lib.utils import ImageReader
                    iw, ih = ImageReader(path).getSize()
                    w = min(width, iw * 0.55)
                    h = w * ih / iw
                    if h > 21 * cm:
                        h = 21 * cm
                        w = h * iw / ih
                    story.append(KeepTogether([Image(path, width=w, height=h),
                                               Paragraph(_inline(m.group(1)), CAPTION), Spacer(1, 6)]))
        elif s.startswith(("- ", "* ")):
            flush()
            while i < len(lines) and lines[i].strip().startswith(("- ", "* ")):
                story.append(Paragraph("• " + _inline(lines[i].strip()[2:]), BODY))
                i += 1
            story.append(Spacer(1, 4))
            continue
        elif s == "---":
            flush()
            story.append(Spacer(1, 8))
        elif not s:
            flush()
        else:
            para.append(s)
        i += 1
    flush()
    doc.build(story)
    return pdf_path
