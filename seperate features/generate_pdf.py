"""
Convert review_analysis.txt to a beautifully formatted PDF
Requirements:
    pip install reportlab
"""

import os
import re
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# ── CONFIG ────────────────────────────────────────────────────────────────────
INPUT_FILE  = "new_review_analysis.txt"
OUTPUT_FILE = "new_review_analysis.pdf"
# ─────────────────────────────────────────────────────────────────────────────

# ── COLOR PALETTE ─────────────────────────────────────────────────────────────
DARK_BLUE   = colors.HexColor("#1a2b4a")
MID_BLUE    = colors.HexColor("#2c5282")
ACCENT_BLUE = colors.HexColor("#4299e1")
LIGHT_GRAY  = colors.HexColor("#f7f8fa")
MID_GRAY    = colors.HexColor("#e2e8f0")
DARK_GRAY   = colors.HexColor("#4a5568")
GREEN       = colors.HexColor("#276749")
RED         = colors.HexColor("#9b2c2c")
ORANGE      = colors.HexColor("#c05621")
WHITE       = colors.white


def build_styles():
    base = getSampleStyleSheet()

    styles = {
        "title": ParagraphStyle(
            "ReportTitle",
            fontName="Helvetica-Bold",
            fontSize=24,
            textColor=WHITE,
            alignment=TA_CENTER,
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            fontName="Helvetica",
            fontSize=11,
            textColor=colors.HexColor("#bee3f8"),
            alignment=TA_CENTER,
            spaceAfter=4,
        ),
        "section_header": ParagraphStyle(
            "SectionHeader",
            fontName="Helvetica-Bold",
            fontSize=14,
            textColor=WHITE,
            spaceBefore=14,
            spaceAfter=8,
            leftIndent=0,
        ),
        "body": ParagraphStyle(
            "Body",
            fontName="Helvetica",
            fontSize=10,
            textColor=DARK_GRAY,
            spaceAfter=6,
            leading=15,
        ),
        "evidence": ParagraphStyle(
            "Evidence",
            fontName="Helvetica-Oblique",
            fontSize=9,
            textColor=colors.HexColor("#718096"),
            leftIndent=16,
            spaceAfter=3,
            leading=13,
        ),
        "video_title": ParagraphStyle(
            "VideoTitle",
            fontName="Helvetica-Bold",
            fontSize=10,
            textColor=DARK_BLUE,
            spaceAfter=3,
        ),
        "video_body": ParagraphStyle(
            "VideoBody",
            fontName="Helvetica",
            fontSize=9,
            textColor=DARK_GRAY,
            leading=13,
            spaceAfter=4,
        ),
    }
    return styles


def section_header_table(text: str, icon: str = "") -> Table:
    """Colored header bar for each section."""
    label = f"{icon}  {text}" if icon else text
    cell  = Paragraph(label, ParagraphStyle(
        "SH", fontName="Helvetica-Bold", fontSize=13,
        textColor=WHITE, leading=16,
    ))
    t = Table([[cell]], colWidths=[6.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, -1), MID_BLUE),
        ("ROUNDEDCORNERS", [6]),
        ("TOPPADDING",  (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING",  (0, 0), (-1, -1), 14),
    ]))
    return t


def tone_color(tone_str: str):
    t = tone_str.lower()
    if "positive" in t:
        return GREEN
    if "negative" in t:
        return RED
    return ORANGE


def parse_analysis(filepath: str) -> dict:
    """Parse the text report into structured sections."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    data = {"summary": "", "aspects": [], "comparisons": []}

    # ── Summary ───────────────────────────────────────────────────────────
    m = re.search(
        r"SECTION 1: COMBINED SUMMARY\s*[-=]+\s*(.*?)\s*(?=SECTION 2|$)",
        content, re.DOTALL
    )
    if m:
        data["summary"] = m.group(1).strip()

    # ── Aspects ───────────────────────────────────────────────────────────
    m2 = re.search(
        r"SECTION 2: ASPECT-BASED SENTIMENT ANALYSIS\s*[-=]+\s*(.*?)\s*(?=SECTION 3|$)",
        content, re.DOTALL
    )
    if m2:
        block = m2.group(1)
        # Each aspect starts with a bullet line
        entries = re.split(r"\n(?=🔹)", block)
        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            lines = entry.splitlines()
            header_line = lines[0] if lines else ""
            # Parse "🔹 Aspect → Overall"
            hm = re.match(r"🔹\s*(.+?)\s*→\s*(.+)", header_line)
            if not hm:
                continue
            aspect  = hm.group(1).strip()
            overall = hm.group(2).strip()
            # Parse mention counts
            counts  = {"positive": 0, "negative": 0, "neutral": 0}
            evidence_lines = []
            for line in lines[1:]:
                cm = re.search(r"Positive:\s*(\d+).*?Negative:\s*(\d+).*?Neutral:\s*(\d+)", line)
                if cm:
                    counts["positive"] = int(cm.group(1))
                    counts["negative"] = int(cm.group(2))
                    counts["neutral"]  = int(cm.group(3))
                if "└─" in line:
                    ev = line.replace("└─", "").strip().strip('"')
                    evidence_lines.append(ev)
            data["aspects"].append({
                "aspect":   aspect,
                "overall":  overall,
                "counts":   counts,
                "evidence": evidence_lines,
            })

    # ── Comparisons ───────────────────────────────────────────────────────
    m3 = re.search(
        r"SECTION 3: COMPARISON ACROSS ALL REVIEWS\s*[-=]+\s*(.*?)\s*(?======|$)",
        content, re.DOTALL
    )
    if m3:
        block = m3.group(1)
        entries = re.split(r"\n(?=\[\d+\])", block)
        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            lines = entry.splitlines()
            title_line = lines[0] if lines else ""
            tm = re.match(r"\[(\d+)\]\s*(.*)", title_line)
            video_name = tm.group(2).strip() if tm else title_line
            tone    = ""
            summary = ""
            for line in lines[1:]:
                if "Tone" in line:
                    tone = re.sub(r".*?Tone\s*:\s*", "", line).strip()
                if "Summary" in line:
                    summary = re.sub(r".*?Summary\s*:\s*", "", line).strip()
            data["comparisons"].append({
                "video":   video_name,
                "tone":    tone,
                "summary": summary,
            })

    return data


def build_pdf(data: dict, output_path: str):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    styles = build_styles()
    story  = []

    # ── COVER HEADER ──────────────────────────────────────────────────────
    header_data = [[
        Paragraph("PRODUCT REVIEW ANALYSIS", styles["title"]),
    ]]
    header_table = Table(header_data, colWidths=[6.5 * inch])
    header_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), DARK_BLUE),
        ("TOPPADDING",    (0, 0), (-1, -1), 24),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING",   (0, 0), (-1, -1), 20),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 20),
    ]))
    story.append(header_table)

    # Date sub-banner
    date_data = [[
        Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y  %H:%M')}", styles["subtitle"]),
    ]]
    date_table = Table(date_data, colWidths=[6.5 * inch])
    date_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), DARK_BLUE),
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 18),
        ("LEFTPADDING",   (0, 0), (-1, -1), 20),
    ]))
    story.append(date_table)
    story.append(Spacer(1, 20))

    # ── SECTION 1: COMBINED SUMMARY ───────────────────────────────────────
    story.append(section_header_table("Section 1: Combined Summary", "📋"))
    story.append(Spacer(1, 10))

    summary_text = data["summary"] or "No summary available."
    # Light background box for summary
    summary_para = Paragraph(summary_text, styles["body"])
    summary_box  = Table([[summary_para]], colWidths=[6.5 * inch])
    summary_box.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), LIGHT_GRAY),
        ("TOPPADDING",    (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LEFTPADDING",   (0, 0), (-1, -1), 14),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 14),
        ("BOX",           (0, 0), (-1, -1), 1, MID_GRAY),
        ("ROUNDEDCORNERS", [6]),
    ]))
    story.append(summary_box)
    story.append(Spacer(1, 20))

    # ── SECTION 2: ASPECT TABLE ───────────────────────────────────────────
    story.append(section_header_table("Section 2: Aspect-Based Sentiment Analysis", "📊"))
    story.append(Spacer(1, 10))

    if data["aspects"]:
        # Table header
        table_data = [[
            Paragraph("<b>Aspect</b>",   ParagraphStyle("TH", fontName="Helvetica-Bold", fontSize=10, textColor=WHITE)),
            Paragraph("<b>Overall</b>",  ParagraphStyle("TH", fontName="Helvetica-Bold", fontSize=10, textColor=WHITE)),
            Paragraph("<b>Pos</b>",      ParagraphStyle("TH", fontName="Helvetica-Bold", fontSize=10, textColor=WHITE, alignment=TA_CENTER)),
            Paragraph("<b>Neg</b>",      ParagraphStyle("TH", fontName="Helvetica-Bold", fontSize=10, textColor=WHITE, alignment=TA_CENTER)),
            Paragraph("<b>Neutral</b>",  ParagraphStyle("TH", fontName="Helvetica-Bold", fontSize=10, textColor=WHITE, alignment=TA_CENTER)),
        ]]

        row_colors = []
        for i, asp in enumerate(data["aspects"]):
            overall = asp["overall"]
            c       = asp["counts"]
            oc      = tone_color(overall)
            overall_para = Paragraph(
                overall,
                ParagraphStyle("OV", fontName="Helvetica-Bold", fontSize=9,
                               textColor=oc)
            )
            table_data.append([
                Paragraph(asp["aspect"], ParagraphStyle("AS", fontName="Helvetica-Bold", fontSize=9, textColor=DARK_BLUE)),
                overall_para,
                Paragraph(str(c["positive"]), ParagraphStyle("N", fontName="Helvetica", fontSize=9, alignment=TA_CENTER, textColor=GREEN)),
                Paragraph(str(c["negative"]), ParagraphStyle("N", fontName="Helvetica", fontSize=9, alignment=TA_CENTER, textColor=RED)),
                Paragraph(str(c["neutral"]),  ParagraphStyle("N", fontName="Helvetica", fontSize=9, alignment=TA_CENTER, textColor=DARK_GRAY)),
            ])
            bg = LIGHT_GRAY if i % 2 == 0 else WHITE
            row_colors.append(("BACKGROUND", (0, i + 1), (-1, i + 1), bg))

        aspect_table = Table(
            table_data,
            colWidths=[1.4*inch, 1.8*inch, 0.8*inch, 0.8*inch, 0.9*inch],
            repeatRows=1,
        )
        ts = [
            ("BACKGROUND",    (0, 0), (-1, 0), MID_BLUE),
            ("TOPPADDING",    (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING",   (0, 0), (-1, -1), 10),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
            ("GRID",          (0, 0), (-1, -1), 0.5, MID_GRAY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
        ] + row_colors
        aspect_table.setStyle(TableStyle(ts))
        story.append(aspect_table)

        # Evidence quotes below table
        story.append(Spacer(1, 10))
        for asp in data["aspects"]:
            if asp["evidence"]:
                story.append(Paragraph(
                    f"<b>{asp['aspect']}</b>",
                    ParagraphStyle("EH", fontName="Helvetica-Bold", fontSize=9,
                                   textColor=DARK_BLUE, spaceBefore=6)
                ))
                for ev in asp["evidence"]:
                    clean_ev = ev.replace('"', '').replace("'", "").strip()
                    story.append(Paragraph(f"&quot;{clean_ev}&quot;", styles["evidence"]))

    story.append(Spacer(1, 20))
    story.append(PageBreak())

    # ── SECTION 3: COMPARISON ─────────────────────────────────────────────
    story.append(section_header_table("Section 3: Comparison Across All Reviews", "🆚"))
    story.append(Spacer(1, 12))

    for i, comp in enumerate(data["comparisons"], 1):
        # Card per video
        tone_col = tone_color(comp["tone"])
        card_rows = [
            [
                Paragraph(f"#{i}  {comp['video'][:70]}", styles["video_title"]),
                Paragraph(comp["tone"], ParagraphStyle(
                    "Tone", fontName="Helvetica-Bold", fontSize=10,
                    textColor=tone_col, alignment=TA_LEFT
                )),
            ],
            [
                Paragraph(
                    comp["summary"] or "No summary.",
                    styles["video_body"]
                ),
                "",
            ],
        ]
        card = Table(card_rows, colWidths=[3.5 * inch, 3.0 * inch])
        card.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), LIGHT_GRAY),
            ("BACKGROUND",    (0, 1), (-1, 1), WHITE),
            ("TOPPADDING",    (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING",   (0, 0), (-1, -1), 12),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
            ("SPAN",          (0, 1), (1, 1)),
            ("BOX",           (0, 0), (-1, -1), 1, MID_GRAY),
            ("LINEBELOW",     (0, 0), (-1, 0), 1, MID_GRAY),
        ]))
        story.append(card)
        story.append(Spacer(1, 8))

    # ── FOOTER LINE ───────────────────────────────────────────────────────
    story.append(Spacer(1, 16))
    story.append(HRFlowable(width="100%", thickness=1, color=MID_GRAY))
    story.append(Paragraph(
        "Generated by Video Review Analyzer",
        ParagraphStyle("Footer", fontName="Helvetica", fontSize=8,
                       textColor=colors.HexColor("#a0aec0"), alignment=TA_CENTER,
                       spaceBefore=6)
    ))

    doc.build(story)
    print(f"✅ PDF saved to: {output_path}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"❌ '{INPUT_FILE}' not found. Run the analyzer first!")
    else:
        print(f"📄 Reading {INPUT_FILE}...")
        data = parse_analysis(INPUT_FILE)
        print(f"  ✅ Found {len(data['aspects'])} aspects, {len(data['comparisons'])} reviews")
        print("🖨️  Building PDF...")
        build_pdf(data, OUTPUT_FILE)