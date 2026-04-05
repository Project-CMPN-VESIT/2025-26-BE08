"""
Convert review_analysis.txt → beautifully formatted PDF
Requirements:
    pip install reportlab
"""

import os
import re
from datetime import datetime

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, HRFlowable, PageBreak
)

# ── CONFIG ────────────────────────────────────────────────────────────────────
INPUT_FILE  = "new_review_analysis.txt"
OUTPUT_FILE = "new_review_analysis.pdf"
# ─────────────────────────────────────────────────────────────────────────────

# ── COLORS ───────────────────────────────────────────────────────────────────
DARK_BLUE   = colors.HexColor("#1a2b4a")
MID_BLUE    = colors.HexColor("#2c5282")
ACCENT_BLUE = colors.HexColor("#4299e1")
LIGHT_GRAY  = colors.HexColor("#f7f8fa")
MID_GRAY    = colors.HexColor("#e2e8f0")
DARK_GRAY   = colors.HexColor("#4a5568")
GREEN       = colors.HexColor("#276749")
GREEN_BG    = colors.HexColor("#f0fff4")
RED         = colors.HexColor("#9b2c2c")
RED_BG      = colors.HexColor("#fff5f5")
ORANGE      = colors.HexColor("#c05621")
ORANGE_BG   = colors.HexColor("#fffaf0")
WHITE       = colors.white
LIGHT_BLUE  = colors.HexColor("#bee3f8")


# ── STYLES ───────────────────────────────────────────────────────────────────

def make_styles():
    return {
        "cover_title": ParagraphStyle(
            "CoverTitle", fontName="Helvetica-Bold", fontSize=26,
            textColor=WHITE, alignment=TA_CENTER, spaceAfter=6,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub", fontName="Helvetica", fontSize=11,
            textColor=LIGHT_BLUE, alignment=TA_CENTER, spaceAfter=4,
        ),
        "section_hdr": ParagraphStyle(
            "SectionHdr", fontName="Helvetica-Bold", fontSize=13,
            textColor=WHITE, leading=16,
        ),
        "body": ParagraphStyle(
            "Body", fontName="Helvetica", fontSize=10,
            textColor=DARK_GRAY, spaceAfter=6, leading=15,
        ),
        "evidence": ParagraphStyle(
            "Evidence", fontName="Helvetica-Oblique", fontSize=9,
            textColor=colors.HexColor("#718096"),
            leftIndent=14, spaceAfter=3, leading=13,
        ),
        "video_name": ParagraphStyle(
            "VideoName", fontName="Helvetica-Bold", fontSize=10,
            textColor=DARK_BLUE, spaceAfter=2,
        ),
        "video_body": ParagraphStyle(
            "VideoBody", fontName="Helvetica", fontSize=9,
            textColor=DARK_GRAY, leading=13, spaceAfter=3,
        ),
        "footer": ParagraphStyle(
            "Footer", fontName="Helvetica", fontSize=8,
            textColor=colors.HexColor("#a0aec0"), alignment=TA_CENTER,
            spaceBefore=6,
        ),
    }


# ── HELPERS ───────────────────────────────────────────────────────────────────

def section_banner(label: str, icon: str, styles: dict) -> Table:
    """Colored full-width section header bar."""
    cell = Paragraph(f"{icon}  {label}", styles["section_hdr"])
    t = Table([[cell]], colWidths=[6.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), MID_BLUE),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING",   (0, 0), (-1, -1), 14),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 14),
    ]))
    return t


def safe(text: str) -> str:
    """Strip non-ASCII chars and XML-unsafe chars for ReportLab."""
    text = re.sub(r"[^\x00-\x7F]+", " ", text)   # remove non-ASCII (emojis etc.)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.strip()


def tone_colors(tone_str: str):
    t = tone_str.lower()
    if "positive" in t:
        return GREEN, GREEN_BG
    if "negative" in t:
        return RED, RED_BG
    return ORANGE, ORANGE_BG


def verdict_colors(overall: str):
    o = overall.lower()
    if "positive" in o:
        return GREEN, GREEN_BG
    if "negative" in o:
        return RED, RED_BG
    if "neutral" in o or "mixed" in o:
        return ORANGE, ORANGE_BG
    return DARK_GRAY, LIGHT_GRAY


# ── PARSER ────────────────────────────────────────────────────────────────────

def parse_report(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    data = {"summary": "", "aspects": [], "comparisons": []}

    # Section 1 — Summary
    m = re.search(
        r"SECTION 1: COMBINED SUMMARY\s*[-=]+\s*(.*?)\s*(?=SECTION 2|$)",
        content, re.DOTALL
    )
    if m:
        data["summary"] = m.group(1).strip()

    # Section 2 — Aspects
    m2 = re.search(
        r"SECTION 2: ASPECT-BASED SENTIMENT ANALYSIS\s*[-=]+\s*(.*?)\s*(?=SECTION 3|$)",
        content, re.DOTALL
    )
    if m2:
        block   = m2.group(1)
        entries = re.split(r"\n(?=\U0001f539|\U0001f4ca|[A-Z][a-z/]+\s+\u2192)", block)
        # Also try plain line split on lines starting with a bullet marker
        entries = re.split(r"\n(?=\S.*?\u2192)", block)

        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            lines = entry.splitlines()

            # Header line: "🔹 Aspect → Overall verdict"
            hdr = lines[0]
            hm  = re.search(r"([A-Za-z/\s]+?)\s*\u2192\s*(.+)", hdr)
            if not hm:
                continue
            aspect  = hm.group(1).strip().lstrip("\U0001f539").strip()
            overall = hm.group(2).strip()

            # Breakdown line
            pos_pct = neg_pct = neu_pct = 0.0
            total   = 0
            evidence_list = []

            for line in lines[1:]:
                bm = re.search(
                    r"(\d+\.?\d*)%.*?(\d+\.?\d*)%.*?(\d+\.?\d*)%.*?total[:\s]+(\d+)",
                    line
                )
                if bm:
                    pos_pct = float(bm.group(1))
                    neg_pct = float(bm.group(2))
                    neu_pct = float(bm.group(3))
                    total   = int(bm.group(4))
                if "\u2514\u2500" in line or "+-" in line:
                    ev = re.sub(r".*?[\u2514\u2500\-]+\s*", "", line).strip().strip('"')
                    if ev:
                        evidence_list.append(ev)

            if aspect:
                data["aspects"].append({
                    "aspect":   aspect,
                    "overall":  overall,
                    "pos_pct":  pos_pct,
                    "neg_pct":  neg_pct,
                    "neu_pct":  neu_pct,
                    "total":    total,
                    "evidence": evidence_list,
                })

    # Section 3 — Comparisons
    m3 = re.search(
        r"SECTION 3: COMPARISON ACROSS ALL REVIEWS\s*[-=]+\s*(.*?)\s*(?:={5,}|$)",
        content, re.DOTALL
    )
    if m3:
        block   = m3.group(1)
        entries = re.split(r"\n(?=\[\d+\])", block)
        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            lines = entry.splitlines()
            title_line = lines[0]
            tm    = re.match(r"\[(\d+)\]\s*(.*)", title_line)
            vname = tm.group(2).strip() if tm else title_line.strip()
            tone    = ""
            summary = ""
            for line in lines[1:]:
                if re.search(r"Tone\s*:", line):
                    tone = re.sub(r".*?Tone\s*:\s*", "", line).strip()
                if re.search(r"Summary\s*:", line):
                    summary = re.sub(r".*?Summary\s*:\s*", "", line).strip()
            data["comparisons"].append({
                "video":   vname,
                "tone":    tone,
                "summary": summary,
            })

    return data


# ── PDF BUILDER ───────────────────────────────────────────────────────────────

def build_pdf(data: dict, output_path: str):
    doc = SimpleDocTemplate(
        output_path, pagesize=letter,
        leftMargin=0.75*inch, rightMargin=0.75*inch,
        topMargin=0.75*inch,  bottomMargin=0.75*inch,
    )
    styles = make_styles()
    story  = []

    # ── COVER HEADER ──────────────────────────────────────────────────────
    cover = Table(
        [[Paragraph("PRODUCT REVIEW ANALYSIS", styles["cover_title"])]],
        colWidths=[6.5 * inch]
    )
    cover.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), DARK_BLUE),
        ("TOPPADDING",    (0, 0), (-1, -1), 26),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 20),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 20),
    ]))
    story.append(cover)

    date_bar = Table(
        [[Paragraph(
            f"Generated: {datetime.now().strftime('%B %d, %Y  |  %H:%M')}",
            styles["cover_sub"]
        )]],
        colWidths=[6.5 * inch]
    )
    date_bar.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), DARK_BLUE),
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 20),
        ("LEFTPADDING",   (0, 0), (-1, -1), 20),
    ]))
    story.append(date_bar)
    story.append(Spacer(1, 22))

    # ── SECTION 1: SUMMARY ────────────────────────────────────────────────
    story.append(section_banner("Section 1: Combined Summary", "SUMMARY", styles))
    story.append(Spacer(1, 10))

    summary_text = safe(data["summary"]) or "No summary available."
    box = Table(
        [[Paragraph(summary_text, styles["body"])]],
        colWidths=[6.5 * inch]
    )
    box.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), LIGHT_GRAY),
        ("BOX",           (0, 0), (-1, -1), 1, MID_GRAY),
        ("TOPPADDING",    (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
        ("LEFTPADDING",   (0, 0), (-1, -1), 16),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 16),
    ]))
    story.append(box)
    story.append(Spacer(1, 24))

    # ── SECTION 2: ASPECT TABLE ───────────────────────────────────────────
    story.append(section_banner("Section 2: Aspect-Based Sentiment Analysis", "ANALYSIS", styles))
    story.append(Spacer(1, 10))

    if data["aspects"]:
        # Table header row
        hdr_style = ParagraphStyle(
            "TH", fontName="Helvetica-Bold", fontSize=9,
            textColor=WHITE, alignment=TA_CENTER
        )
        tbl_data = [[
            Paragraph("Aspect",    hdr_style),
            Paragraph("Verdict",   hdr_style),
            Paragraph("Positive",  hdr_style),
            Paragraph("Negative",  hdr_style),
            Paragraph("Neutral",   hdr_style),
            Paragraph("Sentences", hdr_style),
        ]]

        for asp in data["aspects"]:
            vc, vbg  = verdict_colors(asp["overall"])
            overall_clean = re.sub(r"[^\x00-\x7F%.()\s\w+-]+", "", asp["overall"]).strip()

            tbl_data.append([
                Paragraph(
                    safe(asp["aspect"]),
                    ParagraphStyle("AN", fontName="Helvetica-Bold",
                                   fontSize=9, textColor=DARK_BLUE)
                ),
                Paragraph(
                    overall_clean,
                    ParagraphStyle("AV", fontName="Helvetica-Bold",
                                   fontSize=9, textColor=vc)
                ),
                Paragraph(
                    f"{asp['pos_pct']:.1f}%",
                    ParagraphStyle("AP", fontName="Helvetica-Bold",
                                   fontSize=9, textColor=GREEN, alignment=TA_CENTER)
                ),
                Paragraph(
                    f"{asp['neg_pct']:.1f}%",
                    ParagraphStyle("AN2", fontName="Helvetica-Bold",
                                   fontSize=9, textColor=RED, alignment=TA_CENTER)
                ),
                Paragraph(
                    f"{asp['neu_pct']:.1f}%",
                    ParagraphStyle("ANe", fontName="Helvetica",
                                   fontSize=9, textColor=ORANGE, alignment=TA_CENTER)
                ),
                Paragraph(
                    str(asp["total"]),
                    ParagraphStyle("AT", fontName="Helvetica",
                                   fontSize=9, textColor=DARK_GRAY, alignment=TA_CENTER)
                ),
            ])

        asp_table = Table(
            tbl_data,
            colWidths=[1.3*inch, 1.7*inch, 0.85*inch, 0.85*inch, 0.85*inch, 0.95*inch],
            repeatRows=1,
        )
        asp_table.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0),  MID_BLUE),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
            ("GRID",          (0, 0), (-1, -1), 0.5, MID_GRAY),
            ("TOPPADDING",    (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING",   (0, 0), (-1, -1), 8),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(asp_table)

        # Evidence quotes below the table
        story.append(Spacer(1, 14))
        ev_header = ParagraphStyle(
            "EvHdr", fontName="Helvetica-Bold", fontSize=9,
            textColor=MID_BLUE, spaceBefore=8, spaceAfter=2
        )
        for asp in data["aspects"]:
            if asp["evidence"]:
                story.append(Paragraph(safe(asp["aspect"]), ev_header))
                for ev in asp["evidence"]:
                    story.append(Paragraph(
                        f'&quot;{safe(ev)}&quot;',
                        styles["evidence"]
                    ))

    story.append(Spacer(1, 20))
    story.append(PageBreak())

    # ── SECTION 3: COMPARISON ─────────────────────────────────────────────
    story.append(section_banner("Section 3: Comparison Across All Reviews", "COMPARISON", styles))
    story.append(Spacer(1, 14))

    for i, comp in enumerate(data["comparisons"], 1):
        tc, tbg = tone_colors(comp["tone"])
        tone_clean = re.sub(r"[^\x00-\x7F%.()\s\w+-]+", "", comp["tone"]).strip()

        # Card: top row = video name + tone pill, bottom row = summary
        card = Table(
            [
                [
                    Paragraph(
                        f"#{i}  {safe(comp['video'])[:70]}",
                        styles["video_name"]
                    ),
                    Paragraph(
                        tone_clean,
                        ParagraphStyle(
                            "Tone", fontName="Helvetica-Bold", fontSize=10,
                            textColor=tc, alignment=TA_LEFT
                        )
                    ),
                ],
                [
                    Paragraph(
                        safe(comp["summary"]) or "No summary.",
                        styles["video_body"]
                    ),
                    "",
                ],
            ],
            colWidths=[3.5 * inch, 3.0 * inch],
        )
        card.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), LIGHT_GRAY),
            ("BACKGROUND",    (0, 1), (-1, 1), WHITE),
            ("LINEBELOW",     (0, 0), (-1, 0), 0.5, MID_GRAY),
            ("BOX",           (0, 0), (-1, -1), 1, MID_GRAY),
            ("SPAN",          (0, 1), (1, 1)),
            ("TOPPADDING",    (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING",   (0, 0), (-1, -1), 12),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(card)
        story.append(Spacer(1, 8))

    # ── FOOTER ────────────────────────────────────────────────────────────
    story.append(Spacer(1, 16))
    story.append(HRFlowable(width="100%", thickness=1, color=MID_GRAY))
    story.append(Paragraph(
        "Generated by Video Review Analyzer",
        styles["footer"]
    ))

    doc.build(story)
    print(f"✅ PDF saved → {output_path}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: '{INPUT_FILE}' not found. Run the analyzer first!")
    else:
        print(f"Parsing {INPUT_FILE}...")
        data = parse_report(INPUT_FILE)
        print(f"  Found: {len(data['aspects'])} aspects, "
              f"{len(data['comparisons'])} reviews")
        print("Building PDF...")
        build_pdf(data, OUTPUT_FILE)