#!/usr/bin/env python3
"""
Build Script for Xcel GenAI Training and Implementation Reports
Generates:
  1. reports/Xcel_GenAI_Training_Report.docx (Complete Academic Document)
  2. reports/Xcel_GenAI_Training_Report.pdf (Complete PDF Document)
"""

import os
import sys
from pathlib import Path

# Add project root and backend to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "backend"))

from scripts.report_data import CHAPTERS

# Imports for DOCX
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

# Imports for PDF
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

REPORTS_DIR = ROOT_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
DIAGRAM_PATH = REPORTS_DIR / "Xcel_GenAI_Architecture.png"

# ==============================================================================
# DOCX GENERATION FUNCTION
# ==============================================================================

def set_cell_background(cell, hex_color):
    """Set background color of a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tc_pr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Set inner padding of a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tc_pr.append(tc_mar)

def generate_docx(chapters, output_path):
    print(f"[+] Generating DOCX report at: {output_path}")
    doc = Document()

    # Page Margins (1 inch)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Configure Header & Footer
    header = doc.sections[0].header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run("Xcel GenAI Multi-Modal RAG Microservice — Technical Training Report")
    hrun.font.name = "Arial"
    hrun.font.size = Pt(8.5)
    hrun.font.color.rgb = RGBColor(100, 116, 139)

    footer = doc.sections[0].footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    frun = fp.add_run("CONFIDENTIAL & PROPRIETARY — ACADEMIC TECHNICAL REPORT")
    frun.font.name = "Arial"
    frun.font.size = Pt(8)
    frun.font.color.rgb = RGBColor(148, 163, 184)

    for ch in chapters:
        # Chapter 1: Cover Page
        if ch.get("is_cover"):
            meta = ch["metadata"]
            
            # Top spacing
            for _ in range(2):
                doc.add_paragraph()

            # Institution Header
            inst_p = doc.add_paragraph()
            inst_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            inst_run = inst_p.add_run(meta["institution"].upper())
            inst_run.font.name = "Arial"
            inst_run.font.size = Pt(13)
            inst_run.font.bold = True
            inst_run.font.color.rgb = RGBColor(15, 23, 42)

            deg_p = doc.add_paragraph()
            deg_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            deg_run = deg_p.add_run(f"Internship Training Report submitted in partial fulfillment of the requirements for the award of\n{meta['degree']}")
            deg_run.font.name = "Arial"
            deg_run.font.size = Pt(10)
            deg_run.font.color.rgb = RGBColor(71, 85, 105)

            doc.add_paragraph()

            # Project Title Box
            title_p = doc.add_paragraph()
            title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            t_run = title_p.add_run(meta["title"])
            t_run.font.name = "Arial"
            t_run.font.size = Pt(18)
            t_run.font.bold = True
            t_run.font.color.rgb = RGBColor(30, 58, 138)

            sub_p = doc.add_paragraph()
            sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            sub_run = sub_p.add_run(meta["subtitle"])
            sub_run.font.name = "Arial"
            sub_run.font.size = Pt(12)
            sub_run.font.italic = True
            sub_run.font.color.rgb = RGBColor(71, 85, 105)

            for _ in range(2):
                doc.add_paragraph()

            # Student and Guide Table
            table = doc.add_table(rows=4, cols=2)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = True

            data_pairs = [
                ("Candidate / Student:", meta["student_name"]),
                ("University Registration No (USN):", meta["usn"]),
                ("Internal Faculty Mentor:", meta["internal_guide"]),
                ("External Technical Guide:", meta["external_guide"])
            ]

            for row_idx, (label, val) in enumerate(data_pairs):
                cell_lbl = table.rows[row_idx].cells[0]
                cell_val = table.rows[row_idx].cells[1]
                
                cell_lbl.text = label
                cell_lbl.paragraphs[0].runs[0].font.bold = True
                cell_lbl.paragraphs[0].runs[0].font.size = Pt(10)
                cell_lbl.paragraphs[0].runs[0].font.name = "Arial"
                cell_lbl.paragraphs[0].runs[0].font.color.rgb = RGBColor(15, 23, 42)

                cell_val.text = val
                cell_val.paragraphs[0].runs[0].font.size = Pt(10)
                cell_val.paragraphs[0].runs[0].font.name = "Arial"
                cell_val.paragraphs[0].runs[0].font.color.rgb = RGBColor(30, 41, 59)

            for _ in range(4):
                doc.add_paragraph()

            date_p = doc.add_paragraph()
            date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            d_run = date_p.add_run(f"{meta['academic_year']} • Submission Date: {meta['date']}")
            d_run.font.name = "Arial"
            d_run.font.size = Pt(10)
            d_run.font.color.rgb = RGBColor(100, 116, 139)

            doc.add_page_break()
            continue

        # Major Chapter Title (Heading 1)
        ch_title = f"Chapter {ch['num']}: {ch['title']}"
        h1 = doc.add_heading(level=1)
        h1_run = h1.add_run(ch_title)
        h1_run.font.name = "Arial"
        h1_run.font.size = Pt(16)
        h1_run.font.bold = True
        h1_run.font.color.rgb = RGBColor(30, 58, 138)
        h1.paragraph_format.space_before = Pt(12)
        h1.paragraph_format.space_after = Pt(8)

        # Process Sections
        for sec in ch.get("sections", []):
            if sec.get("heading"):
                h2 = doc.add_heading(level=2)
                h2_run = h2.add_run(sec["heading"])
                h2_run.font.name = "Arial"
                h2_run.font.size = Pt(12.5)
                h2_run.font.bold = True
                h2_run.font.color.rgb = RGBColor(15, 23, 42)
                h2.paragraph_format.space_before = Pt(10)
                h2.paragraph_format.space_after = Pt(4)

            for p_text in sec.get("content", []):
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(6)
                p.paragraph_format.line_spacing = 1.15
                
                # Check for bullet items
                if p_text.startswith("• "):
                    p.style = 'List Bullet'
                    run = p.add_run(p_text[2:])
                elif p_text.startswith("1. ") or p_text.startswith("2. ") or p_text.startswith("3. "):
                    p.style = 'List Number'
                    run = p.add_run(p_text[3:])
                else:
                    run = p.add_run(p_text)

                run.font.name = "Arial"
                run.font.size = Pt(10.5)
                run.font.color.rgb = RGBColor(30, 41, 59)

            # Insert Table if present
            if "table" in sec:
                tbl_data = sec["table"]
                t = doc.add_table(rows=len(tbl_data["rows"]) + 1, cols=len(tbl_data["headers"]))
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                t.style = 'Table Grid'
                
                # Format Header
                for col_idx, h_text in enumerate(tbl_data["headers"]):
                    cell = t.rows[0].cells[col_idx]
                    cell.text = h_text
                    set_cell_background(cell, "1E3A8A")
                    set_cell_margins(cell, top=120, bottom=120, left=150, right=150)
                    r = cell.paragraphs[0].runs[0]
                    r.font.name = "Arial"
                    r.font.bold = True
                    r.font.size = Pt(9.5)
                    r.font.color.rgb = RGBColor(255, 255, 255)

                # Format Rows
                for row_idx, r_data in enumerate(tbl_data["rows"]):
                    row = t.rows[row_idx + 1]
                    bg_col = "F8FAFC" if row_idx % 2 == 1 else "FFFFFF"
                    for col_idx, c_text in enumerate(r_data):
                        cell = row.cells[col_idx]
                        cell.text = str(c_text)
                        set_cell_background(cell, bg_col)
                        set_cell_margins(cell, top=80, bottom=80, left=150, right=150)
                        r = cell.paragraphs[0].runs[0]
                        r.font.name = "Arial"
                        r.font.size = Pt(9)
                        r.font.color.rgb = RGBColor(15, 23, 42)

                doc.add_paragraph()  # Spacing after table

            # Insert Image if present
            if "image_path" in sec and os.path.exists(sec["image_path"]):
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(12)
                p_img.paragraph_format.space_after = Pt(4)
                run_img = p_img.add_run()
                run_img.add_picture(sec["image_path"], width=Inches(6.2))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(12)
                run_cap = p_cap.add_run(sec.get("image_caption", "System Architecture"))
                run_cap.font.name = "Arial"
                run_cap.font.size = Pt(9.5)
                run_cap.font.italic = True
                run_cap.font.color.rgb = RGBColor(100, 116, 139)

        doc.add_page_break()

    doc.save(str(output_path))
    print(f"[✓] Successfully saved DOCX report ({os.path.getsize(output_path) / 1024:.1f} KB)")


# ==============================================================================
# PDF GENERATION WITH REPORTLAB
# ==============================================================================

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber == 1:
            return  # Suppress headers and footers on cover page
        
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))

        # Running Header
        self.drawString(54, 750, "Xcel GenAI Multi-Modal RAG Microservice — Technical Training Report")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(54, 744, 558, 744)

        # Running Footer
        self.line(54, 48, 558, 48)
        self.drawString(54, 36, "CONFIDENTIAL & PROPRIETARY — ACADEMIC TECHNICAL REPORT")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_str)
        self.restoreState()


def generate_pdf(chapters, output_path):
    print(f"[+] Generating PDF report at: {output_path}")

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Custom Typography Styles
    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#1E3A8A'),
        alignment=1,  # Center
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor('#475569'),
        alignment=1,
        spaceAfter=25
    )

    h1_style = ParagraphStyle(
        'ChapterH1',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=18,
        textColor=colors.HexColor('#1E3A8A'),
        spaceBefore=12,
        spaceAfter=10,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'SectionH2',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'ReportBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#1E293B'),
        spaceAfter=6
    )

    bullet_style = ParagraphStyle(
        'ReportBullet',
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4
    )

    table_header_style = ParagraphStyle(
        'TblHdr',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
        alignment=1
    )

    table_body_style = ParagraphStyle(
        'TblBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor('#0F172A')
    )

    caption_style = ParagraphStyle(
        'FigCaption',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor('#64748B'),
        alignment=1,
        spaceBefore=6,
        spaceAfter=12
    )

    story = []

    for ch in chapters:
        if ch.get("is_cover"):
            meta = ch["metadata"]
            story.append(Spacer(1, 40))
            story.append(Paragraph(meta["institution"].upper(), ParagraphStyle('InstHdr', parent=title_style, fontSize=12, leading=15, textColor=colors.HexColor('#0F172A'))))
            story.append(Spacer(1, 10))
            story.append(Paragraph(f"Internship Training Report submitted in partial fulfillment of the requirements for the award of<br/><b>{meta['degree']}</b>", ParagraphStyle('DegTxt', parent=subtitle_style, fontSize=9.5, leading=13, textColor=colors.HexColor('#475569'))))
            story.append(Spacer(1, 30))
            story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1E3A8A"), spaceBefore=5, spaceAfter=15))
            story.append(Paragraph(meta["title"], title_style))
            story.append(Paragraph(meta["subtitle"], subtitle_style))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceBefore=10, spaceAfter=30))
            story.append(Spacer(1, 40))

            # Metadata Table
            meta_table_data = [
                [Paragraph("<b>Candidate / Student:</b>", body_style), Paragraph(meta["student_name"], body_style)],
                [Paragraph("<b>University Registration (USN):</b>", body_style), Paragraph(meta["usn"], body_style)],
                [Paragraph("<b>Internal Faculty Mentor:</b>", body_style), Paragraph(meta["internal_guide"], body_style)],
                [Paragraph("<b>External Technical Lead:</b>", body_style), Paragraph(meta["external_guide"], body_style)]
            ]
            t_meta = Table(meta_table_data, colWidths=[200, 280])
            t_meta.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('BOTTOMPADDING', (0,0), (-1,-1), 6),
                ('TOPPADDING', (0,0), (-1,-1), 6),
                ('LINEBELOW', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0'))
            ]))
            story.append(t_meta)

            story.append(Spacer(1, 80))
            story.append(Paragraph(f"{meta['academic_year']} • Submission Date: {meta['date']}", ParagraphStyle('DateFoot', parent=caption_style, fontSize=9, textColor=colors.HexColor('#64748B'))))
            story.append(PageBreak())
            continue

        # Major Chapter Title
        story.append(Paragraph(f"Chapter {ch['num']}: {ch['title']}", h1_style))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#3B82F6"), spaceBefore=2, spaceAfter=10))

        for sec in ch.get("sections", []):
            if sec.get("heading"):
                story.append(Paragraph(sec["heading"], h2_style))

            for p_text in sec.get("content", []):
                if p_text.startswith("• "):
                    story.append(Paragraph(f"&bull; {p_text[2:]}", bullet_style))
                else:
                    story.append(Paragraph(p_text, body_style))

            # Table flowable
            if "table" in sec:
                tbl_data = sec["table"]
                hdr_row = [Paragraph(h, table_header_style) for h in tbl_data["headers"]]
                body_rows = []
                for row_idx, r in enumerate(tbl_data["rows"]):
                    body_rows.append([Paragraph(str(c), table_body_style) for c in r])

                # Calculate relative column widths
                col_count = len(tbl_data["headers"])
                avail_width = 504
                if col_count == 4:
                    col_widths = [110, 85, 130, 179]
                else:
                    col_widths = [avail_width / col_count] * col_count

                rl_table = Table([hdr_row] + body_rows, colWidths=col_widths, repeatRows=1)
                
                t_styles = [
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E3A8A')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('TOPPADDING', (0, 0), (-1, -1), 5),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                    ('LEFTPADDING', (0, 0), (-1, -1), 6),
                    ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1'))
                ]
                # Alternating row shading
                for r_idx in range(len(tbl_data["rows"])):
                    if r_idx % 2 == 1:
                        t_styles.append(('BACKGROUND', (0, r_idx + 1), (-1, r_idx + 1), colors.HexColor('#F8FAFC')))

                rl_table.setStyle(TableStyle(t_styles))
                story.append(Spacer(1, 6))
                story.append(rl_table)
                story.append(Spacer(1, 8))

            # Image flowable
            if "image_path" in sec and os.path.exists(sec["image_path"]):
                story.append(Spacer(1, 8))
                img = RLImage(sec["image_path"], width=500, height=312)
                story.append(img)
                story.append(Paragraph(sec.get("image_caption", "Architecture Diagram"), caption_style))

        story.append(PageBreak())

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[✓] Successfully saved PDF report ({os.path.getsize(output_path) / 1024:.1f} KB)")


def main():
    print("=" * 70)
    print("BUILDING ACADEMIC TRAINING AND IMPLEMENTATION REPORTS (21 CHAPTERS)")
    print("=" * 70)

    docx_path = REPORTS_DIR / "Xcel_GenAI_Training_Report.docx"
    pdf_path = REPORTS_DIR / "Xcel_GenAI_Training_Report.pdf"

    generate_docx(CHAPTERS, docx_path)
    generate_pdf(CHAPTERS, pdf_path)

    print("=" * 70)
    print("[✓] All report deliverables generated successfully in reports/")
    print(f"    - DOCX: {docx_path}")
    print(f"    - PDF:  {pdf_path}")
    print(f"    - MD:   {REPORTS_DIR / 'Xcel_GenAI_Technical_Summary.md'}")
    print(f"    - PNG:  {DIAGRAM_PATH}")
    print("=" * 70)

if __name__ == "__main__":
    main()
