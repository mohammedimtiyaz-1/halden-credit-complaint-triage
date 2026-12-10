"""Render the verified six-heading memo as a single-page PDF (optional ReportLab)."""
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from pypdf import PdfReader

root = Path(__file__).resolve().parent
source = (root / 'memo.md').read_text()
if 'PENDING' in source:
    raise SystemExit('Finish and verify the live evidence before rendering the final memo')
out = root / 'output/pdf/halden-credit-memo.pdf'
out.parent.mkdir(parents=True, exist_ok=True)
body = ParagraphStyle('body', fontName='Helvetica', fontSize=10.2, leading=12.5,
                      textColor=colors.HexColor('#243244'), spaceAfter=5, alignment=TA_LEFT)
heading = ParagraphStyle('heading', parent=body, fontName='Helvetica-Bold',
                         fontSize=11, leading=13, spaceBefore=6, spaceAfter=4)
title = ParagraphStyle('title', parent=heading, fontSize=17, leading=20, spaceAfter=8)
story = []
lines = source.splitlines()
i = 0
while i < len(lines):
    line = lines[i].strip()
    if not line:
        i += 1
        continue
    if line.startswith('# '):
        story.append(Paragraph(escape(line[2:]), title))
    elif line.startswith('## '):
        story.append(Paragraph(escape(line[3:]), heading))
    elif line.startswith('|'):
        data = []
        while i < len(lines) and lines[i].strip().startswith('|'):
            cells = [x.strip() for x in lines[i].strip().strip('|').split('|')]
            if not all(set(x) <= set('-: ') for x in cells):
                data.append([Paragraph(escape(x), body) for x in cells])
            i += 1
        table = Table(data, colWidths=[235, 74, 72, 118])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef5')),
            ('LINEBELOW', (0, 0), (-1, 0), .5, colors.HexColor('#a3b2c4')),
            ('LINEBELOW', (0, -1), (-1, -1), .4, colors.HexColor('#cbd5e1')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ]))
        story.extend([table, Spacer(1, 5)])
        continue
    else:
        paragraph = [line]
        while i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].startswith(('#', '|')):
            i += 1
            paragraph.append(lines[i].strip())
        story.append(Paragraph(escape(' '.join(paragraph)), body))
    i += 1
SimpleDocTemplate(str(out), pagesize=A4, rightMargin=42, leftMargin=42,
                  topMargin=32, bottomMargin=32, title='Halden Credit: Complaint Desk Triage',
                  author='Mohammed Imtiyaz').build(story)
if len(PdfReader(out).pages) != 1:
    raise SystemExit('Memo overflow: adjust layout before delivery')
print('Verified one-page memo:', out)
