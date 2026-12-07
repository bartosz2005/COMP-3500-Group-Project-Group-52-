from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from xml.sax.saxutils import escape as xml_escape
import base64
import numpy as np
import pandas as pd

MAX_REPORT_ROWS = 300


@dataclass
class ReportItem:
    title: str
    text: str
    source: str
    table: pd.DataFrame | None = None
    png: bytes | None = None
    notes: str = ''
    recipe: dict | None = None


def _fmt(value):
    try:
        if value is None or pd.isna(value):
            return 'N/A'
    except (TypeError, ValueError):
        pass
    if isinstance(value, (float, np.floating)):
        return f'{value:.6g}'
    return str(value)


def _truncate(table):
    shown = table.head(MAX_REPORT_ROWS)
    note = ''
    if len(table) > MAX_REPORT_ROWS:
        note = f'Showing the first {MAX_REPORT_ROWS} of {len(table)} rows.'
    return shown, note


def build_report(items, filename, rows):
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
             '<title>Statistical Analysis Report</title><style>',
             'body{font:15px Arial,sans-serif;max-width:1000px;margin:35px auto;padding:0 20px;color:#24364b}',
             'h1{border-bottom:3px solid #3e71c5;padding-bottom:14px}h2{margin-top:35px}',
             'table{border-collapse:collapse;font-size:14px}th,td{border:1px solid #ccd3dd;padding:8px;text-align:right}',
             'th{background:#edf2fb}img{max-width:100%}.meta,.notes{color:#526173;line-height:1.5}',
             '@media print{body{margin:0}h2{break-after:avoid}table,img{break-inside:avoid}}',
             '</style></head><body><h1>Statistical Analysis Report</h1>']
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    parts.append(f'<p class="meta">File: {escape(str(filename))} | Working rows at export: {int(rows)} | Generated: {stamp}</p>')
    parts.append('<p class="meta">Results are snapshots from the specified filters. They may use different subsets. Missing and non-finite numeric values are excluded. No causal claim is implied.</p>')
    for i, item in enumerate(items, 1):
        parts.append(f'<section><h2>{i}. {escape(item.title)}</h2><p>{escape(item.text)}</p>')
        parts.append(f'<p class="meta">{escape(item.source)}</p>')
        if item.table is not None:
            shown, note = _truncate(item.table)
            parts.append(shown.to_html(index=False, escape=True, border=0, na_rep='N/A',
                                       float_format=lambda v: f'{v:.6g}'))
            if note:
                parts.append(f'<p class="meta">{escape(note)}</p>')
        if item.png:
            b64 = base64.b64encode(item.png).decode('ascii')
            parts.append(f'<img alt="{escape(item.title, quote=True)}" src="data:image/png;base64,{b64}">')
        if item.notes:
            parts.append(f'<p class="notes">{escape(item.notes)}</p>')
        parts.append('</section>')
    parts.append('</body></html>')
    return ''.join(parts).encode('utf-8')


def build_pdf(items, filename, rows):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    body = ParagraphStyle('body', parent=styles['BodyText'], fontSize=9.5, leading=13)
    meta = ParagraphStyle('meta', parent=body, fontSize=8, leading=11, textColor=colors.HexColor('#526173'))
    cell = ParagraphStyle('cell', parent=body, fontSize=7.5, leading=9.5)
    head = ParagraphStyle('head', parent=cell, fontName='Helvetica-Bold')
    heading = ParagraphStyle('heading', parent=styles['Heading2'], fontSize=13,
                             textColor=colors.HexColor('#204b75'), spaceBefore=10)

    def para(text, style=body):
        return Paragraph(xml_escape(str(text)), style)

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title='Statistical Analysis Report')
    width = A4[0] - 3.6 * cm
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    story = [Paragraph('Statistical Analysis Report', styles['Title']),
             para(f'File: {filename} | Working rows at export: {int(rows)} | Generated: {stamp}', meta),
             para('Results are snapshots from the specified filters and may use different subsets. Missing and '
                  'non-finite numeric values are excluded. No causal claim is implied.', meta)]
    for number, item in enumerate(items, 1):
        story += [para(f'{number}. {item.title}', heading), para(item.text), para(item.source, meta)]
        if item.table is not None:
            shown, note = _truncate(item.table)
            columns = list(shown.columns)
            blocks = [columns] if len(columns) <= 7 else [[columns[0]] + columns[i:i + 6]
                                                         for i in range(1, len(columns), 6)]
            for block in blocks:
                data = [[para(c, head) for c in block]]
                for _, row in shown[block].iterrows():
                    data.append([para(_fmt(row[c]), cell) for c in block])
                table = Table(data, colWidths=[width / len(block)] * len(block), repeatRows=1)
                table.setStyle(TableStyle([('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#ccd3dd')),
                                           ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#edf2fb')),
                                           ('VALIGN', (0, 0), (-1, -1), 'TOP')]))
                story += [Spacer(1, 4), table]
            if note:
                story.append(para(note, meta))
        if item.png:
            w, h = ImageReader(BytesIO(item.png)).getSize()
            target = min(width, 16 * cm)
            story += [Spacer(1, 4), Image(BytesIO(item.png), width=target, height=target * h / w)]
        if item.notes:
            story.append(para(item.notes, meta))
    doc.build(story)
    return buffer.getvalue()
