"""
SCALE-Former SRM University-AP B.Tech UROP Report DOCX Generator
Generates a complete, beautiful Word document (.docx) with embedded high-resolution figures,
custom-styled tables, certified numbers, mathematical equations, and 23 IEEE references.
"""

import os
import re
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

TEMPLATE_PATH = r"C:\Users\vyshn\.gemini\antigravity\brain\f3172de1-2fd0-4bfa-8705-a91101714264\.user_uploaded\media_1795600736403_a6748394.docx"
LATEX_SOURCE_PATH = r"C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\complete_report_all_in_one.tex"
FIG_DIR = r"C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\figures"

OUTPUT_PATH_DOCS = r"C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\SCALE_Former_SRMAP_UROP_Report.docx"
OUTPUT_PATH_ARTIFACTS = r"C:\Users\vyshn\.gemini\antigravity\brain\f3172de1-2fd0-4bfa-8705-a91101714264\SCALE_Former_SRMAP_UROP_Report.docx"

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=140, right=140):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def style_table(table, col_widths=None):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = table._tbl.tblPr
    tblBorders = OxmlElement('w:tblBorders')
    
    top = OxmlElement('w:top')
    top.set(qn('w:val'), 'single')
    top.set(qn('w:sz'), '12')
    top.set(qn('w:space'), '0')
    top.set(qn('w:color'), '1B365D')
    tblBorders.append(top)
    
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '12')
    bottom.set(qn('w:space'), '0')
    bottom.set(qn('w:color'), '1B365D')
    tblBorders.append(bottom)
    
    insideH = OxmlElement('w:insideH')
    insideH.set(qn('w:val'), 'single')
    insideH.set(qn('w:sz'), '4')
    insideH.set(qn('w:space'), '0')
    insideH.set(qn('w:color'), 'BDC3C7')
    tblBorders.append(insideH)
    
    tblPr.append(tblBorders)
    
    # Header row
    header_tr = table.rows[0]._tr.get_or_add_trPr()
    header_tr.append(OxmlElement('w:tblHeader'))
    
    for cell in table.rows[0].cells:
        set_cell_background(cell, 'EAECEE')
        set_cell_margins(cell, top=120, bottom=120, left=140, right=140)
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
                r.font.name = 'Palatino Linotype'
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
                
    for row_idx, row in enumerate(table.rows[1:], start=1):
        bg = 'F8F9F9' if row_idx % 2 == 1 else 'FFFFFF'
        for cell in row.cells:
            set_cell_background(cell, bg)
            set_cell_margins(cell, top=80, bottom=80, left=140, right=140)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.name = 'Palatino Linotype'
                    r.font.size = Pt(9)
                    r.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

    if col_widths:
        for row in table.rows:
            for idx, width in enumerate(col_widths):
                if idx < len(row.cells):
                    row.cells[idx].width = width

print("Core functions loaded.")
