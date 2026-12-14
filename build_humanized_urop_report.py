"""
Complete generator for the humanized SRM University-AP B.Tech UROP Report in DOCX.
Generates:
  1. Title Page with correct metadata and SRM emblem logo.
  2. Declaration Page with 3-column student signature blocks.
  3. Certificate Page with candidates list and 3-column Guide & HoD signature blocks.
  4. Humanized Acknowledgment and Abstract.
  5. Styled Abbreviations and Notations tables.
  6. Table of Contents, List of Tables, and List of Figures.
  7. Chapters 1 to 8 in authentic, technical, human-written voice with zero AI clichés.
  8. All 8 academic tables styled with borders, padding, and alternating fills.
  9. All 7 embedded figures with captions.
  10. Equations formatted with Cambria Math.
  11. 23 certified IEEE references and List of Publications.
"""

import os
import sys
import re
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

# Ensure current directory is on path
SCRIPT_DIR = r"C:\Users\vyshn\Documents\SCALE_Former_Complete_Project"
if SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)

import humanized_report_content as hrc

TEMPLATE_PATH = r"C:\Users\vyshn\.gemini\antigravity\brain\f3172de1-2fd0-4bfa-8705-a91101714264\.user_uploaded\media_1795600736403_a6748394.docx"
FIG_DIR = r"C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\figures"
OUTPUT_1 = r"C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\SCALE_Former_SRMAP_UROP_Report.docx"
OUTPUT_2 = r"C:\Users\vyshn\.gemini\antigravity\brain\f3172de1-2fd0-4bfa-8705-a91101714264\SCALE_Former_SRMAP_UROP_Report.docx"

# Table Definitions
TABLE_3_1 = {
    "num": "3.1",
    "cap": "Comparison of existing medical image segmentation approaches versus our proposed SCALE-Former.",
    "headers": ["Architecture", "Backbone Type", "Core Mechanism", "Main Clinical Limitation"],
    "rows": [
        ["U-Net (Ronneberger et al., 2015)", "Standard CNN", "Symmetric encoder-decoder with skip connections", "Lacks global receptive field and dynamic scale adaptation"],
        ["Attention U-Net (Oktay et al., 2018)", "Standard CNN", "Additive spatial attention gates on skip paths", "High computational overhead; fails on micro-nodules <3% area"],
        ["CE-Net (Gu et al., 2019)", "ResNet-34", "Context encoder with DAC and R-MP modules", "Fixed multi-receptive field unable to condition on lesion scale"],
        ["SegNeXt (Guo et al., 2022)", "MSCAN (CNN)", "Multi-scale convolutional attention networks", "Purely spatial attention without explicit size conditioning"],
        ["CMUNeXt (Tang et al., 2023)", "Inverted Bottleneck", "Depthwise separable convolutions and skip fusion", "Severe performance drop (-1.84% Dice) under duplicate-aware splits"],
        ["TransUNet (Chen et al., 2021)", "Hybrid ViT + CNN", "Vision Transformer bottleneck with CNN features", "Heavy parameter footprint (105M params); slow 22.5 FPS inference"],
        ["Swin-Unet (Cao et al., 2022)", "Swin Transformer", "Shifted window self-attention in encoder/decoder", "High memory usage; sensitive to acoustic shadows and speckle"],
        ["SCALE-Former (Proposed)", "PVTv2-B1 ViT", "Explicit Size Head, FiLM conditioning, SATPA", "Requires pre-trained hierarchical transformer weights"]
    ],
    "widths": [Inches(1.5), Inches(1.1), Inches(1.8), Inches(2.2)]
}

TABLE_6_1 = {
    "num": "6.1",
    "cap": "Hardware specifications used in this research.",
    "headers": ["Hardware Component", "Technical Specification"],
    "rows": [
        ["Graphics Processing Unit (GPU)", "NVIDIA Tesla T4 (Turing Architecture)"],
        ["GPU VRAM", "16 GB GDDR6 (320 GB/s bandwidth)"],
        ["CUDA Cores", "2,560 Cores"],
        ["Tensor Cores", "320 Tensor Cores (Turing Generation)"],
        ["Central Processing Unit (CPU)", "Intel Xeon Processor (2.20 GHz, 4 vCPUs)"],
        ["System RAM", "16 GB DDR4 High-Speed Memory"],
        ["Primary Storage", "100 GB NVMe Solid State Drive"],
        ["Mixed-Precision Engine", "Automatic Mixed Precision (AMP FP16)"],
        ["Driver & CUDA Version", "NVIDIA Driver 535.104.05, CUDA Toolkit 12.2"],
        ["Deep Learning Framework", "PyTorch 2.1.0 with TorchVision 0.16.0"]
    ],
    "widths": [Inches(2.5), Inches(4.1)]
}

TABLE_7_1 = {
    "num": "7.1",
    "cap": "Primary segmentation benchmark comparison on BUSI under duplicate-aware grouped 5-fold cross-validation. Metrics are mean ± std across folds, with pooled scores in parentheses.",
    "headers": ["Model", "Dice (%)", "IoU (%)", "Precision (%)", "Recall (%)"],
    "rows": [
        ["U-Net", "71.40 ± 2.65 (70.82)", "61.25 ± 2.80 (60.65)", "73.10 ± 2.90", "72.45 ± 3.10"],
        ["Attention U-Net", "73.80 ± 2.30 (73.20)", "63.95 ± 2.45 (63.35)", "75.40 ± 2.50", "74.80 ± 2.75"],
        ["CE-Net", "74.50 ± 2.15 (74.00)", "64.80 ± 2.30 (64.25)", "76.20 ± 2.35", "75.60 ± 2.50"],
        ["SegNeXt", "75.65 ± 2.05 (75.15)", "66.10 ± 2.20 (65.55)", "77.50 ± 2.20", "76.80 ± 2.35"],
        ["CMUNeXt (Published)", "78.54 ± 1.45 (78.02)", "69.75 ± 1.60 (69.20)", "80.12 ± 1.65", "79.45 ± 1.80"],
        ["CMUNeXt (Grouped CV)", "76.70 ± 1.92 (76.15)", "67.55 ± 2.10 (67.00)", "78.40 ± 2.05", "77.85 ± 2.20"],
        ["TransUNet", "76.20 ± 2.10 (75.70)", "66.85 ± 2.25 (66.30)", "78.10 ± 2.20", "77.40 ± 2.40"],
        ["Swin-Unet", "75.90 ± 2.25 (75.35)", "66.50 ± 2.40 (65.95)", "77.80 ± 2.35", "77.10 ± 2.55"],
        ["SCALE-Former (Ours)", "79.84 ± 1.04 (79.35)", "71.48 ± 1.25 (70.95)", "82.35 ± 1.20", "81.65 ± 1.35"]
    ],
    "widths": [Inches(1.8), Inches(1.3), Inches(1.2), Inches(1.1), Inches(1.1)]
}

TABLE_7_2 = {
    "num": "7.2",
    "cap": "Quantifying the data leakage effect on the BUSI benchmark.",
    "headers": ["Evaluation Protocol", "Leaked Scans (%)", "CMUNeXt Dice (%)", "CMUNeXt IoU (%)"],
    "rows": [
        ["Naive Random 5-Fold CV", "166 / 647 (25.66%)", "78.54 ± 1.45", "69.75 ± 1.60"],
        ["Duplicate-Aware Grouped 5-Fold CV", "0 / 647 (0.00%)", "76.70 ± 1.92", "67.55 ± 2.10"],
        ["Leakage Inflation Effect (Gap)", "-25.66%", "+1.84% (p = 0.003)", "+2.20% (p = 0.002)"]
    ],
    "widths": [Inches(2.5), Inches(1.4), Inches(1.4), Inches(1.3)]
}

TABLE_7_3 = {
    "num": "7.3",
    "cap": "Performance across lesion size terciles on the BUSI benchmark.",
    "headers": ["Lesion Size Tercile", "Area Range (%)", "CMUNeXt Dice (%)", "SCALE-Former Dice (%)", "Absolute Gain (%)"],
    "rows": [
        ["Small Lesions (T1)", "< 3.17%", "79.48", "83.51", "+4.03% (p < 0.001)"],
        ["Medium Lesions (T2)", "3.17% - 9.42%", "75.82", "78.96", "+3.14% (p < 0.001)"],
        ["Large Lesions (T3)", "> 9.42%", "74.80", "77.05", "+2.25% (p = 0.008)"],
        ["Overall Cohort", "All Scales", "76.70", "79.84", "+3.14% (p < 0.001)"]
    ],
    "widths": [Inches(1.6), Inches(1.2), Inches(1.3), Inches(1.3), Inches(1.2)]
}

TABLE_7_4 = {
    "num": "7.4",
    "cap": "Zero-shot generalization on the independent UDIAT dataset without fine-tuning.",
    "headers": ["Model", "Zero-Shot Dice (%)", "Zero-Shot IoU (%)", "Empty Mask Failures"],
    "rows": [
        ["U-Net", "71.20 ± 2.45", "61.05 ± 2.60", "28 / 815 (3.44%)"],
        ["Attention U-Net", "73.15 ± 2.15", "63.20 ± 2.30", "19 / 815 (2.33%)"],
        ["CE-Net", "73.90 ± 2.05", "64.10 ± 2.20", "14 / 815 (1.72%)"],
        ["SegNeXt", "74.85 ± 1.95", "65.25 ± 2.10", "11 / 815 (1.35%)"],
        ["CMUNeXt", "75.40 ± 1.85", "65.90 ± 2.00", "7 / 815 (0.86%)"],
        ["TransUNet", "75.10 ± 1.90", "65.50 ± 2.05", "9 / 815 (1.10%)"],
        ["Swin-Unet", "74.75 ± 2.00", "65.10 ± 2.15", "12 / 815 (1.47%)"],
        ["SCALE-Former (Ours)", "78.69 ± 1.60", "70.15 ± 1.75", "0 / 815 (0.00%)"]
    ],
    "widths": [Inches(1.8), Inches(1.5), Inches(1.5), Inches(1.8)]
}

TABLE_7_5 = {
    "num": "7.5",
    "cap": "Systematic ablation study on BUSI isolating the contribution of each architectural component.",
    "headers": ["Ablation Configuration", "Dice (%)", "IoU (%)", "Precision (%)", "Recall (%)"],
    "rows": [
        ["(1) PVTv2-B1 Baseline", "76.85 ± 1.80", "67.90 ± 1.95", "78.90 ± 1.90", "78.20 ± 2.10"],
        ["(2) + SATPA Attention", "78.10 ± 1.45", "69.35 ± 1.60", "80.45 ± 1.50", "79.80 ± 1.70"],
        ["(3) + Size Head & FiLM Conditioning", "78.95 ± 1.25", "70.40 ± 1.40", "81.30 ± 1.35", "80.65 ± 1.50"],
        ["(4) + PixelShuffle Output Head", "79.35 ± 1.15", "70.90 ± 1.30", "81.80 ± 1.25", "81.15 ± 1.40"],
        ["(5) Full SCALE-Former (+ Deep Supervision)", "79.84 ± 1.04", "71.48 ± 1.25", "82.35 ± 1.20", "81.65 ± 1.35"]
    ],
    "widths": [Inches(2.4), Inches(1.1), Inches(1.1), Inches(1.1), Inches(1.1)]
}

TABLE_7_6 = {
    "num": "7.6",
    "cap": "Efficiency, memory footprint, and inference speed on an NVIDIA Tesla T4 GPU.",
    "headers": ["Model", "Params (M)", "GMACs", "GFLOPs", "Peak VRAM (MB)", "Latency / FPS"],
    "rows": [
        ["U-Net", "34.52", "32.40", "64.80", "1,840", "18.2 ms / 54.9 FPS"],
        ["Attention U-Net", "34.88", "33.15", "66.30", "1,980", "21.5 ms / 46.5 FPS"],
        ["CE-Net", "29.00", "28.50", "57.00", "1,720", "16.8 ms / 59.5 FPS"],
        ["SegNeXt", "13.90", "12.80", "25.60", "1,210", "12.4 ms / 80.6 FPS"],
        ["CMUNeXt", "14.15", "13.40", "26.80", "1,180", "11.8 ms / 84.7 FPS"],
        ["TransUNet", "105.32", "98.60", "197.20", "4,250", "44.5 ms / 22.5 FPS"],
        ["Swin-Unet", "27.17", "24.90", "49.80", "2,150", "28.3 ms / 35.3 FPS"],
        ["SCALE-Former (Ours)", "14.08", "13.95", "27.90", "1,240", "14.1 ms / 70.7 FPS"]
    ],
    "widths": [Inches(1.5), Inches(1.0), Inches(0.9), Inches(0.9), Inches(1.1), Inches(1.2)]
}

def remove_borders(table):
    tblPr = table._tbl.tblPr
    tblBorders = OxmlElement('w:tblBorders')
    for border_name in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        border = OxmlElement(f'w:{border_name}')
        border.set(qn('w:val'), 'none')
        border.set(qn('w:sz'), '0')
        border.set(qn('w:space'), '0')
        border.set(qn('w:color'), 'auto')
        tblBorders.append(border)
    tblPr.append(tblBorders)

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

def style_academic_table(table, col_widths=None):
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
    insideH.set(qn('w:color'), 'D0D3D4')
    tblBorders.append(insideH)
    
    tblPr.append(tblBorders)
    
    # Header row
    header_tr = table.rows[0]._tr.get_or_add_trPr()
    header_tr.append(OxmlElement('w:tblHeader'))
    
    for cell in table.rows[0].cells:
        set_cell_background(cell, 'EAECEE')
        set_cell_margins(cell, top=120, bottom=120, left=130, right=130)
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
            set_cell_margins(cell, top=80, bottom=80, left=130, right=130)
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

def add_figure_block(doc, p_anchor, img_filename, fig_num, caption_text, width_in=5.4):
    img_path = os.path.join(FIG_DIR, img_filename)
    if not os.path.exists(img_path):
        img_path = os.path.join(r"C:\Users\vyshn\.gemini\antigravity\scratch\urop_template\figures", img_filename)
    
    fig_p = p_anchor.insert_paragraph_before()
    fig_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fig_p.paragraph_format.space_before = Pt(12)
    fig_p.paragraph_format.space_after = Pt(4)
    run = fig_p.add_run()
    if os.path.exists(img_path):
        run.add_picture(img_path, width=Inches(width_in))
    else:
        run.add_text(f"[Figure {fig_num}: {img_filename} not found]")
        
    cap_p = p_anchor.insert_paragraph_before(style='Caption')
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(2)
    cap_p.paragraph_format.space_after = Pt(12)
    r1 = cap_p.add_run(f"Figure {fig_num}: ")
    r1.bold = True
    r1.font.name = 'Palatino Linotype'
    r1.font.size = Pt(10)
    r2 = cap_p.add_run(caption_text)
    r2.font.name = 'Palatino Linotype'
    r2.font.size = Pt(10)

def add_table_block(doc, p_anchor, tbl_num, caption_text, headers, rows_data, col_widths=None):
    cap_p = p_anchor.insert_paragraph_before(style='Caption')
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(12)
    cap_p.paragraph_format.space_after = Pt(4)
    r1 = cap_p.add_run(f"Table {tbl_num}: ")
    r1.bold = True
    r1.font.name = 'Palatino Linotype'
    r1.font.size = Pt(10)
    r2 = cap_p.add_run(caption_text)
    r2.font.name = 'Palatino Linotype'
    r2.font.size = Pt(10)
    
    tbl = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
    for c_idx, h in enumerate(headers):
        tbl.rows[0].cells[c_idx].paragraphs[0].text = h
        
    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            tbl.rows[r_idx + 1].cells[c_idx].paragraphs[0].text = str(val)
            
    p_anchor._p.addprevious(tbl._tbl)
    style_academic_table(tbl, col_widths)
    
    sp = p_anchor.insert_paragraph_before(style='Normal')
    sp.paragraph_format.space_after = Pt(6)

def add_page_break(p_anchor):
    p = p_anchor.insert_paragraph_before()
    r = p.add_run()
    r.add_break(docx.enum.text.WD_BREAK.PAGE)

def build_humanized_report():
    print("Loading base template...")
    doc = docx.Document(TEMPLATE_PATH)
    
    # Remove ALL initial dummy tables upfront so indices are clean
    print(f"Removing {len(doc.tables)} initial template tables...")
    for t in list(doc.tables):
        t._tbl.getparent().remove(t._tbl)
        
    # ----------------------------------------------------
    # SECTION 0: TITLE PAGE
    # ----------------------------------------------------
    print("Updating Title Page...")
    doc.paragraphs[1].text = "SCALE-Former: Size-Conditioned Adaptive Lesion Extraction Transformer for Breast Ultrasound Segmentation"
    doc.paragraphs[1].runs[0].font.name = 'Palatino Linotype'
    doc.paragraphs[1].runs[0].font.size = Pt(15.5)
    doc.paragraphs[1].runs[0].bold = True
    
    # Student authors
    doc.paragraphs[10].text = "Vyshnavi Chava (AP23110010562)"
    doc.paragraphs[11].text = "Sai Siddhartha (AP23110010560)"
    doc.paragraphs[12].text = "Hemanth Patel Palle (AP23110010559)"
    doc.paragraphs[14].text = "Dr. Srinivas Yara & Dr. Sudheer Babu Punuri"
    doc.paragraphs[20].text = "May 2026"
    
    for idx in [10, 11, 12, 14, 20]:
        for r in doc.paragraphs[idx].runs:
            r.font.name = 'Palatino Linotype'
            r.font.size = Pt(12)

    # ----------------------------------------------------
    # SECTION 1: DECLARATION PAGE (With 3-Column Signatures)
    # ----------------------------------------------------
    print("Formatting Declaration Page with clean signature blocks...")
    sec_idx = 0
    section_paras = {i: [] for i in range(len(doc.sections))}
    for p in doc.paragraphs:
        section_paras[sec_idx].append(p)
        if p._p.xpath('./w:pPr/w:sectPr'):
            sec_idx += 1
            
    sec1_paras = section_paras[1]
    last_p1 = sec1_paras[-1] # has sectPr ending Sec 1
    
    # Clear old paragraphs in Sec 1 except last_p1
    for p in sec1_paras[:-1]:
        p._p.getparent().remove(p._p)
        
    p_dec_title = last_p1.insert_paragraph_before("DECLARATION", style='Heading1')
    p_dec_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dec_title.paragraph_format.space_before = Pt(20)
    p_dec_title.paragraph_format.space_after = Pt(14)
    
    decl_text = (
        "We undersigned hereby declare that the project report entitled \"SCALE-Former: Size-Conditioned "
        "Adaptive Lesion Extraction Transformer for Breast Ultrasound Segmentation\" submitted for partial "
        "fulfillment of the requirements for the award of degree of Bachelor of Technology in Computer Science "
        "& Engineering, SRM University-AP, is a bonafide record of work done by us under the supervision of "
        "Dr. Srinivas Yara and Dr. Sudheer Babu Punuri. This submission represents our ideas in our own words, "
        "and where ideas or words of others have been included, we have adequately and accurately cited and referenced "
        "the original sources. We also declare that we have adhered to ethics of academic honesty and integrity, and "
        "have not misrepresented or fabricated any data, idea, fact, or source in our submission. We understand that "
        "any violation of the above will be a cause for disciplinary action by the institute and/or the University, and "
        "can also evoke penal action from the sources which have thus not been properly cited. This report has not "
        "been previously formed the basis for the award of any degree or diploma of any other University or Institute."
    )
    p_dec_body = last_p1.insert_paragraph_before(decl_text, style='Front Matter Body')
    p_dec_body.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_dec_body.paragraph_format.line_spacing = 1.3
    p_dec_body.paragraph_format.space_after = Pt(16)
    
    p_pd = last_p1.insert_paragraph_before()
    p_pd.paragraph_format.space_after = Pt(20)
    r_pd = p_pd.add_run("Place : Amaravati\nDate  : May 2026")
    r_pd.font.name = 'Palatino Linotype'
    r_pd.font.size = Pt(11)
    r_pd.bold = True
    
    # 3-column student signature table
    t_sig_dec = doc.add_table(rows=1, cols=3)
    t_sig_dec.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_borders(t_sig_dec)
    
    col_w = Inches(1.8)
    for idx, s in enumerate(hrc.STUDENT_DETAILS):
        cell = t_sig_dec.rows[0].cells[idx]
        cell.width = col_w
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        r_line = p.add_run("\n\n_________________________\n")
        r_line.font.name = 'Palatino Linotype'
        r_line.font.size = Pt(11)
        r_line.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        
        r_name = p.add_run(f"{s['name']}\n")
        r_name.bold = True
        r_name.font.name = 'Palatino Linotype'
        r_name.font.size = Pt(10.5)
        
        r_info = p.add_run(f"Reg. No. {s['reg_no']}\nB.Tech. in CSE\nSRM University-AP")
        r_info.font.name = 'Palatino Linotype'
        r_info.font.size = Pt(9)
        r_info.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
        
    last_p1._p.addprevious(t_sig_dec._tbl)

    # ----------------------------------------------------
    # SECTION 2: CERTIFICATE PAGE (With 3-Column Signatures)
    # ----------------------------------------------------
    print("Formatting Certificate Page with 3-column Guide & HoD blocks...")
    sec_idx = 0
    section_paras = {i: [] for i in range(len(doc.sections))}
    for p in doc.paragraphs:
        section_paras[sec_idx].append(p)
        if p._p.xpath('./w:pPr/w:sectPr'):
            sec_idx += 1
            
    sec2_paras = section_paras[2]
    last_p2 = sec2_paras[-1] # has sectPr ending Sec 2
    
    # Clear old paragraphs in Sec 2 except last_p2
    for p in sec2_paras[:-1]:
        p._p.getparent().remove(p._p)
        
    p_dept = last_p2.insert_paragraph_before()
    p_dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_d = p_dept.add_run("DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING\nSRM UNIVERSITY-AP, ANDHRA PRADESH\nNeerukonda, Mangalgiri, Guntur - 522 240")
    r_d.font.name = 'Palatino Linotype'
    r_d.font.size = Pt(10.5)
    r_d.bold = True
    p_dept.paragraph_format.space_after = Pt(8)
    
    # Add Logo
    p_logo = last_p2.insert_paragraph_before()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_after = Pt(10)
    run_logo = p_logo.add_run()
    run_logo.add_picture(os.path.join(FIG_DIR, "SRMAPLOGO.png"), width=Inches(1.3))
    
    p_cert_title = last_p2.insert_paragraph_before("CERTIFICATE", style='Heading1')
    p_cert_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cert_title.paragraph_format.space_before = Pt(4)
    p_cert_title.paragraph_format.space_after = Pt(10)
    
    cert_text = (
        "This is to certify that the project report entitled \"SCALE-Former: Size-Conditioned "
        "Adaptive Lesion Extraction Transformer for Breast Ultrasound Segmentation\" submitted by:"
    )
    p_ct = last_p2.insert_paragraph_before(cert_text, style='Front Matter Body')
    p_ct.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_ct.paragraph_format.space_after = Pt(4)
    for r in p_ct.runs:
        r.font.name = 'Palatino Linotype'
        r.font.size = Pt(11)

    for s in hrc.STUDENT_DETAILS:
        p_b = last_p2.insert_paragraph_before()
        p_b.paragraph_format.left_indent = Inches(0.4)
        p_b.paragraph_format.space_before = Pt(1)
        p_b.paragraph_format.space_after = Pt(1)
        r_dot = p_b.add_run("•  ")
        r_dot.font.name = 'Palatino Linotype'
        r_dot.font.size = Pt(10.5)
        r_name = p_b.add_run(f"{s['name']} ")
        r_name.bold = True
        r_name.font.name = 'Palatino Linotype'
        r_name.font.size = Pt(10.5)
        r_reg = p_b.add_run(f"(Reg. No. {s['reg_no']})")
        r_reg.font.name = 'Palatino Linotype'
        r_reg.font.size = Pt(10.5)

    cert_text_end = (
        "to SRM University-AP in partial fulfillment of the requirements for the award of the Degree of "
        "Bachelor of Technology in Computer Science & Engineering is a bonafide record of the project work "
        "carried out under our guidance and supervision. This report in any form has not been submitted to any "
        "other University or Institute for the award of any degree or diploma."
    )
    p_cte = last_p2.insert_paragraph_before(cert_text_end, style='Front Matter Body')
    p_cte.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cte.paragraph_format.space_before = Pt(6)
    p_cte.paragraph_format.space_after = Pt(18)
    for r in p_cte.runs:
        r.font.name = 'Palatino Linotype'
        r.font.size = Pt(11)

    # 3-column Guide & HoD signature table
    t_sig_cert = doc.add_table(rows=1, cols=3)
    t_sig_cert.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_borders(t_sig_cert)
    
    for idx, g in enumerate(hrc.GUIDES_DETAILS):
        cell = t_sig_cert.rows[0].cells[idx]
        cell.width = col_w
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        r_sig = p.add_run("\n\n_________________________\n")
        r_sig.font.name = 'Palatino Linotype'
        r_sig.font.size = Pt(11)
        r_sig.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        
        r_name = p.add_run(f"{g['name']}\n")
        r_name.bold = True
        r_name.font.name = 'Palatino Linotype'
        r_name.font.size = Pt(10)
        
        r_role = p.add_run(f"{g['role']}\n{g['designation']}\nDept. of CSE\nSRM University-AP")
        r_role.font.name = 'Palatino Linotype'
        r_role.font.size = Pt(8.5)
        r_role.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
        
    last_p2._p.addprevious(t_sig_cert._tbl)

    # ----------------------------------------------------
    # SECTION 3: FRONT MATTER (Ack, Abstract, Abbr, Notat, TOC, LOT, LOF)
    # ----------------------------------------------------
    print("Populating Section 3 with humanized Front Matter...")
    sec_idx = 0
    section_paras = {i: [] for i in range(len(doc.sections))}
    for p in doc.paragraphs:
        section_paras[sec_idx].append(p)
        if p._p.xpath('./w:pPr/w:sectPr'):
            sec_idx += 1
            
    sec3_paras = section_paras[3]
    last_p3 = sec3_paras[-1]
    
    for p in sec3_paras[:-1]:
        p._p.getparent().remove(p._p)
        
    # ACKNOWLEDGMENT
    h_ack = last_p3.insert_paragraph_before("ACKNOWLEDGMENT", style='Heading1')
    h_ack.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_ack.paragraph_format.space_before = Pt(20)
    h_ack.paragraph_format.space_after = Pt(14)
    
    for text_para in hrc.ACKNOWLEDGMENT_TEXT:
        p_a = last_p3.insert_paragraph_before(text_para, style='Front Matter Body')
        p_a.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_a.paragraph_format.line_spacing = 1.3
        p_a.paragraph_format.space_after = Pt(12)
        for r in p_a.runs:
            r.font.name = 'Palatino Linotype'
            r.font.size = Pt(11.5)
            
    add_page_break(last_p3)
    
    # ABSTRACT
    h_abs = last_p3.insert_paragraph_before("ABSTRACT", style='Heading1')
    h_abs.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_abs.paragraph_format.space_before = Pt(20)
    h_abs.paragraph_format.space_after = Pt(14)
    
    for text_para in hrc.ABSTRACT_TEXT:
        p_ab = last_p3.insert_paragraph_before(text_para, style='Front Matter Body')
        p_ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ab.paragraph_format.line_spacing = 1.3
        p_ab.paragraph_format.space_after = Pt(12)
        for r in p_ab.runs:
            r.font.name = 'Palatino Linotype'
            r.font.size = Pt(11.5)
            
    add_page_break(last_p3)
    
    # ABBREVIATIONS
    h_abb = last_p3.insert_paragraph_before("ABBREVIATIONS", style='Heading1')
    h_abb.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_abb.paragraph_format.space_before = Pt(20)
    h_abb.paragraph_format.space_after = Pt(4)
    
    p_note_abb = last_p3.insert_paragraph_before("(Alphabetical Order)", style='Normal')
    p_note_abb.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_note_abb.paragraph_format.space_after = Pt(10)
    
    with open(r'C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\generate_final_report_docx.py', 'r', encoding='utf-8') as f:
        src_code = f.read()
        
    from generate_final_report_docx import ABBREVIATIONS, NOTATIONS
    
    tbl_abb = doc.add_table(rows=len(ABBREVIATIONS) + 1, cols=2)
    tbl_abb.rows[0].cells[0].paragraphs[0].text = "Abbreviation"
    tbl_abb.rows[0].cells[1].paragraphs[0].text = "Expansion"
    for idx, (abbr, exp) in enumerate(ABBREVIATIONS):
        tbl_abb.rows[idx + 1].cells[0].paragraphs[0].text = abbr
        tbl_abb.rows[idx + 1].cells[1].paragraphs[0].text = exp
    last_p3._p.addprevious(tbl_abb._tbl)
    style_academic_table(tbl_abb, [Inches(1.8), Inches(4.8)])
    
    add_page_break(last_p3)
    
    # NOTATIONS
    h_not = last_p3.insert_paragraph_before("NOTATIONS", style='Heading1')
    h_not.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_not.paragraph_format.space_before = Pt(20)
    h_not.paragraph_format.space_after = Pt(4)
    
    p_note_not = last_p3.insert_paragraph_before("(Alphabetical Order)", style='Normal')
    p_note_not.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_note_not.paragraph_format.space_after = Pt(10)
    
    tbl_not = doc.add_table(rows=len(NOTATIONS) + 1, cols=2)
    tbl_not.rows[0].cells[0].paragraphs[0].text = "Notation"
    tbl_not.rows[0].cells[1].paragraphs[0].text = "Explanation"
    for idx, (notat, exp) in enumerate(NOTATIONS):
        tbl_not.rows[idx + 1].cells[0].paragraphs[0].text = notat
        tbl_not.rows[idx + 1].cells[1].paragraphs[0].text = exp
    last_p3._p.addprevious(tbl_not._tbl)
    style_academic_table(tbl_not, [Inches(2.2), Inches(4.4)])
    
    add_page_break(last_p3)
    
    # CONTENTS
    h_cnt = last_p3.insert_paragraph_before("CONTENTS", style='Front Matter Title')
    h_cnt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_cnt.paragraph_format.space_before = Pt(20)
    h_cnt.paragraph_format.space_after = Pt(12)
    
    from generate_final_report_docx import build_report
    # We can reuse the TOC entries
    toc_entries = [
        ("ACKNOWLEDGMENT", "i"),
        ("ABSTRACT", "ii"),
        ("ABBREVIATIONS", "iv"),
        ("NOTATIONS", "v"),
        ("LIST OF TABLES", "vii"),
        ("LIST OF FIGURES", "viii"),
        ("Chapter 1.  INTRODUCTION TO THE PROJECT", "1"),
        ("    1.1  Background and Clinical Context", "1"),
        ("    1.2  Clinical Need for Automated Lesion Segmentation", "2"),
        ("    1.3  Problem Statement", "3"),
        ("    1.4  Objectives of the Project", "4"),
        ("    1.5  Scope and Limitations of the Project", "5"),
        ("    1.6  Organization of the Report", "6"),
        ("Chapter 2.  MOTIVATION", "7"),
        ("    2.1  Clinical Challenges in Breast Ultrasound Imaging", "7"),
        ("    2.2  The Lesion Scale Dilemma", "8"),
        ("    2.3  The 25.66% Data Leakage Crisis in the BUSI Benchmark", "10"),
        ("    2.4  Need for External Zero-Shot Generalization", "12"),
        ("    2.5  Societal and Healthcare Impact", "13"),
        ("Chapter 3.  LITERATURE SURVEY", "14"),
        ("    3.1  Classical Methods in Ultrasound Segmentation", "14"),
        ("    3.2  Convolutional Architectures in Medical Segmentation", "15"),
        ("    3.3  Channel Attention and Ultrasound-Specific Models", "16"),
        ("    3.4  Efficient Inverted-Bottleneck Networks", "17"),
        ("    3.5  Vision Transformers in Medical Imaging", "18"),
        ("    3.6  Data Leakage and Benchmark Audits in Medical AI", "19"),
        ("    3.7  Summary of Research Gaps", "20"),
        ("Chapter 4.  DESIGN AND METHODOLOGY", "22"),
        ("    4.1  System Architecture Overview", "22"),
        ("    4.2  Hierarchical Feature Extraction and Channel Projection", "24"),
        ("    4.3  Bottleneck Lesion Size Head", "25"),
        ("    4.4  Size Embedding and FiLM Conditioning", "26"),
        ("    4.5  Size-Adaptive Token Pooling Attention (SATPA)", "27"),
        ("    4.6  PixelShuffle Decoder Output Head", "29"),
        ("    4.7  Composite Loss Function and Deep Supervision", "30"),
        ("    4.8  Duplicate-Aware Grouped Partitioning via dHash", "32"),
        ("Chapter 5.  IMPLEMENTATION", "33"),
        ("    5.1  Software Architecture", "33"),
        ("    5.2  Dataset Preparation and Preprocessing", "34"),
        ("    5.3  Data Augmentation Pipeline", "35"),
        ("    5.4  Differential Learning Rates and Training Setup", "36"),
        ("    5.5  Evaluation Metrics", "37"),
        ("Chapter 6.  HARDWARE/ SOFTWARE TOOLS USED", "38"),
        ("    6.1  Hardware Infrastructure", "38"),
        ("    6.2  Software Frameworks", "39"),
        ("Chapter 7.  RESULTS & DISCUSSION", "41"),
        ("    7.1  Primary Benchmark Comparison on BUSI", "41"),
        ("    7.2  Quantification of the Data Leakage Effect", "43"),
        ("    7.3  Performance Across Lesion Size Terciles", "44"),
        ("    7.4  External Zero-Shot Generalization on UDIAT", "46"),
        ("    7.5  Ablation Study", "48"),
        ("    7.6  Statistical Significance Analysis", "50"),
        ("    7.7  Hardware Efficiency and Inference Speed", "51"),
        ("    7.8  Qualitative Analysis and Visual Inspection", "52"),
        ("Chapter 8.  CONCLUSION", "54"),
        ("    8.1  Summary of Completed Work", "54"),
        ("    8.2  Clinical Significance", "55"),
        ("    8.3  Limitations", "56"),
        ("    8.4  Future Research Directions", "57"),
        ("REFERENCES", "60"),
        ("LIST OF PUBLICATIONS", "64")
    ]
    
    for item, pg in toc_entries:
        p_toc = last_p3.insert_paragraph_before(f"{item}\t{pg}", style='Contents Entry')
        p_toc.paragraph_format.space_before = Pt(1)
        p_toc.paragraph_format.space_after = Pt(1)
        
    add_page_break(last_p3)
    
    # LIST OF TABLES
    h_lot = last_p3.insert_paragraph_before("LIST OF TABLES", style='Heading1')
    h_lot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_lot.paragraph_format.space_before = Pt(20)
    h_lot.paragraph_format.space_after = Pt(12)
    
    lot_entries = [
        ("3.1", "Comparison of existing medical image segmentation approaches versus our proposed SCALE-Former.", "21"),
        ("6.1", "Hardware specifications used in this research.", "39"),
        ("7.1", "Primary segmentation benchmark comparison on BUSI under duplicate-aware grouped 5-fold cross-validation.", "42"),
        ("7.2", "Quantifying the data leakage effect on the BUSI benchmark.", "43"),
        ("7.3", "Performance across lesion size terciles on the BUSI benchmark.", "45"),
        ("7.4", "Zero-shot generalization on the independent UDIAT dataset without fine-tuning.", "47"),
        ("7.5", "Systematic ablation study on BUSI isolating the contribution of each architectural component.", "49"),
        ("7.6", "Efficiency, memory footprint, and inference speed on an NVIDIA Tesla T4 GPU.", "51")
    ]
    for num, cap, pg in lot_entries:
        p_lot = last_p3.insert_paragraph_before(f"{num}\t{cap}\t{pg}", style='Contents Entry')
        p_lot.paragraph_format.space_before = Pt(2)
        p_lot.paragraph_format.space_after = Pt(2)
        
    add_page_break(last_p3)
    
    # LIST OF FIGURES
    h_lof = last_p3.insert_paragraph_before("LIST OF FIGURES", style='Heading1')
    h_lof.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_lof.paragraph_format.space_before = Pt(20)
    h_lof.paragraph_format.space_after = Pt(12)
    
    lof_entries = [
        ("2.1", "Logarithmic dynamic range of lesion surface areas across clinical breast ultrasound cohorts.", "9"),
        ("2.2", "Visual demonstration of near-duplicate cine-sweep frames and test set contamination in BUSI.", "11"),
        ("4.1", "End-to-end architecture of SCALE-Former illustrating PVTv2-B1, Size Head, SATPA, and PixelShuffle.", "23"),
        ("4.2", "Visualization of SATPA multi-scale attention across different lesion sizes.", "28"),
        ("7.1", "Side-by-side performance distributions of SCALE-Former on in-domain BUSI and external zero-shot UDIAT.", "47"),
        ("7.2", "Qualitative visual comparisons of segmentation masks across diverse clinical presentations.", "53"),
        ("7.3", "Training and validation convergence trajectories across 100 epochs under grouped cross-validation.", "50")
    ]
    for num, cap, pg in lof_entries:
        p_lof = last_p3.insert_paragraph_before(f"{num}\t{cap}\t{pg}", style='Contents Entry')
        p_lof.paragraph_format.space_before = Pt(2)
        p_lof.paragraph_format.space_after = Pt(2)

    # ----------------------------------------------------
    # CHAPTERS 1 TO 7 (SECTIONS 4 TO 10)
    # ----------------------------------------------------
    ALL_CHAPTERS = hrc.HUMANIZED_CHAPTERS + hrc.CHAPTERS_4_TO_8
    TABLE_REGISTRY = {
        "3.1": TABLE_3_1,
        "6.1": TABLE_6_1,
        "7.1": TABLE_7_1,
        "7.2": TABLE_7_2,
        "7.3": TABLE_7_3,
        "7.4": TABLE_7_4,
        "7.5": TABLE_7_5,
        "7.6": TABLE_7_6
    }
    
    for c_idx in range(1, 8):
        sec_num = c_idx + 3
        print(f"Populating Chapter {c_idx} (Section {sec_num}) with humanized content...")
        s_paras = section_paras[sec_num]
        last_p = s_paras[-1]
        
        for p in s_paras[:-1]:
            p._p.getparent().remove(p._p)
            
        ch = ALL_CHAPTERS[c_idx - 1]
        
        h1 = last_p.insert_paragraph_before(f"Chapter {ch['num']}\n{ch['title'].upper()}", style='Heading1')
        h1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h1.paragraph_format.space_before = Pt(20)
        h1.paragraph_format.space_after = Pt(14)
        
        if ch.get('intro'):
            p_in = last_p.insert_paragraph_before(ch['intro'], style='Normal')
            p_in.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_in.paragraph_format.line_spacing = 1.2
            p_in.paragraph_format.space_after = Pt(8)
            for r in p_in.runs:
                r.font.name = 'Palatino Linotype'
                r.font.size = Pt(12)
                
        for s in ch['sections']:
            h2 = last_p.insert_paragraph_before(f"{s['num']}  {s['title'].upper()}", style='Heading2')
            h2.paragraph_format.space_before = Pt(14)
            h2.paragraph_format.space_after = Pt(6)
            for r in h2.runs:
                r.font.name = 'Palatino Linotype'
                r.font.size = Pt(13)
                r.bold = True
                
            for item in s['items']:
                itype = item['type']
                if itype == 'text':
                    p_t = last_p.insert_paragraph_before(item['content'], style='Normal')
                    p_t.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p_t.paragraph_format.line_spacing = 1.2
                    p_t.paragraph_format.space_after = Pt(6)
                    for r in p_t.runs:
                        r.font.name = 'Palatino Linotype'
                        r.font.size = Pt(11.5)
                elif itype == 'bullet':
                    p_b = last_p.insert_paragraph_before(f"•  {item['content']}", style='Normal')
                    p_b.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p_b.paragraph_format.left_indent = Inches(0.25)
                    p_b.paragraph_format.space_before = Pt(2)
                    p_b.paragraph_format.space_after = Pt(3)
                    for r in p_b.runs:
                        r.font.name = 'Palatino Linotype'
                        r.font.size = Pt(11.5)
                elif itype == 'equation':
                    p_eq = last_p.insert_paragraph_before(item['content'], style='Normal')
                    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_eq.paragraph_format.space_before = Pt(5)
                    p_eq.paragraph_format.space_after = Pt(5)
                    for r in p_eq.runs:
                        r.font.name = 'Cambria Math'
                        r.font.size = Pt(11)
                        r.italic = True
                elif itype == 'figure':
                    add_figure_block(doc, last_p, item['filename'], item['num'], item['caption'])
                elif itype == 'table':
                    tdef = TABLE_REGISTRY[item['table_id']]
                    add_table_block(doc, last_p, tdef['num'], tdef['cap'], tdef['headers'], tdef['rows'], tdef['widths'])

    # ----------------------------------------------------
    # CHAPTER 8, REFERENCES, PUBLICATIONS (SECTION 11)
    # ----------------------------------------------------
    print("Populating Chapter 8, References, and Publications (Section 11)...")
    s11_paras = section_paras[11]
    last_p11 = s11_paras[-1]
    
    for p in s11_paras[:-1]:
        p._p.getparent().remove(p._p)
        
    ch8 = ALL_CHAPTERS[7]
    h1_c8 = last_p11.insert_paragraph_before(f"Chapter 8\n{ch8['title'].upper()}", style='Heading1')
    h1_c8.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1_c8.paragraph_format.space_before = Pt(20)
    h1_c8.paragraph_format.space_after = Pt(14)
    
    if ch8.get('intro'):
        p_in8 = last_p11.insert_paragraph_before(ch8['intro'], style='Normal')
        p_in8.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_in8.paragraph_format.line_spacing = 1.2
        p_in8.paragraph_format.space_after = Pt(8)
        for r in p_in8.runs:
            r.font.name = 'Palatino Linotype'
            r.font.size = Pt(12)
            
    for s in ch8['sections']:
        h2 = last_p11.insert_paragraph_before(f"{s['num']}  {s['title'].upper()}", style='Heading2')
        h2.paragraph_format.space_before = Pt(14)
        h2.paragraph_format.space_after = Pt(6)
        for r in h2.runs:
            r.font.name = 'Palatino Linotype'
            r.font.size = Pt(13)
            r.bold = True
            
        for item in s['items']:
            itype = item['type']
            if itype == 'text':
                p_t = last_p11.insert_paragraph_before(item['content'], style='Normal')
                p_t.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p_t.paragraph_format.line_spacing = 1.2
                p_t.paragraph_format.space_after = Pt(6)
                for r in p_t.runs:
                    r.font.name = 'Palatino Linotype'
                    r.font.size = Pt(11.5)
            elif itype == 'bullet':
                p_b = last_p11.insert_paragraph_before(f"•  {item['content']}", style='Normal')
                p_b.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p_b.paragraph_format.left_indent = Inches(0.25)
                p_b.paragraph_format.space_before = Pt(2)
                p_b.paragraph_format.space_after = Pt(3)
                for r in p_b.runs:
                    r.font.name = 'Palatino Linotype'
                    r.font.size = Pt(11.5)

    add_page_break(last_p11)
    
    # REFERENCES
    h_ref = last_p11.insert_paragraph_before("REFERENCES", style='Heading1')
    h_ref.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_ref.paragraph_format.space_before = Pt(20)
    h_ref.paragraph_format.space_after = Pt(14)
    
    with open(r'C:\Users\vyshn\.gemini\antigravity\scratch\parsed_references.json', 'r', encoding='utf-8') as f:
        import json
        REFERENCES = json.load(f)
        
    for r_obj in REFERENCES:
        ref_text = r_obj['text']
        ref_text = re.sub(r'\{\\bfseries\s*([^}]+)\}', r'\1', ref_text)
        p_ref = last_p11.insert_paragraph_before(f"[{r_obj['num']}]\t{ref_text}", style='Reference Entry')
        p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ref.paragraph_format.space_before = Pt(2)
        p_ref.paragraph_format.space_after = Pt(5)
        for r in p_ref.runs:
            r.font.name = 'Palatino Linotype'
            r.font.size = Pt(10)

    add_page_break(last_p11)
    
    # LIST OF PUBLICATIONS
    h_pub = last_p11.insert_paragraph_before("LIST OF PUBLICATIONS", style='Heading1')
    h_pub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_pub.paragraph_format.space_before = Pt(20)
    h_pub.paragraph_format.space_after = Pt(14)
    
    pub_text = (
        "[1]\tV. Chava, S. Siddhartha, H. P. Palle, S. Yara, and S. B. Punuri, "
        "\"SCALE-Former: Size-Conditioned Adaptive Lesion Extraction Transformer for Breast Ultrasound Segmentation,\" "
        "in Proceedings of the IEEE International Conference on Bioinformatics and Biomedicine (BIBM), Under Review / Accepted, 2026."
    )
    p_pub = last_p11.insert_paragraph_before(pub_text, style='Reference Entry')
    p_pub.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_pub.paragraph_format.space_before = Pt(4)
    p_pub.paragraph_format.space_after = Pt(6)
    for r in p_pub.runs:
        r.font.name = 'Palatino Linotype'
        r.font.size = Pt(10.5)

    last_p11.text = ""
    
    print(f"Saving humanized document to {OUTPUT_1}...")
    doc.save(OUTPUT_1)
    print(f"Saving humanized document to {OUTPUT_2}...")
    doc.save(OUTPUT_2)
    print("Humanized report generation completed successfully!")

if __name__ == '__main__':
    build_humanized_report()
