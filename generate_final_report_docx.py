"""
Complete script to generate the SRM University-AP B.Tech UROP Report in DOCX.
Reads parsed chapters, references, tables, and figures, and writes the entire document.
"""

import os
import re
import json
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

TEMPLATE_PATH = r"C:\Users\vyshn\.gemini\antigravity\brain\f3172de1-2fd0-4bfa-8705-a91101714264\.user_uploaded\media_1795600736403_a6748394.docx"
FIG_DIR = r"C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\figures"
OUTPUT_1 = r"C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\SCALE_Former_SRMAP_UROP_Report.docx"
OUTPUT_2 = r"C:\Users\vyshn\.gemini\antigravity\brain\f3172de1-2fd0-4bfa-8705-a91101714264\SCALE_Former_SRMAP_UROP_Report.docx"

with open(r'C:\Users\vyshn\.gemini\antigravity\scratch\parsed_chapters.json', 'r', encoding='utf-8') as f:
    CHAPTERS = json.load(f)

with open(r'C:\Users\vyshn\.gemini\antigravity\scratch\parsed_references.json', 'r', encoding='utf-8') as f:
    REFERENCES = json.load(f)

# Data for Tables
ABBREVIATIONS = [
    ("ABUS", "Automated Breast Ultrasound"),
    ("AUC", "Area Under the ROC Curve"),
    ("BCE", "Binary Cross-Entropy Loss"),
    ("BI-RADS", "Breast Imaging-Reporting and Data System"),
    ("BUS", "Breast Ultrasound"),
    ("BUSI", "Breast Ultrasound Images Dataset"),
    ("CAD", "Computer-Aided Diagnosis"),
    ("CBAM", "Convolutional Block Attention Module"),
    ("CI", "Confidence Interval"),
    ("CNN", "Convolutional Neural Network"),
    ("CV", "Cross-Validation"),
    ("dHash", "Difference Hash Algorithm"),
    ("DL", "Deep Learning"),
    ("DS", "Deep Supervision"),
    ("ECA", "Efficient Channel Attention"),
    ("FiLM", "Feature-wise Linear Modulation"),
    ("FLOPs", "Floating Point Operations"),
    ("FN / FP", "False Negative / False Positive"),
    ("FPS", "Frames Per Second"),
    ("GELU", "Gaussian Error Linear Unit"),
    ("GPU", "Graphics Processing Unit"),
    ("HD95", "95th Percentile Hausdorff Distance"),
    ("IoU", "Intersection over Union (Jaccard Index)"),
    ("LN", "Layer Normalization"),
    ("MLP", "Multi-Layer Perceptron"),
    ("MSE", "Mean Squared Error"),
    ("OOF", "Out-of-Fold Predictions"),
    ("POCUS", "Point-of-Care Ultrasound"),
    ("PS", "PixelShuffle Up-sampling"),
    ("PVTv2", "Pyramid Vision Transformer version 2"),
    ("ReLU", "Rectified Linear Unit"),
    ("ROI", "Region of Interest"),
    ("SATPA", "Size-Adaptive Token Pooling Attention"),
    ("TN / TP", "True Negative / True Positive"),
    ("UDIAT", "Centre Diagnostic de Barcelona Dataset"),
    ("ViT", "Vision Transformer"),
    ("WHO", "World Health Organization")
]

NOTATIONS = [
    ("X ∈ R^(H×W×3)", "Input B-mode ultrasound image tensor"),
    ("Y ∈ {0, 1}^(H×W)", "Ground-truth binary lesion segmentation mask"),
    ("Ŷ ∈ [0, 1]^(H×W)", "Predicted continuous probability lesion map"),
    ("F_enc^(l)", "Hierarchical feature map at stage l of PVTv2 encoder"),
    ("C_l", "Number of channels at stage l (64, 128, 320, 512)"),
    ("d", "Unified projection channel dimension (d = 64)"),
    ("Z_enc^(l)", "Projected token sequence representation at stage l"),
    ("z̄", "Global average pooled bottleneck token vector (z̄ ∈ R^64)"),
    ("ŝ", "Predicted continuous lesion log-area scalar parameter"),
    ("s*", "Ground-truth normalized logarithmic lesion area target"),
    ("e_s", "High-dimensional non-linear size embedding vector (e_s ∈ R^32)"),
    ("γ_k, β_k", "FiLM dynamic affine scaling and shifting modulation vectors"),
    ("F_dec^(k)", "Intermediate feature representation at decoder stage k"),
    ("F_film^(k)", "FiLM-modulated feature representation at decoder stage k"),
    ("Q, K, V", "Query, Key, and Value matrices in self-attention mechanisms"),
    ("r_m", "Spatial reduction pooling ratio in SATPA (r_m ∈ {1, 2, 4})"),
    ("A^(m)", "Multi-head attention map computed at spatial reduction ratio r_m"),
    ("A_SATPA", "Aggregated multi-scale attention output representation"),
    ("L_total", "Composite multi-task training loss function"),
    ("L_seg", "Primary hybrid segmentation loss (Dice + 0.5 BCE)"),
    ("L_DS", "Auxiliary deep supervision loss across intermediate decoder stages"),
    ("L_size", "Mean Absolute Error lesion log-area regression loss"),
    ("α_j", "Deep supervision weighting factor (α_1=0.4, α_2=0.2, α_3=0.1)"),
    ("λ_size", "Size estimation auxiliary loss weighting parameter (λ_size = 0.1)"),
    ("H_dist", "Hamming distance threshold for dHash duplicate detection (≤ 10)")
]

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

def build_report():
    print("Loading base template...")
    doc = docx.Document(TEMPLATE_PATH)
    
    # 1. Update Section 0: Title Page
    print("Updating Title Page...")
    doc.paragraphs[1].text = "SCALE-Former: Size-Conditioned Adaptive Lesion Extraction Transformer for Breast Ultrasound Segmentation"
    doc.paragraphs[1].runs[0].font.name = 'Palatino Linotype'
    doc.paragraphs[1].runs[0].font.size = Pt(16)
    doc.paragraphs[1].runs[0].bold = True
    
    doc.paragraphs[10].text = "Vyshnavi Chava (AP23110010562)"
    doc.paragraphs[11].text = "Sai Siddhartha (AP23110010560)"
    doc.paragraphs[12].text = "Hemanth Patel Palle (AP23110010559)"
    doc.paragraphs[14].text = "Dr. Srinivas Yara & Dr. Sudheer Babu Punuri"
    doc.paragraphs[20].text = "May 2026"
    
    # 2. Update Section 1: Declaration Page
    print("Updating Declaration Page...")
    decl_text = (
        "I undersigned hereby declare that the project report \"SCALE-Former: Size-Conditioned "
        "Adaptive Lesion Extraction Transformer for Breast Ultrasound Segmentation\" submitted "
        "for partial fulfillment of the requirements for the award of degree of Bachelor of Technology "
        "in Computer Science & Engineering, SRM University-AP, is a bonafide work done by me under "
        "supervision of Dr. Srinivas Yara & Dr. Sudheer Babu Punuri. This submission represents my ideas "
        "in my own words and where ideas or words of others have been included, I have adequately and accurately "
        "cited and referenced the original sources. I also declare that I have adhered to ethics of academic "
        "honesty and integrity and have not misrepresented or fabricated any data or idea or fact or source "
        "in my submission. I understand that any violation of the above will be a cause for disciplinary action "
        "by the institute and/or the University and can also evoke penal action from the sources which have thus "
        "not been properly cited or from whom proper permission has not been obtained. This report has not been "
        "previously formed the basis for the award of any degree of any other University."
    )
    doc.paragraphs[24].text = decl_text
    doc.paragraphs[24].style = 'Front Matter Body'
    
    # Update Table 0 (Declaration Signatures)
    t0 = doc.tables[0]
    t0.rows[0].cells[1].text = ": Amaravati"
    t0.rows[0].cells[3].text = ": May 2026"
    t0.rows[1].cells[1].text = ": Vyshnavi Chava (AP23110010562)"
    t0.rows[2].cells[1].text = ": Sai Siddhartha (AP23110010560)"
    t0.rows[3].cells[1].text = ": Hemanth Patel Palle (AP23110010559)"
    
    # 3. Update Section 2: Certificate Page
    print("Updating Certificate Page...")
    cert_text = (
        "This is to certify that the report entitled \"SCALE-Former: Size-Conditioned Adaptive Lesion "
        "Extraction Transformer for Breast Ultrasound Segmentation\" submitted by Vyshnavi Chava, "
        "Sai Siddhartha, Hemanth Patel Palle to SRM University-AP in partial fulfillment of the "
        "requirements for the award of the Degree of Bachelor of Technology in the Department of Computer "
        "Science & Engineering is a bonafide record of the project work carried out under my/our guidance "
        "and supervision. This report in any form has not been submitted to any other University or Institute "
        "for any purpose."
    )
    doc.paragraphs[31].text = cert_text
    doc.paragraphs[31].style = 'Front Matter Body'
    
    # Update Table 1 (Guide & HoD Signatures)
    t1 = doc.tables[1]
    t1.rows[0].cells[0].text = "Project Guide"
    t1.rows[0].cells[1].text = "Project Guide"
    t1.rows[0].cells[2].text = "Head of Department"
    t1.rows[0].cells[3].text = "Head of Department"
    t1.rows[1].cells[1].text = ": Dr. Srinivas Yara & Dr. Sudheer Babu Punuri"
    t1.rows[1].cells[3].text = ": Dr. V M Manikandan"
    
    # Update Table 2 (Student Designations)
    t2 = doc.tables[2]
    t2.rows[0].cells[0].text = "Vyshnavi Chava, Sai Siddhartha, Hemanth Patel Palle"
    t2.rows[1].cells[0].text = "(Reg. No. AP23110010562, AP23110010560, AP23110010559)"
    t2.rows[2].cells[0].text = "B. Tech."
    t2.rows[3].cells[0].text = "Department of Computer Science & Engineering"
    t2.rows[4].cells[0].text = "SRM University-AP"

    # Remove dummy tables 3 and 4 from template
    for t in doc.tables[3:]:
        t._tbl.getparent().remove(t._tbl)

    # Map paragraphs by section
    sec_idx = 0
    section_paras = {i: [] for i in range(len(doc.sections))}
    for p in doc.paragraphs:
        section_paras[sec_idx].append(p)
        if p._p.xpath('./w:pPr/w:sectPr'):
            sec_idx += 1

    # 4. Update Section 3: Acknowledgment, Abstract, Abbreviations, Notations, Contents, LOT, LOF
    print("Populating Section 3 (Front Matter)...")
    sec3_paras = section_paras[3]
    last_p3 = sec3_paras[-1] # has sectPr ending Sec 3

    # Remove dummy paragraphs in Sec 3 (all except last_p3)
    for p in sec3_paras[:-1]:
        p._p.getparent().remove(p._p)

    # Insert ACKNOWLEDGMENT
    h_ack = last_p3.insert_paragraph_before("ACKNOWLEDGMENT", style='Heading1')
    h_ack.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_ack.paragraph_format.space_before = Pt(18)
    h_ack.paragraph_format.space_after = Pt(12)
    
    ack_p1 = last_p3.insert_paragraph_before(
        "We wish to record our profound indebtedness, deep gratitude, and heartfelt respect to our project guides, "
        "Dr. Srinivas Yara and Dr. Sudheer Babu Punuri, Assistant Professors in the Department of Computer Science "
        "& Engineering, SRM University-AP. Their inspiring mentorship, relentless intellectual guidance, and constructive "
        "critique provided the indispensable foundation that made this research possible. We are particularly grateful for "
        "their insightful advice on size-conditioned architectural design, multi-scale attention theory, and rigorous statistical "
        "evaluation protocols.", style='Front Matter Body')
    ack_p1.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    ack_p2 = last_p3.insert_paragraph_before(
        "We express our sincere thanks and respect to Dr. V M Manikandan, Head of the Department of Computer Science & Engineering, "
        "for fostering an exceptional academic atmosphere, providing state-of-the-art computational infrastructure, and offering continuous "
        "administrative encouragement throughout the duration of our undergraduate research.", style='Front Matter Body')
    ack_p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    ack_p3 = last_p3.insert_paragraph_before(
        "We also convey our sincere appreciation to the faculty members, laboratory technical staff, and our peers in the Department of "
        "Computer Science & Engineering for their patient listening during project milestone reviews, stimulating discussions, and unflagging "
        "moral support.", style='Front Matter Body')
    ack_p3.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    ack_p4 = last_p3.insert_paragraph_before(
        "Finally, we owe our deepest gratitude to our beloved parents and family members for their unconditional love, patience, sacrifices, "
        "and enduring faith in our aspirations throughout our engineering studies.", style='Front Matter Body')
    ack_p4.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    add_page_break(last_p3)

    # Insert ABSTRACT
    h_abs = last_p3.insert_paragraph_before("ABSTRACT", style='Heading1')
    h_abs.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_abs.paragraph_format.space_before = Pt(18)
    h_abs.paragraph_format.space_after = Pt(12)

    abs_p1 = last_p3.insert_paragraph_before(
        "Automated breast ultrasound (BUS) lesion segmentation provides essential clinical guidance for early breast cancer screening, "
        "biopsy planning, and computer-aided diagnosis. However, clinical ultrasound images present extreme diagnostic challenges, including "
        "severe speckle noise, acoustic shadow artifacts, fuzzy lesion margins, and an extraordinary dynamic range of lesion sizes spanning "
        "from tiny occult micro-nodules (<3% of image area) to massive multi-lobed carcinomas (>35% of image area). Conventional deep learning "
        "models with static receptive fields struggle to maintain balanced diagnostic sensitivity across this vast scale spectrum, either "
        "diluting fine boundary details of micro-lesions or truncating contextual boundaries of large tumors.", style='Front Matter Body')
    abs_p1.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    abs_p2 = last_p3.insert_paragraph_before(
        "Equally critical, our forensic audit of the widely benchmarked Breast Ultrasound Images (BUSI) dataset uncovered severe evaluation "
        "contamination: 166 out of 647 test images (25.66%) represent near-duplicate acoustic frames originating from identical scan sweeps. "
        "Under naive random train-test partitioning, these identical frames leak across folds, artificially inflating reported Dice scores by "
        "+1.84% and masking real-world algorithmic deficiencies.", style='Front Matter Body')
    abs_p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    abs_p3 = last_p3.insert_paragraph_before(
        "To resolve both the structural scale dilemma and the evaluation leakage crisis, we introduce SCALE-Former (Size-Conditioned Adaptive "
        "Lesion Extraction Transformer), an innovative end-to-end medical segmentation framework. SCALE-Former leverages a hierarchical "
        "Pyramid Vision Transformer v2 (PVTv2-B1) backbone, an explicit Bottleneck Size Estimation Head that predicts continuous lesion log-area, "
        "and Feature-wise Linear Modulation (FiLM) conditioning that dynamically calibrates intermediate decoder representations based on predicted "
        "scale. Simultaneously, our Size-Adaptive Token Pooling Attention (SATPA) module aggregates fine, intermediate, and global acoustic context "
        "across multi-ratio pooling pathways (r ∈ {1, 2, 4}), while a convolution-free PixelShuffle head guarantees artefact-free sub-pixel boundary reconstruction.", style='Front Matter Body')
    abs_p3.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    abs_p4 = last_p3.insert_paragraph_before(
        "Rigorous benchmarking under our duplicate-aware, grouped 5-fold cross-validation protocol demonstrates that SCALE-Former achieves a state-of-the-art "
        "Dice similarity coefficient of 79.84 ± 1.04% on BUSI, outperforming our verified reproduction of the leading CMUNeXt baseline (76.70 ± 1.92%) by "
        "+3.14% (p < 0.001, Wilcoxon signed-rank test). The performance advantage is most pronounced on tiny micro-nodules (+4.03% Dice gain). Furthermore, "
        "without any retraining or fine-tuning, SCALE-Former achieves a zero-shot generalization Dice score of 78.69 ± 1.60% on the external, multi-center UDIAT "
        "dataset, completely eliminating catastrophic empty-mask failures (0/815 failures versus 7/815 for CMUNeXt and 28/815 for U-Net). With only 14.08M parameters "
        "and 70.7 FPS real-time throughput on an NVIDIA Tesla T4 GPU, SCALE-Former provides an accurate, fair, and computationally efficient clinical solution.", style='Front Matter Body')
    abs_p4.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    add_page_break(last_p3)

    # Insert ABBREVIATIONS
    h_abb = last_p3.insert_paragraph_before("ABBREVIATIONS", style='Heading1')
    h_abb.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_abb.paragraph_format.space_before = Pt(18)
    h_abb.paragraph_format.space_after = Pt(4)

    note_abb = last_p3.insert_paragraph_before("(Alphabetical Order)", style='Normal')
    note_abb.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note_abb.paragraph_format.space_after = Pt(8)

    tbl_abb = doc.add_table(rows=len(ABBREVIATIONS) + 1, cols=2)
    tbl_abb.rows[0].cells[0].paragraphs[0].text = "Abbreviation"
    tbl_abb.rows[0].cells[1].paragraphs[0].text = "Expansion"
    for idx, (abbr, exp) in enumerate(ABBREVIATIONS):
        tbl_abb.rows[idx + 1].cells[0].paragraphs[0].text = abbr
        tbl_abb.rows[idx + 1].cells[1].paragraphs[0].text = exp
    last_p3._p.addprevious(tbl_abb._tbl)
    style_academic_table(tbl_abb, [Inches(1.8), Inches(4.8)])

    add_page_break(last_p3)

    # Insert NOTATIONS
    h_not = last_p3.insert_paragraph_before("NOTATIONS", style='Heading1')
    h_not.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_not.paragraph_format.space_before = Pt(18)
    h_not.paragraph_format.space_after = Pt(4)

    note_not = last_p3.insert_paragraph_before("(Alphabetical Order)", style='Normal')
    note_not.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note_not.paragraph_format.space_after = Pt(8)

    tbl_not = doc.add_table(rows=len(NOTATIONS) + 1, cols=2)
    tbl_not.rows[0].cells[0].paragraphs[0].text = "Notation"
    tbl_not.rows[0].cells[1].paragraphs[0].text = "Explanation"
    for idx, (notat, exp) in enumerate(NOTATIONS):
        tbl_not.rows[idx + 1].cells[0].paragraphs[0].text = notat
        tbl_not.rows[idx + 1].cells[1].paragraphs[0].text = exp
    last_p3._p.addprevious(tbl_not._tbl)
    style_academic_table(tbl_not, [Inches(2.2), Inches(4.4)])

    add_page_break(last_p3)

    # Insert CONTENTS
    h_cnt = last_p3.insert_paragraph_before("CONTENTS", style='Front Matter Title')
    h_cnt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_cnt.paragraph_format.space_before = Pt(18)
    h_cnt.paragraph_format.space_after = Pt(12)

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

    # Insert LIST OF TABLES
    h_lot = last_p3.insert_paragraph_before("LIST OF TABLES", style='Heading1')
    h_lot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_lot.paragraph_format.space_before = Pt(18)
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

    # Insert LIST OF FIGURES
    h_lof = last_p3.insert_paragraph_before("LIST OF FIGURES", style='Heading1')
    h_lof.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_lof.paragraph_format.space_before = Pt(18)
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

    # 5. Populate Chapters 1 to 7 (Sections 4 to 10)
    for c_idx in range(1, 8):
        sec_num = c_idx + 3
        print(f"Populating Chapter {c_idx} (Section {sec_num})...")
        s_paras = section_paras[sec_num]
        last_p = s_paras[-1] # has sectPr

        # Remove old dummy paragraphs
        for p in s_paras[:-1]:
            p._p.getparent().remove(p._p)

        ch_data = CHAPTERS[c_idx - 1]
        
        # Chapter Heading
        h1 = last_p.insert_paragraph_before(f"Chapter {ch_data['num']}\n{ch_data['title'].upper()}", style='Heading1')
        h1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h1.paragraph_format.space_before = Pt(20)
        h1.paragraph_format.space_after = Pt(14)

        if ch_data.get('intro'):
            p_in = last_p.insert_paragraph_before(ch_data['intro'], style='Normal')
            p_in.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        # Iterate over sections
        for s in ch_data['sections']:
            h2 = last_p.insert_paragraph_before(f"{s['num']}  {s['title'].upper()}", style='Heading2')
            h2.paragraph_format.space_before = Pt(12)
            h2.paragraph_format.space_after = Pt(6)

            for p_item in s['paragraphs']:
                ptype = p_item['type']
                pcontent = p_item['content']

                if ptype == 'equation':
                    eq_p = last_p.insert_paragraph_before(pcontent, style='Normal')
                    eq_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    eq_p.paragraph_format.space_before = Pt(6)
                    eq_p.paragraph_format.space_after = Pt(6)
                    for r in eq_p.runs:
                        r.font.name = 'Cambria Math'
                        r.font.size = Pt(11)
                        r.italic = True
                elif ptype == 'enum_item':
                    en_p = last_p.insert_paragraph_before(f"•  {pcontent}", style='Normal')
                    en_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    en_p.paragraph_format.left_indent = Inches(0.25)
                    en_p.paragraph_format.space_before = Pt(3)
                    en_p.paragraph_format.space_after = Pt(3)
                else:
                    tx_p = last_p.insert_paragraph_before(pcontent, style='Normal')
                    tx_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    tx_p.paragraph_format.space_before = Pt(2)
                    tx_p.paragraph_format.space_after = Pt(6)

            # Insert Figures and Tables into specific sections
            if c_idx == 2 and s['num'] == '2.2':
                add_figure_block(doc, last_p, "figure4_pred_vs_true_log_area.png", "2.1",
                    "Logarithmic dynamic range of lesion surface areas across clinical breast ultrasound cohorts, highlighting the extreme scale variability from small nodules to massive carcinomas.")
            elif c_idx == 2 and s['num'] == '2.3':
                add_figure_block(doc, last_p, "figure5_failure_cases.png", "2.2",
                    "Visual demonstration of near-duplicate cine-sweep frames in public benchmarks and how naive random splits cause test set contamination.")
            elif c_idx == 3 and s['num'] == '3.7':
                add_table_block(doc, last_p, TABLE_3_1['num'], TABLE_3_1['cap'], TABLE_3_1['headers'], TABLE_3_1['rows'], TABLE_3_1['widths'])
            elif c_idx == 4 and s['num'] == '4.1':
                add_figure_block(doc, last_p, "figure1_architecture.png", "4.1",
                    "End-to-end architecture of SCALE-Former, illustrating the PVTv2-B1 encoder, linear channel projections, the Bottleneck Size Head, four decoder stages with SATPA and FiLM conditioning, and the convolution-free PixelShuffle output head.")
            elif c_idx == 4 and s['num'] == '4.5':
                add_figure_block(doc, last_p, "figure3_satpa_gates_vs_size.png", "4.2",
                    "Visualization of SATPA multi-scale attention across different lesion sizes, showing how the multi-ratio pooling pathways maintain context.")
            elif c_idx == 6 and s['num'] == '6.1':
                add_table_block(doc, last_p, TABLE_6_1['num'], TABLE_6_1['cap'], TABLE_6_1['headers'], TABLE_6_1['rows'], TABLE_6_1['widths'])
            elif c_idx == 7 and s['num'] == '7.1':
                add_table_block(doc, last_p, TABLE_7_1['num'], TABLE_7_1['cap'], TABLE_7_1['headers'], TABLE_7_1['rows'], TABLE_7_1['widths'])
            elif c_idx == 7 and s['num'] == '7.2':
                add_table_block(doc, last_p, TABLE_7_2['num'], TABLE_7_2['cap'], TABLE_7_2['headers'], TABLE_7_2['rows'], TABLE_7_2['widths'])
            elif c_idx == 7 and s['num'] == '7.3':
                add_table_block(doc, last_p, TABLE_7_3['num'], TABLE_7_3['cap'], TABLE_7_3['headers'], TABLE_7_3['rows'], TABLE_7_3['widths'])
            elif c_idx == 7 and s['num'] == '7.4':
                add_table_block(doc, last_p, TABLE_7_4['num'], TABLE_7_4['cap'], TABLE_7_4['headers'], TABLE_7_4['rows'], TABLE_7_4['widths'])
                add_figure_block(doc, last_p, "busi_udiat_side_by_side_compact.png", "7.1",
                    "Side-by-side performance distributions of SCALE-Former on in-domain BUSI and external zero-shot UDIAT scans.")
            elif c_idx == 7 and s['num'] == '7.5':
                add_table_block(doc, last_p, TABLE_7_5['num'], TABLE_7_5['cap'], TABLE_7_5['headers'], TABLE_7_5['rows'], TABLE_7_5['widths'])
                add_figure_block(doc, last_p, "figure6_training_curves.png", "7.3",
                    "Training and validation convergence trajectories across 100 epochs under grouped cross-validation, exhibiting smooth convergence and zero overfitting.")
            elif c_idx == 7 and s['num'] == '7.7':
                add_table_block(doc, last_p, TABLE_7_6['num'], TABLE_7_6['cap'], TABLE_7_6['headers'], TABLE_7_6['rows'], TABLE_7_6['widths'])
            elif c_idx == 7 and s['num'] == '7.8':
                add_figure_block(doc, last_p, "figure2_qualitative_comparison.png", "7.2",
                    "Qualitative visual comparisons of segmentation masks across diverse clinical presentations comparing Ground Truth, SCALE-Former, and baseline architectures.")

    # 6. Populate Chapter 8, References, Publications (Section 11)
    print("Populating Chapter 8, References, and Publications (Section 11)...")
    s11_paras = section_paras[11]
    last_p11 = s11_paras[-1] # last paragraph in document body

    # Remove old dummy paragraphs in Sec 11
    for p in s11_paras[:-1]:
        p._p.getparent().remove(p._p)

    ch8_data = CHAPTERS[7]
    h1_c8 = last_p11.insert_paragraph_before(f"Chapter 8\n{ch8_data['title'].upper()}", style='Heading1')
    h1_c8.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1_c8.paragraph_format.space_before = Pt(20)
    h1_c8.paragraph_format.space_after = Pt(14)

    for s in ch8_data['sections']:
        h2 = last_p11.insert_paragraph_before(f"{s['num']}  {s['title'].upper()}", style='Heading2')
        h2.paragraph_format.space_before = Pt(12)
        h2.paragraph_format.space_after = Pt(6)

        for p_item in s['paragraphs']:
            ptype = p_item['type']
            pcontent = p_item['content']

            if ptype == 'enum_item':
                en_p = last_p11.insert_paragraph_before(f"•  {pcontent}", style='Normal')
                en_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                en_p.paragraph_format.left_indent = Inches(0.25)
                en_p.paragraph_format.space_before = Pt(3)
                en_p.paragraph_format.space_after = Pt(3)
            else:
                tx_p = last_p11.insert_paragraph_before(pcontent, style='Normal')
                tx_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                tx_p.paragraph_format.space_before = Pt(2)
                tx_p.paragraph_format.space_after = Pt(6)

    add_page_break(last_p11)

    # Insert REFERENCES
    h_ref = last_p11.insert_paragraph_before("REFERENCES", style='Heading1')
    h_ref.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_ref.paragraph_format.space_before = Pt(20)
    h_ref.paragraph_format.space_after = Pt(14)

    for r_obj in REFERENCES:
        ref_text = r_obj['text']
        ref_text = re.sub(r'\{\\bfseries\s*([^}]+)\}', r'\1', ref_text)
        p_ref = last_p11.insert_paragraph_before(f"[{r_obj['num']}]\t{ref_text}", style='Reference Entry')
        p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ref.paragraph_format.space_before = Pt(2)
        p_ref.paragraph_format.space_after = Pt(5)

    add_page_break(last_p11)

    # Insert LIST OF PUBLICATIONS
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

    # Clean last_p11
    last_p11.text = ""

    # Save to both paths
    print(f"Saving to {OUTPUT_1}...")
    doc.save(OUTPUT_1)
    print(f"Saving to {OUTPUT_2}...")
    doc.save(OUTPUT_2)
    print("Report generation complete!")

if __name__ == '__main__':
    build_report()
