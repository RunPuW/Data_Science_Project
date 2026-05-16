"""Build thesis defense PPTX - clean approach.

Creates a new presentation using the template's theme, with all English content.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

TEMPLATE = r"f:\536rag\蓝白色创意科技风AI人工智能培训课件ppt演示文稿.pptx"
OUTPUT = r"f:\536rag\thesis_defense.pptx"

# Color scheme
NAVY = RGBColor(0x1E, 0x27, 0x61)
BLUE = RGBColor(0x06, 0x5A, 0x82)
DARK = RGBColor(0x36, 0x45, 0x4F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_BG = RGBColor(0xFB, 0xFB, 0xFB)
ACCENT = RGBColor(0x00, 0xA8, 0x96)

SLIDES_DATA = [
    # 1 - Title
    {"type": "title", "title": "Confidence-Gated Early-Exit RAG",
     "subtitle": "Retrieval When Necessary", "author": "Runpu Wang", "info": "CDS536 Thesis Defense"},
    # 2 - TOC
    {"type": "toc", "title": "Outline", "items": [
        "Background & Motivation", "Encoder Probe Training",
        "RAG Analysis: Why Naive Early-Exit Fails",
        "Selective Early-Exit RAG", "Conclusion"]},
    # 3 - Section
    {"type": "section", "num": "01", "title": "Background & Motivation"},
    # 4 - Content
    {"type": "content", "title": "The Problem: RAG Latency Bottleneck", "bullets": [
        "RAG deployment reality: encoder latency is a major bottleneck",
        "Multi-exit encoders offer 2.3x speedup by exiting at Layer 10",
        "But naive early-exit RAG degrades quality: F1 drops 12%",
        "Key question: why does naive early-exit fail?"]},
    # 5 - Content
    {"type": "content", "title": "Multi-Exit Encoder Architecture", "bullets": [
        "Base: BGE-base-v1.5 (12-layer BERT, 768-dim hidden states)",
        "Four exit modes: L12 (full), L10 (probe), L10_RAW (untrained), L12_INT8 (quantized)",
        "Probe head: Linear(768,768) + LayerNorm, attached after Layer 10",
        "Output: L2-normalized 768-dimensional embedding vector"]},
    # 6 - Table (NDCG)
    {"type": "table", "title": "Retrieval Quality (NDCG@10, NQ BEIR Full Corpus)",
     "headers": ["Encoder", "Exit", "NDCG@10"],
     "rows": [["probe_L10_vcr_uni (ours)", "L12", "0.524"],
              ["probe_L10_vcr_uni (ours)", "L10", "0.415"],
              ["base BGE (original)", "L12", "0.511"],
              ["base BGE v6 INT8", "L12", "0.519"],
              ["base BGE (original)", "L10 raw", "0.026"]]},
    # 7 - Section
    {"type": "section", "num": "02", "title": "Encoder Probe Training"},
    # 8 - Content
    {"type": "content", "title": "Layer Probe Diagnostic", "bullets": [
        "Raw CLS NDCG@10 by layer (from BGE pretrained weights):",
        "  L8 = 0.252 | L9 = 0.310 | L10 = 0.365 | L11 = 0.524 | L12 = 0.724",
        "L10 to L11 is the semantic integration transition point (+0.159 jump)",
        "Standard IR finetuning destroys L8-L10 geometry (CLS collapses to ~0)",
        "Key insight: start from BGE pretrained weights, NOT IR-finetuned"]},
    # 9 - Content
    {"type": "content", "title": "Buffer-Adapted Probe Training", "bullets": [
        "Freeze L1-L6: preserve low-level linguistic features",
        "Train L7-L10 + probe head: learn retrieval representations",
        "Freeze L11-L12: prevent gradient interference",
        "Data: 428K MS MARCO CE-scored triplets + 20K NQ hard negatives",
        "Hyperparams: LR=1e-5, epochs=3, batch=32, max_len=256"]},
    # 10 - Table (Anisotropy)
    {"type": "table", "title": "Loss Functions & Anisotropy Diagnosis at L10",
     "headers": ["Checkpoint", "avg_cos_sim", "eff_rank", "eff_rank%"],
     "rows": [["Loss = AoE + VICReg + Uniformity", "", "", ""],
              ["bge_raw", "0.7716", "126.4", "16.5%"],
              ["bge_ir_baseline", "0.7890", "127.4", "16.6%"],
              ["probe_L10_uniform5", "0.4944", "229.1", "29.8%"],
              ["probe_L10_vcr_uni", "0.5311", "267.8", "34.9%"]]},
    # 11 - Section
    {"type": "section", "num": "03", "title": "RAG Analysis"},
    # 12 - Table (P/R/F/B)
    {"type": "table", "title": "Per-Query P/R/F/B Classification (Table 1)",
     "headers": ["Category", "NQ L12", "NQ L10", "SciFact L12", "SciFact L10", "Kimi L10"],
     "rows": [["P (Parametric)", "30.7%", "29.4%", "47.0%", "47.6%", "21.7%"],
              ["R (Retrieval-driven)", "15.1%", "10.6%", "26.2%", "26.8%", "11.7%"],
              ["F (Distraction)", "22.3%", "23.3%", "15.5%", "14.9%", "33.9%"],
              ["B (Both fail)", "31.8%", "36.7%", "11.3%", "10.7%", "32.8%"]]},
    # 13 - Content
    {"type": "content", "title": "LLM Capacity Effect (Table 2)", "bullets": [
        "GPT-4o-mini (strong LLM): 22% distraction on NQ",
        "Kimi-k2.5 (weak LLM): 34% distraction on NQ",
        "Weaker LLMs are more vulnerable to retrieval distraction",
        "Implication: retrieval quality matters more for weaker models"]},
    # 14 - Content
    {"type": "content", "title": "Oracle RAG: Causal Chain (Table 3)", "bullets": [
        "Oracle RAG (gold passages): F1 = 0.799",
        "Closed-book (no context): F1 = 0.471",
        "L12 RAG (naive retrieval): F1 = 0.438",
        "L10 RAG (early-exit): F1 = 0.386",
        "Oracle >> CB: LLM can use good context",
        "CB > RAG: naive retrieval introduces distraction",
        "Conclusion: problem is retrieval quality, not LLM ability"]},
    # 15 - Table (P_abs)
    {"type": "table", "title": "Three-Tier Compensation: P_abs (Table 4)",
     "headers": ["Tier", "Exit", "P_abs", "95% CI"],
     "rows": [["Near-lossless", "L12_INT8", "95.2%", "[88.3, 98.1]"],
              ["Functional", "L10", "82.9%", "[73.4, 89.5]"],
              ["Non-functional", "L10_RAW", "17.1%", "[10.5, 26.6]"],
              ["LLM ablation (pooled)", "5 models", "81.0%", "--"]]},
    # 16 - Section
    {"type": "section", "num": "04", "title": "Selective Early-Exit RAG"},
    # 17 - Content
    {"type": "content", "title": "Confidence Gate: NQ Results (Table 5)", "bullets": [
        "Gate signal: L10 top-1 similarity score from Milvus",
        "Threshold tau = 0.60 (selected on dev set, n=50)",
        "Routing: score >= 0.60 -> L10 RAG, else -> closed-book",
        "Test results (n=129):",
        "  Selective L10->CB: F1=0.448, 81% L10 usage, 3.16x encoder speedup",
        "  Matches L12 quality (F1=0.447) with zero extra training"]},
    # 18 - Content
    {"type": "content", "title": "SciFact Cross-Validation (Table 6)", "bullets": [
        "SciFact (n=118): gate barely activates (98% L10 usage)",
        "L10 F1=0.763, L12 F1=0.754, Selective F1=0.763",
        "Gate adapts to dataset retrieval quality:",
        "  NQ (retrieval harmful): 19% routed to closed-book",
        "  SciFact (retrieval helpful): 2% routed to closed-book",
        "Zero-training gate automatically detects when retrieval helps vs hurts"]},
    # 19 - Content
    {"type": "content", "title": "Speed-Quality Trade-off (Table 7)", "bullets": [
        "Encoder speedup: L12=30.9ms, L10=12.1ms, Selective=9.8ms",
        "Selective achieves 3.16x encoder speedup over L12",
        "End-to-end speedup: 1.21x (generation dominates E2E latency)",
        "Deployment tiers:",
        "  INT8 quant only: 5.8x speedup (safest)",
        "  Early exit L10: 2.3x speedup (viable)",
        "  L10 + INT8 combined: ~3x speedup (best for latency-sensitive)"]},
    # 20 - Conclusion
    {"type": "conclusion", "title": "Conclusion", "bullets": [
        "1. First systematic quantification of retrieval distraction in RAG",
        "2. Per-query P/R/F/B classification framework",
        "3. Zero-training confidence gate for early-exit routing",
        "4. Cross-dataset validation: gate adapts to retrieval quality",
        "Result: 3.16x encoder speedup with zero quality loss"]},
]


def add_textbox(slide, left, top, width, height, text, font_name="Times New Roman",
                font_size=16, bold=False, color=DARK, alignment=PP_ALIGN.LEFT):
    """Add a text box to a slide."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = alignment
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return txBox


def add_bullet_textbox(slide, left, top, width, height, bullets,
                       font_name="Times New Roman", font_size=16, color=DARK):
    """Add a text box with bullet points."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, bullet in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(6)
        # Add bullet character
        run = p.add_run()
        if bullet.startswith("  "):
            run.text = "    " + bullet.strip()
        else:
            run.text = bullet
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.color.rgb = color
    return txBox


def add_table(slide, left, top, width, height, headers, rows):
    """Add a table to a slide."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    table = table_shape.table

    # Style header
    for i, h in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = h
        for para in cell.text_frame.paragraphs:
            para.alignment = PP_ALIGN.CENTER
            for run in para.runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(12)
                run.font.bold = True
                run.font.color.rgb = WHITE
        # Dark header background
        tcPr = cell._tc.get_or_add_tcPr()
        solidFill = tcPr.makeelement(qn('a:solidFill'), {})
        srgbClr = solidFill.makeelement(qn('a:srgbClr'), {'val': '1E2761'})
        solidFill.append(srgbClr)
        tcPr.append(solidFill)

    # Style data rows
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.text = val
            for para in cell.text_frame.paragraphs:
                para.alignment = PP_ALIGN.CENTER
                for run in para.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(11)
                    run.font.color.rgb = DARK
            # Alternating row colors
            if r_idx % 2 == 0:
                tcPr = cell._tc.get_or_add_tcPr()
                solidFill = tcPr.makeelement(qn('a:solidFill'), {})
                srgbClr = solidFill.makeelement(qn('a:srgbClr'), {'val': 'F0F4F8'})
                solidFill.append(srgbClr)
                tcPr.append(solidFill)

    return table_shape


def set_slide_bg(slide, color_hex='FBFBFB'):
    """Set slide background color."""
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor.from_string(color_hex)


def build_title_slide(prs, d):
    """Build title/cover slide."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout
    set_slide_bg(slide)

    # Title
    add_textbox(slide, Inches(1), Inches(1.5), Inches(8), Inches(1.2),
                d["title"], "Microsoft YaHei", 36, True, NAVY, PP_ALIGN.CENTER)
    # Subtitle
    add_textbox(slide, Inches(1), Inches(2.7), Inches(8), Inches(0.6),
                d["subtitle"], "Times New Roman", 20, False, BLUE, PP_ALIGN.CENTER)
    # Author
    add_textbox(slide, Inches(1), Inches(3.8), Inches(8), Inches(0.4),
                d["author"], "Times New Roman", 18, False, DARK, PP_ALIGN.CENTER)
    # Info
    add_textbox(slide, Inches(1), Inches(4.3), Inches(8), Inches(0.4),
                d["info"], "Times New Roman", 14, False, DARK, PP_ALIGN.CENTER)
    # Decorative line
    from pptx.util import Emu
    line = slide.shapes.add_connector(1, Inches(2), Inches(3.4), Inches(8), Inches(3.4))
    line.line.color.rgb = ACCENT
    line.line.width = Pt(2)


def build_toc_slide(prs, d):
    """Build table of contents slide."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    add_textbox(slide, Inches(0.8), Inches(0.4), Inches(8), Inches(0.8),
                d["title"], "Microsoft YaHei", 32, True, NAVY, PP_ALIGN.LEFT)

    for i, item in enumerate(d["items"]):
        y = Inches(1.5 + i * 0.7)
        # Number
        add_textbox(slide, Inches(1), y, Inches(0.6), Inches(0.5),
                    f"0{i+1}", "Microsoft YaHei", 24, True, BLUE, PP_ALIGN.LEFT)
        # Text
        add_textbox(slide, Inches(1.7), y, Inches(6), Inches(0.5),
                    item, "Times New Roman", 18, False, DARK, PP_ALIGN.LEFT)


def build_section_slide(prs, d):
    """Build section divider slide."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    # Number
    add_textbox(slide, Inches(1), Inches(1.5), Inches(8), Inches(1),
                d["num"], "Microsoft YaHei", 54, True, BLUE, PP_ALIGN.LEFT)
    # Title
    add_textbox(slide, Inches(1), Inches(2.8), Inches(8), Inches(0.8),
                d["title"], "Microsoft YaHei", 28, True, NAVY, PP_ALIGN.LEFT)


def build_content_slide(prs, d):
    """Build content slide with title and bullets."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    # Title
    add_textbox(slide, Inches(0.6), Inches(0.3), Inches(8.5), Inches(0.8),
                d["title"], "Microsoft YaHei", 26, True, NAVY, PP_ALIGN.LEFT)
    # Decorative line under title
    line = slide.shapes.add_connector(1, Inches(0.6), Inches(1.1), Inches(9), Inches(1.1))
    line.line.color.rgb = ACCENT
    line.line.width = Pt(1.5)

    # Bullets
    add_bullet_textbox(slide, Inches(0.8), Inches(1.3), Inches(8.2), Inches(4.2),
                       d["bullets"], "Times New Roman", 16, DARK)


def build_table_slide(prs, d):
    """Build slide with table."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    # Title
    add_textbox(slide, Inches(0.6), Inches(0.3), Inches(8.5), Inches(0.7),
                d["title"], "Microsoft YaHei", 22, True, NAVY, PP_ALIGN.LEFT)
    # Table
    n_cols = len(d["headers"])
    col_width = 8.5 / n_cols
    add_table(slide, Inches(0.6), Inches(1.2), Inches(8.5), Inches(4),
              d["headers"], d["rows"])


def build_conclusion_slide(prs, d):
    """Build conclusion slide."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    # Title
    add_textbox(slide, Inches(1), Inches(0.5), Inches(8), Inches(0.8),
                d["title"], "Microsoft YaHei", 32, True, NAVY, PP_ALIGN.CENTER)
    # Decorative line
    line = slide.shapes.add_connector(1, Inches(2), Inches(1.3), Inches(8), Inches(1.3))
    line.line.color.rgb = ACCENT
    line.line.width = Pt(2)

    # Bullets
    add_bullet_textbox(slide, Inches(1.2), Inches(1.6), Inches(7.5), Inches(3),
                       d["bullets"], "Times New Roman", 18, DARK)

    # Thank you
    add_textbox(slide, Inches(1), Inches(5), Inches(8), Inches(0.6),
                "Thank You! Questions?", "Microsoft YaHei", 24, True, BLUE, PP_ALIGN.CENTER)


def main():
    print("Loading template for theme...")
    template_prs = Presentation(TEMPLATE)

    # Create new presentation with same dimensions
    prs = Presentation()
    prs.slide_width = template_prs.slide_width
    prs.slide_height = template_prs.slide_height

    # Use blank layout from template
    # We need to copy the slide master/theme from template
    # For simplicity, use the default blank layout

    for i, d in enumerate(SLIDES_DATA):
        stype = d["type"]
        print(f"  Building slide {i+1}: {stype} - {d.get('title', d.get('num', ''))}")

        if stype == "title":
            build_title_slide(prs, d)
        elif stype == "toc":
            build_toc_slide(prs, d)
        elif stype == "section":
            build_section_slide(prs, d)
        elif stype == "content":
            build_content_slide(prs, d)
        elif stype == "table":
            build_table_slide(prs, d)
        elif stype == "conclusion":
            build_conclusion_slide(prs, d)

    print(f"Saving to {OUTPUT}...")
    prs.save(OUTPUT)
    print("Done!")
    print(f"Total slides: {len(prs.slides)}")


if __name__ == "__main__":
    main()
