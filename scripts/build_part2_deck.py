"""Build report/cs-part-2.pptx from the CS-phase-2.pptx template (title slide + wave closing slide kept)."""
import copy
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(sys.argv[1])
SRC, OUT = ROOT / "report/CS-phase-2.pptx", ROOT / "report/cs-part-2.pptx"
FIG = ROOT / "results/figures/report"

NAVY, ORANGE, TEAL = RGBColor(0x0E, 0x28, 0x41), RGBColor(0xE9, 0x71, 0x32), RGBColor(0x15, 0x60, 0x82)
INK, MUTED, TINT, LINE, WHITE = (RGBColor(0x1F, 0x1F, 0x1F), RGBColor(0x5E, 0x5E, 0x5E), RGBColor(0xF2, 0xF4, 0xF7),
                                 RGBColor(0xD0, 0xD5, 0xDD), RGBColor(0xFF, 0xFF, 0xFF))
GREEN = RGBColor(0x19, 0x6B, 0x24)

prs = Presentation(SRC)
TITLE_ONLY = prs.slide_layouts[5]


# ------------------------------------------------------------------ helpers
def drop_slide(prs, index):
    sldIdLst = prs.slides._sldIdLst
    sld = sldIdLst[index]
    prs.part.drop_rel(sld.rId)
    sldIdLst.remove(sld)


def move_to_end(prs, index):
    sldIdLst = prs.slides._sldIdLst
    el = sldIdLst[index]
    sldIdLst.remove(el)
    sldIdLst.append(el)


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         name=None, space_after=6):
    """runs: str, or list of paragraphs; each paragraph a str or list of (text, {bold,color,size,italic})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, name=None):
    tb = text(slide, x, y, w, h, items, size=size, name=name, space_after=10)
    for p in tb.text_frame.paragraphs:
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.25)))
        pPr.set("indent", str(-Inches(0.25)))
        for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
            for e in pPr.findall(qn(tag)):
                pPr.remove(e)
        clr = etree.SubElement(pPr, qn("a:buClr"))
        etree.SubElement(clr, qn("a:srgbClr")).set("val", "E97132")
        etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
    return tb


def card(slide, x, y, w, h, fill=TINT, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def stat(slide, x, y, w, value, label, color=NAVY, vsize=40, name=None):
    card(slide, x, y, w, 1.75, name=f"{name} card" if name else None)
    text(slide, x + 0.25, y + 0.2, w - 0.5, 0.75, value, size=vsize, bold=True, color=color, name=name)
    text(slide, x + 0.25, y + 1.0, w - 0.5, 0.65, label, size=13, color=MUTED)


def new_slide(title, notes):
    s = prs.slides.add_slide(TITLE_ONLY)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx != 0:
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.35), Inches(12.1), Inches(1.0)
    t.text_frame.text = title
    for r in t.text_frame.paragraphs[0].runs:
        r.font.size = Pt(34)
        r.font.bold = True
        r.font.color.rgb = NAVY
    t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    s.notes_slide.notes_text_frame.text = notes
    return s


def table(slide, x, y, w, rows, col_w, size=14, header_fill=NAVY, highlight=None, name=None):
    n_r, n_c = len(rows), len(rows[0])
    gt = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(0.42 * n_r))
    if name:
        gt.name = name
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    for a in ("bandRow", "firstRow"):
        tblPr.set(a, "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # No Style, Table Grid
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(0.42)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.1)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            hl = highlight and i in highlight
            c.fill.fore_color.rgb = header_fill if i == 0 else (RGBColor(0xFD, 0xEB, 0xDF) if hl else (WHITE if i % 2 else TINT))
            tf = c.text_frame
            tf.text = str(val)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            for r in p.runs:
                r.font.size = Pt(size)
                r.font.bold = i == 0 or bool(hl)
                r.font.color.rgb = WHITE if i == 0 else INK
            # thin borders
            tcPr = c._tc.get_or_add_tcPr()
            for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = etree.SubElement(tcPr, qn(side))
                ln.set("w", "6350")
                sf = etree.SubElement(ln, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr")).set("val", "D0D5DD")
    return gt


def box(slide, x, y, w, h, label, fill, font=WHITE, size=14, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.15
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = label if isinstance(label, list) else [label]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size if i == 0 else size - 3)
        r.font.bold = i == 0
        r.font.color.rgb = font
    return s


def arrow(slide, x1, y1, x2, y2, color=MUTED):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(1.75)
    ln = c.line._get_or_add_ln()
    etree.SubElement(ln, qn("a:tailEnd")).set("type", "triangle")
    return c


def picture(slide, path, x, y, w=None, h=None, name=None, alt=""):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


# ------------------------------------------------------------------ structure: keep title (0) and wave (4)
for idx in (3, 2, 1):
    drop_slide(prs, idx)
from pptx.opc.packuri import PackURI
prs.slides[1].part.partname = PackURI("/ppt/slides/slide99.xml")   # keep its name clear of new slides' names

# ---- title
s1 = prs.slides[0]
tf = s1.shapes.title.text_frame
runs = [r for p in tf.paragraphs for r in p.runs]
runs[0].text = "CS Forecast Part 2 Findings"
for r in runs[1:]:
    r.text = ""
runs[-1].text = "Does memory help? Final results"
s1.notes_slide.notes_text_frame.text = (
    "Part 2 picks up where the Phase 2 deck stopped: the full tuning grid with positions, the hybrid model, "
    "the LSTM, a 5-fold cross-validation, and the final answer to the question: does remembering the round beat a model that only sees "
    "the current moment?")

# ---- intro: the problem
s = new_slide("The problem: who will win this round?",
              "For anyone who did not see Phase 2. Counter-Strike is played in rounds between two teams, CT and T. "
              "Every half second we predict the probability that CT wins the round, like the live graphic on a "
              "broadcast. The data is ESTA: 289 professional matches on the map Inferno, split by match so no match is in both "
              "training and test. We score with log loss: it punishes confident wrong predictions, and lower is better. "
              "A coin flip scores 0.693 and our best test score is 0.417. The FFNN and the GRU are both neural networks; "
              "the main difference is that the GRU remembers the round so far. That is how we test whether memory helps. "
              "In the rest of the deck, 'pos' means the model also gets the player-position features.")
for i, (head, body) in enumerate([
    ("The data", "289 professional CS:GO matches on one map, Inferno: 7,647 rounds. Split by match: 70 / 10 / 20."),
    ("The prediction", "Every half second: the probability that CT wins this round, using only what has happened so far."),
    ("The score", "Log loss: confident mistakes cost most, lower is better. Coin flip 0.693, our best 0.417 (test)."),
]):
    x = 0.6 + i * 4.15
    card(s, x, 1.6, 3.85, 1.95, name=f"Card intro {i + 1}")
    text(s, x + 0.25, 1.8, 3.35, 1.65, [[(head, {"size": 18, "bold": True, "color": NAVY})],
                                       [(body, {"size": 14})]], name=f"Intro {head}")
table(s, 0.6, 3.95, 12.15, [
    ["Model", "Type", "What it sees"],
    ["LightGBM", "Decision trees", "Current moment only"],
    ["FFNN", "Neural network", "Current moment only"],
    ["GRU", "Neural network with memory", "The whole round so far"],
], [2.75, 4.4, 5.0], size=15, highlight={3}, name="Table models")
text(s, 0.6, 5.95, 12.1, 0.8, [[("The question: ", {"bold": True, "color": ORANGE}),
                               ("does remembering the round beat looking only at the current moment?", {"bold": True, "color": NAVY})]],
     size=18, name="Question")

# ---- where Phase 2 left off
s = new_slide("Where Phase 2 left off",
              "Recap. The pre-registered test passed: GRU beat LightGBM. But the FFNN, the same network without memory, "
              "gained the same amount, so the gain was the neural model, not memory. Positions helped every model. "
              "Three open questions: would a full tuning grid change the picture, would a model that remembers only "
              "movement do better, and does it matter whether the recurrent model is a GRU or an LSTM?")
stat(s, 0.6, 1.65, 3.85, "−0.0068", "GRU − LightGBM (test): the pre-registered test passed", color=GREEN, name="Stat H1")
stat(s, 4.75, 1.65, 3.85, "+0.0001", "GRU − FFNN (test): memory adds nothing; the gain is the model family", color=NAVY, name="Stat memory")
stat(s, 8.9, 1.65, 3.85, "≈ −0.005", "Adding player positions: every model improves (−0.004 to −0.006)", color=GREEN, name="Stat positions")
text(s, 0.6, 3.75, 12.1, 0.4, "Open questions going into Part 2", size=20, bold=True, color=NAVY)
bullets(s, 0.6, 4.3, 12.1, 2.4, [
    [("Full tuning grid with positions: ", {"bold": True}), ("the FFNN and GRU + positions reused their earlier architectures. Would retuning move the gap?", {})],
    [("Hybrid model: ", {"bold": True}), ("would a GRU that remembers only movement beat its twin FFNN, the same network without memory?", {})],
    [("LSTM: ", {"bold": True}), ("does the recurrent cell type matter?", {})],
], size=16)

# ---- full grid
s = new_slide("Retuning with the full grid changed nothing",
              "Both neural models with positions were retuned on the same 18-config grid as everything else. Test "
              "scores moved by less than 0.0005. The GRU's edge over the FFNN is still there on test but not on "
              "validation, so it does not replicate. If asked how the FFNN was trained: we searched 18 versions (64, 128 or 256 "
              "units; 1 or 2 layers; dropout 0, 0.2 or 0.4) and picked the best on validation, never on test. The winner was the "
              "smallest size: two hidden layers of 64 units with dropout 0.4, 7,425 parameters, about ten times fewer than the GRU. "
              "It trained on 205 matches with Adam, learning rate 0.001, 64 rounds per batch, stopping after 10 epochs without a "
              "validation improvement, and we average 5 seeds. All 18 versions scored almost the same, so a bigger network was not the answer.")
table(s, 0.6, 1.7, 6.9, [
    ["Model (test log loss)", "Earlier architecture", "Full grid"],
    ["FFNN + positions", "0.4188", "0.4186"],
    ["GRU + positions", "0.4170", "0.4167"],
], [2.9, 2.0, 2.0], size=15, name="Table retune")
text(s, 0.6, 3.25, 6.9, 0.4, "All 18 configs lie within 0.003 on validation: the grid is flat.", size=14, color=MUTED)
card(s, 8.0, 1.7, 4.7, 4.6, name="Card memory gap")
text(s, 8.3, 1.95, 4.1, 0.4, "GRU + pos − FFNN + pos", size=16, bold=True, color=NAVY)
text(s, 8.3, 2.55, 4.1, 0.9, [[("−0.0019", {"size": 40, "bold": True, "color": GREEN})]], name="Gap test")
text(s, 8.3, 3.45, 4.1, 0.4, "test, CI [−0.0034, −0.0003]", size=13, color=MUTED)
text(s, 8.3, 4.15, 4.1, 0.9, [[("−0.0006", {"size": 40, "bold": True, "color": MUTED})]], name="Gap val")
text(s, 8.3, 5.05, 4.1, 0.6, "validation, CI [−0.0032, +0.0021]: not significant", size=13, color=MUTED)
bullets(s, 0.6, 4.0, 6.9, 2.4, [
    "Reusing the earlier architectures cost nothing",
    "Memory's small test-only edge survives retuning, but still not on validation",
    "The gap sits late in long rounds (checked again with cross-validation)",
], size=16)

# ---- hybrid
s = new_slide("The hybrid: memory only for movement",
              "The hybrid gives memory only to the 20 position features through a GRU, while a feed-forward branch "
              "reads the whole current frame. The twin FFNN is identical except the GRU is replaced by feed-forward "
              "layers, so the difference between them isolates memory of movement. Result: it ties the plain GRU with positions and its "
              "small test gain over the twin FFNN vanishes on validation. Shrinking the network to hidden 16 or 32 changed "
              "nothing either.")
box(s, 0.6, 1.75, 2.6, 0.95, ["20 position features", "distances, spread, speed"], TEAL, name="In positions")
box(s, 0.6, 3.35, 2.6, 0.95, ["Whole current frame", "49 features"], TEAL, name="In frame")
box(s, 3.75, 1.75, 2.3, 0.95, ["GRU", "memory of movement"], ORANGE, name="GRU branch")
box(s, 3.75, 3.35, 2.3, 0.95, ["Feed-forward", "no memory"], NAVY, name="FF branch")
box(s, 6.6, 2.55, 1.6, 0.95, ["Join +", "output"], NAVY, size=14, name="Head")
arrow(s, 3.2, 2.225, 3.75, 2.225)
arrow(s, 3.2, 3.825, 3.75, 3.825)
arrow(s, 6.05, 2.225, 6.6, 2.85)
arrow(s, 6.05, 3.825, 6.6, 3.2)
text(s, 0.6, 4.55, 7.6, 0.7, [[("Twin FFNN: ", {"bold": True, "color": NAVY}),
                                ("the same network with the GRU swapped for feed-forward layers. Same inputs, no memory.", {})]],
     size=14, color=INK)
text(s, 0.6, 5.35, 7.6, 1.0, [[("Smaller networks (hidden 16 / 32): ", {"bold": True, "color": NAVY}),
                                ("validation level with the main runs (0.4100), test 0.0018 worse. The grid is flat, and "
                                 "~0.002 test swings are noise.", {})]], size=14, color=INK)
table(s, 8.5, 1.75, 4.2, [
    ["Model", "Test", "Val"],
    ["Hybrid", "0.4168", "0.4102"],
    ["Twin FFNN", "0.4184", "0.4101"],
    ["GRU + pos", "0.4167", "0.4099"],
], [2.2, 1.0, 1.0], size=14, highlight={1}, name="Table hybrid")
card(s, 8.5, 3.95, 4.2, 2.35, name="Card hybrid diff")
text(s, 8.75, 4.15, 3.8, 0.4, "Hybrid − twin FFNN", size=15, bold=True, color=NAVY)
text(s, 8.75, 4.6, 3.8, 1.6, [
    [("−0.0015", {"size": 26, "bold": True, "color": MUTED}), ("  test", {"size": 13, "color": MUTED})],
    [("+0.0001", {"size": 26, "bold": True, "color": MUTED}), ("  validation", {"size": 13, "color": MUTED})],
], name="Hybrid diffs")

# ---- LSTM
s = new_slide("LSTM: the cell type doesn't matter",
              "Swapping the GRU for an LSTM, same grid and seeds: without positions all three models are identical "
              "to four decimals. With positions the LSTM lands on the FFNN, not the GRU. A second recurrent model "
              "does not reproduce the GRU's small overall edge on test, and that edge also disappears on validation and in "
              "cross-validation. Late rounds are a separate question, which we come to after cross-validation.")
table(s, 0.6, 1.75, 7.2, [
    ["Test log loss", "LSTM", "GRU", "FFNN (no memory)"],
    ["Frame + context", "0.4231", "0.4231", "0.4230"],
    ["+ positions", "0.4184", "0.4167", "0.4186"],
], [2.1, 1.5, 1.5, 2.1], size=15, name="Table LSTM")
bullets(s, 0.6, 3.4, 7.2, 3.0, [
    [("Without positions: ", {"bold": True}), ("LSTM = GRU = FFNN, to four decimals", {})],
    [("With positions: ", {"bold": True}), ("the LSTM matches the FFNN (−0.0002), not the GRU", {})],
    [("GRU + pos − LSTM + pos: ", {"bold": True}), ("−0.0017 on test, −0.0006 (not significant) on validation", {})],
], size=16)
card(s, 8.3, 1.75, 4.4, 3.6, name="Card LSTM takeaway")
text(s, 8.6, 2.0, 3.8, 3.2, [
    [("Reading", {"size": 18, "bold": True, "color": NAVY})],
    [("Two recurrent models with the same memory budget disagree: the LSTM ties the FFNN, which has no memory "
      "at all.", {"size": 15})],
    [("The GRU's small overall edge on test doesn't hold up on validation or in cross-validation.", {"size": 15, "bold": True, "color": ORANGE})],
], space_after=12)

# ---- paired overview
s = new_slide("Every comparison at a glance",
              "Twelve paired comparisons, test filled and validation hollow, with 95 percent match-bootstrap intervals. "
              "Model family and position features move the score. Every memory comparison straddles zero on "
              "validation.")
picture(s, FIG / "paired_overview.png", 0.6, 1.45, h=5.55, name="Paired overview chart",
        alt="Paired differences in round-weighted log loss with 95% CIs for twelve model comparisons")
card(s, 8.35, 1.6, 4.35, 4.4, name="Card overview")
text(s, 8.65, 1.85, 3.8, 4.8, [
    [("Model family", {"size": 17, "bold": True, "color": GREEN})],
    [("Neural beats LightGBM by ~0.007", {"size": 15})],
    [("Memory", {"size": 17, "bold": True, "color": MUTED})],
    [("GRU, LSTM, hybrid, history features: all straddle 0 on validation", {"size": 15})],
    [("Features", {"size": 17, "bold": True, "color": GREEN})],
    [("Positions help every model, −0.004 to −0.006", {"size": 15})],
    [("Left of 0 = better.", {"size": 13, "color": MUTED, "italic": True})],
], space_after=8)

# ---- cross-validation
s = new_slide("Cross-validation confirms the main claims",
              "Validation had only 27 matches, so we cross-validated the six key models: five folds by match over the "
              "232 training and validation matches, same folds and frozen settings for every model, three seeds. The "
              "57 test matches were left out. Neural models beat LightGBM and positions help in every fold. Memory "
              "does not: GRU plus positions is slightly worse than FFNN plus positions. That gap is tiny, so say no "
              "overall benefit, not that memory hurts. CV scores are about 0.02 worse than test for all six models, "
              "so compare within CV, not across. If asked: the model predicts the round winner every half second, and "
              "scores are averaged within each round first. If asked why validation is so small: the split is 70/10/20, or 205, 27 "
              "and 57 matches. Training needs the most data, and test needs enough matches to back up small differences. "
              "Validation mainly picks settings, and 27 matches were enough for that, but too few to judge tiny differences, "
              "so we added cross-validation. It reused the settings from the grid search and did not search again.")
table(s, 0.6, 1.65, 5.4, [
    ["Model", "CV log loss", "Accuracy"],
    ["FFNN + pos", "0.4393", "76.7%"],
    ["GRU + pos", "0.4407", "76.6%"],
    ["FFNN", "0.4445", "76.6%"],
    ["GRU", "0.4455", "76.5%"],
    ["LightGBM + pos", "0.4474", "76.1%"],
    ["LightGBM", "0.4520", "76.0%"],
], [2.4, 1.6, 1.4], size=15, highlight={1}, name="Table CV")
text(s, 0.6, 4.85, 5.4, 1.6, [
    "5 folds by match, 232 matches, 6,142 rounds, 3 seeds. Test matches not used.",
    "The model predicts the round winner every half second; scores are averaged per round.",
], size=13, color=MUTED, name="CV setup")
for i, (val, label, sub_, col) in enumerate([
    ("−0.0075", "Neural beats LightGBM", "FFNN − LightGBM, better in 5 of 5 folds", GREEN),
    ("−0.0052", "Positions help", "FFNN with − without, better in 5 of 5 folds", GREEN),
    ("+0.0014", "Memory: no overall benefit", "GRU + pos − FFNN + pos, better in 1 of 5 folds", MUTED),
]):
    y = 1.65 + i * 1.6
    card(s, 6.5, y, 6.2, 1.4, name=f"Card CV {i + 1}")
    text(s, 6.75, y + 0.36, 2.3, 0.7, val, size=32, bold=True, color=col, name=f"CV value {i + 1}")
    text(s, 9.1, y + 0.28, 3.4, 1.0, [[(label, {"size": 16, "bold": True, "color": NAVY})],
                                     [(sub_, {"size": 13, "color": MUTED})]], space_after=3, name=f"CV claim {i + 1}")

# ---- average performance through the round
s = new_slide("How each model performs through a round",
              "This is the average over all 6,142 cross-validation rounds, in 20-second steps. Left: every model starts near 0.60 and "
              "improves steadily as the round plays out; the lines almost overlap, so time into the round matters far more than "
              "the choice of model. In accuracy terms that is about 64 percent in the first 20 seconds and about 96 percent "
              "after 140 seconds. Right: the same data as a difference from plain LightGBM, so below zero is better. The two "
              "neural models with positions lead through the middle, by about 0.02 between 80 and 120 seconds. After two minutes "
              "the FFNN loses its lead and the GRU keeps more of it. Caution: later points contain only the rounds that "
              "lasted that long, 21 percent at 120 seconds and 6 percent at 140, so the right edge is noisy.")
picture(s, FIG / "round_span.png", 0.6, 1.35, w=12.1, name="Round span chart",
        alt="Log loss of six models by 20-second bucket in cross-validation, and the difference from LightGBM")
for i, (head, body, col) in enumerate([
    ("Start: all the same", "About 0.60 log loss and 64% accuracy in the first 20 s", MUTED),
    ("Middle: neural + pos lead", "About 0.02 better than LightGBM at 80–120 s", GREEN),
    ("Late: the FFNN fades", "GRU + pos beats FFNN + pos after 120 s, but only 21% of rounds get there", ORANGE),
]):
    text(s, 0.6 + i * 4.15, 6.05, 3.8, 1.1, [[(head, {"size": 16, "bold": True, "color": col})],
                                            [(body, {"size": 13})]], space_after=3, name=f"Span point {i + 1}")

# ---- where the GRU is best
s = new_slide("Where the GRU shines: after two minutes",
              "The one place the GRU wins on both cross-validation and test is after two minutes. Between 120 and 140 "
              "seconds it also beats LightGBM plus positions in both. It does not win overall because only about one "
              "round in five lasts that long and it is slightly worse early in cross-validation. Be careful: we looked "
              "at this after the main results, and the tuned GRU has about ten times the parameters of the tuned FFNN, "
              "so this is a lead, not proof that memory is the cause.")
picture(s, FIG / "late_rounds.png", 0.6, 1.6, w=7.9, name="Late rounds chart",
        alt="GRU + pos minus FFNN + pos log loss by 20-second bucket, cross-validation and test; below 0 after 120 s in both")
card(s, 8.85, 1.6, 3.85, 4.2, name="Card late rounds")
text(s, 9.1, 1.85, 3.35, 4.5, [
    [("120–140 s", {"size": 17, "bold": True, "color": GREEN})],
    [("GRU better by 0.008 (CV) and 0.011 (test). Beats LightGBM too.", {"size": 14})],
    [("Why it doesn't win overall", {"size": 17, "bold": True, "color": NAVY})],
    [("Only 21% of rounds last past 2 minutes.", {"size": 14})],
    [("A lead, not proof", {"size": 17, "bold": True, "color": ORANGE})],
    [("Found after the main results, and the GRU is about 10× larger than the FFNN.", {"size": 14})],
], space_after=8)

# ---- accuracy / F1
s = new_slide("Accuracy and F1 can't separate the models",
              "The classes are balanced: CT wins 49 to 52 percent of rounds in every split, so accuracy is meaningful "
              "and balanced accuracy matches it. But every trained model is within about one point. Threshold metrics "
              "ignore confidence, which is exactly where the models differ, so log loss stays the headline metric.")
cd = CategoryChartData()
names = ["LightGBM", "FFNN", "GRU", "LSTM", "LightGBM + pos", "FFNN + pos", "GRU + pos", "Hybrid"]
cd.categories = names
cd.add_series("Accuracy (%)", (77.6, 78.1, 77.9, 77.9, 77.7, 78.4, 78.2, 78.5))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.5), Inches(7.3), Inches(5.1), cd)
gf.name = "Accuracy chart"
ch = gf.chart
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = "Test accuracy (round-weighted, threshold 0.5)"
for r in ch.chart_title.text_frame.paragraphs[0].runs:
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = NAVY
plot = ch.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = '0.0"%"'
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(12)
dl.font.color.rgb = INK
ser = plot.series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = TEAL
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 50, 85
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = LINE
va.tick_labels.font.size = Pt(11)
va.tick_labels.font.color.rgb = MUTED
va.format.line.fill.background()
ca = ch.category_axis
ca.tick_labels.font.size = Pt(12)
ca.tick_labels.font.color.rgb = INK
ca.reverse_order = True
ca.format.line.color.rgb = LINE
stat(s, 8.4, 1.6, 4.3, "49–52%", "of rounds won by CT in every split: the classes are balanced", name="Stat balance")
table(s, 8.4, 3.65, 4.3, [
    ["Test", "Accuracy", "Macro F1"],
    ["Constant", "50.6%", "0.336"],
    ["LightGBM", "77.6%", "0.776"],
    ["GRU + pos", "78.2%", "0.782"],
    ["Hybrid", "78.5%", "0.784"],
], [1.7, 1.3, 1.3], size=13, name="Table F1")
text(s, 8.4, 5.9, 4.3, 0.8, "Balanced accuracy = accuracy to within 0.001. Log loss stays the primary metric.",
     size=12, color=MUTED)

# ---- case rounds
s = new_slide("Where the models fail: reaction, not memory",
              "Four test rounds chosen by fixed rules, not by hand. The models are wrong when the decisive event has "
              "not happened yet: in the upset, one CT player clutches a defuse and every model had CT under 5 percent "
              "for at least 24 seconds. When the kill happens, all models update in the same frame or two. Memory does "
              "not help predict a clutch.")
picture(s, FIG / "case_rounds.png", 0.6, 1.45, h=5.45, name="Case rounds chart",
        alt="Win probability through four test rounds for LightGBM, FFNN and GRU with positions")
card(s, 9.55, 1.6, 3.15, 5.2, name="Card cases")
text(s, 9.8, 1.85, 2.7, 4.8, [
    [("Upset", {"size": 16, "bold": True, "color": NAVY})],
    [("A 1-player clutch: every model had CT under 5% for 24 s or more", {"size": 14})],
    [("Retake", {"size": 16, "bold": True, "color": NAVY})],
    [("All models jump within a frame or two of the kills", {"size": 14})],
    [("Save", {"size": 16, "bold": True, "color": NAVY})],
    [("Low equipment told the neural models early: CT under 5% within 10 s", {"size": 14})],
    [("Lesson", {"size": 16, "bold": True, "color": ORANGE})],
    [("Errors come before the decisive event, and no model sees it coming", {"size": 14})],
], space_after=8)

# ---- future work
s = new_slide("Future work: most of it is feasible now",
              "None of these has been run. The first is the priority: study the rounds the model gets wrong, work out what it "
              "couldn't see, and add that as new input. Its worst misses are upsets, where the poorer team wins. The model sees "
              "mostly team totals: two players with 99 and 1 health look the same as two players with 50 each, but they are not "
              "the same fight. So we would add each player's health and weapon. We would look for patterns only in training and "
              "validation rounds, so the test set stays a fair check. It is not a guaranteed gain: some upsets are just one "
              "player making a great play, and the contact features we tried did not improve the hybrid. Player weapons and "
              "health are already in the files we downloaded. Second, a GRU and an FFNN of equal size on long rounds, with the "
              "rule fixed in advance, would show whether the late advantage is memory or just a bigger network. The limit is "
              "data: only 326 test rounds pass two minutes, so it is best done together with more maps. Third, Mirage is in the same dataset with 278 "
              "matches, and the same pipeline should work once its bomb-site positions are computed. Fourth, removing score and "
              "economy tests whether memory matters when the context is not given. The last one needs a new architecture, so it is "
              "a larger project. For scale, tuning and training the hybrid took about 17 minutes on a Colab T4 GPU.")
table(s, 0.6, 1.6, 12.15, [
    ["Next step", "What it would tell us", "Feasible?"],
    ["1. Features for the missed rounds", "Can weapons and health per player catch upsets?", "Yes: data already downloaded"],
    ["2. Equal-size GRU vs. FFNN, late rounds", "Is the late edge memory, or a bigger network?", "Partly: needs more long rounds"],
    ["3. A second map (Mirage)", "Do the findings hold beyond Inferno?", "Yes: 278 matches, 0.7 GB"],
    ["4. GRU without score and economy", "Does memory matter when context is hidden?", "Yes: same data and code"],
    ["5. Attention over the ten players", "Do individual duels carry more signal?", "Harder: needs a new model"],
], [4.45, 4.3, 3.4], size=14, highlight={1}, name="Table future work")
card(s, 0.6, 4.45, 12.15, 2.5, name="Card future work")
text(s, 0.9, 4.6, 11.55, 0.4, "What we would try first: learn from the rounds it gets wrong", size=18, bold=True, color=ORANGE,
     name="Future priority")
for i, (head, body) in enumerate([
    ("1. Study the misses", "When the clearly poorer team wins, the model picks the wrong winner 52% of the time."),
    ("2. Find what it couldn't see", "It sees mostly team totals. 99 + 1 health looks the same as 50 + 50."),
    ("3. Add that as new input", "Each player's health and weapon, then retrain and check on the test set."),
]):
    text(s, 0.9 + i * 3.95, 5.2, 3.6, 1.6, [[(head, {"size": 16, "bold": True, "color": NAVY})],
                                           [(body, {"size": 14})]], space_after=4, name=f"Future step {i + 1}")

# ---- closing: wave slide (template slide 5), moved to the end
move_to_end(prs, 1)
wave = prs.slides[len(prs.slides) - 1]
for sh in list(wave.shapes):
    if sh.shape_type == 13:  # the old "Next" picture
        sh._element.getparent().remove(sh._element)
text(wave, 0.8, 0.55, 11.7, 0.8, "Conclusion", size=36, bold=True, color=NAVY)
bullets(wave, 0.8, 1.55, 6.9, 3.9, [
    [("Memory gives no overall benefit. ", {"bold": True}),
     ("Cross-validation agrees, and carrying memory across rounds changed nothing. Exception: the GRU is better after two minutes.", {})],
    [("Neural models beat trees ", {"bold": True}), ("by about 0.007 log loss.", {})],
    [("Player positions help every model ", {"bold": True}), ("by 0.004 to 0.006.", {})],
    [("The control made the difference: ", {"bold": True}),
     ("the pre-registered test passed, but only the FFNN showed why.", {})],
], size=17)
card(wave, 8.2, 1.55, 4.4, 3.6, name="Card recommendation")
text(wave, 8.5, 1.8, 3.8, 3.2, [
    [("Recommendation", {"size": 18, "bold": True, "color": NAVY})],
    [("For live win probability: a neural snapshot model with positions (FFNN + pos).", {"size": 15})],
    [("Best in cross-validation, simpler and cheaper than the GRU.", {"size": 15, "color": MUTED})],
    [("Next step: ", {"size": 14, "bold": True, "color": ORANGE}),
     ("study the rounds it gets wrong and add what it couldn't see.", {"size": 14})],
], space_after=10)
wave.notes_slide.notes_text_frame.text = (
    "Bottom line: on Inferno, once the current frame and round context are known, remembering the round gives "
    "no overall benefit, and cross-validation agrees. If asked whether resetting the GRU every round held it back: we tried "
    "carrying its memory through the whole match, and it made no measurable difference (minus 0.0007 in "
    "cross-validation, plus 0.0010 on test, both intervals include zero). The exception is after two minutes, where the GRU is better. What helps is a neural model and player positions. The most transferable lesson is "
    "the control model: without the FFNN, the headline would have been wrong.")

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
