"""Phase comparison shared by the technical report and the paper appendix."""
import json
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "enhanced/runs"
PLOT = ROOT / "enhanced/reports/figures/phase_comparison.png"
FINALISTS = ("FA", "ABC", "BA")
SCORES = ("pixel_accuracy", "dice", "iou")
LABELS = ("Pixel accuracy", "Dice", "IoU")
STEPS = [
    ("Select by validation Dice.",
     "We screened 11 optimizers. Bat (BA) led at 68.96%, followed by Artificial Bee Colony (ABC) at 68.19% and Firefly (FA) at 67.53%. These scores came from six-epoch fits on 512 images at 96 × 96."),
    ("Refine the settings.",
     "For each finalist, we compared its original setting with eight alternatives for learning rate, dropout and weight decay. The 27 short runs changed the BA and ABC settings. FA retained its original values."),
    ("Scale up training.",
     "We fine-tuned a U-Net with a pretrained ResNet-18 encoder on 2,944 images. Each run used 128 × 128 inputs for eight epochs and 192 × 192 for sixteen more. Compared with Phase 2, this used 5.75 times as many images and four times as many epochs. Model size rose from 1.96 million parameters in Phase 1 to 12.46 million."),
    ("Lock the test settings.",
     "We selected checkpoints, thresholds and flip averaging on 736 validation images. We then scored all models on the same 3,669 previously examined test images, excluding uncertain pixels on a common 128 × 128 grid."),
]
NEXT = ("We propose comparing the three search methods with fixed settings and random search on the same pretrained network, with equal budgets and seeds, then testing on independent images.")


def results():
    def read(relative):
        return json.loads((RUNS / relative).read_text(encoding="utf-8-sig"))
    old = read("final-pilot/archived_test_reassessment.json")
    new = {r["method"]: r for r in read("final-gpu/test_leaderboard.json")}
    if any(old[m]["images"] != 3669 for m in ("baseline", "pso")) or any(new[m]["seeds"] != 3 for m in FINALISTS):
        raise ValueError("Unexpected baseline population or number of refit seeds")
    return {"Fixed": old["baseline"], "PSO": old["pso"], **{m: new[m] for m in FINALISTS}}


def phase_tables(values):
    """All differences are computed on the original fractions before rounding."""
    baseline = values["Fixed"]["pixel_accuracy"]
    tables = []
    for models in [("Fixed", "PSO"), FINALISTS]:
        scores = [values[m] for m in models]
        gains = [100 * (x["pixel_accuracy"] - baseline) for x in scores]
        rows = [["Metric", *models]]
        for label, metric in zip(LABELS, SCORES):
            rows.append([label, *(f"{x[metric]:.2%}" for x in scores)])
        rows.append(["Acc. gain (pp)", *("Ref." if not x else f"{x:+.2f}" for x in gains)])
        rows.append(["Relative gain", *("Ref." if not x else f"{x/baseline:+.2f}%" for x in gains)])
        tables.append(rows)
    return tables


def summary(values):
    fa, base, pso = (values[m] for m in ("FA", "Fixed", "PSO"))
    acc, dice, iou = (100 * (fa[k] - base[k]) for k in SCORES)
    dp = 100 * (fa["pixel_accuracy"] - pso["pixel_accuracy"])
    return (f"Firefly raised pixel accuracy from {base['pixel_accuracy']:.2%} to {fa['pixel_accuracy']:.2%}, "
            f"a gain of {acc:.2f} percentage points ({acc / base['pixel_accuracy']:.2f}% relative). "
            f"Dice rose by {dice:.2f} points and IoU by {iou:.2f}. Against the stronger Phase 1 PSO model, "
            f"the accuracy gain was {dp:.2f} points.")


def _element(parent, name, **attrs):
    element = OxmlElement("w:" + name)
    for k, v in attrs.items():
        element.set(qn("w:" + k), str(v))
    parent.append(element)
    return element


def _layout(table, widths, padding=0):
    table.autofit = False
    for column, w in zip(table.columns, widths):
        column.width = Pt(w)
        for cell in column.cells:
            cell.width = Pt(w)
    props = table._tbl.tblPr
    edge = _element(props, "tblBorders")
    for direction in ("top", "bottom", "left", "right", "insideH", "insideV"):
        _element(edge, direction, val="nil")
    margins = _element(props, "tblCellMar")
    for side in ("left", "right", "top", "bottom"):
        _element(margins, side, type="dxa", w=padding if side in ("left", "right") else 0)


def _text(paragraph, text, size, height, font, bold=False, color="151B21", right=False):
    f = paragraph.paragraph_format
    f.line_spacing = Pt(height)
    f.space_before = f.space_after = Pt(0)
    f.keep_together = f.keep_with_next = False
    paragraph.alignment = Align.RIGHT if right else Align.LEFT
    span = paragraph.add_run(text)
    span.font.size = Pt(size)
    span.bold = bold
    span.font.name = font
    span.font.color.rgb = RGBColor.from_string(color)


def paired_tables(doc, values, paper=False):
    """Keep two independently editable Word tables on the same line."""
    width, gap = (240, 24) if paper else (238, 16)
    font = "Times New Roman" if paper else "Calibri"
    wrapper = doc.add_table(rows=1, cols=3)
    _layout(wrapper, [width, gap, width])
    _element(wrapper.rows[0]._tr.get_or_add_trPr(), "cantSplit")
    for j, records in enumerate(phase_tables(values)):
        cell = wrapper.cell(0, 2*j)
        title = ("Phase 1", "Final phase")[j]
        detail = ("8 epochs, seed 42", "24 epochs, mean of seeds 501–503")[j]
        if paper:
            title = f"Table A{j+1}. {title}"
        color = ("164561", "0A655C")[j] if not paper else "101010"
        _text(cell.paragraphs[0], title, 10 if paper else 11.5, 14 if paper else 16, font, True, color)
        _text(cell.add_paragraph(), detail, 9 if paper else 9.5, 15, font, color="354E5D")
        tab = cell.add_table(rows=len(records), cols=len(records[0]))
        w = (width - 82) / (len(records[0]) - 1)
        _layout(tab, [82] + [w]*(len(records[0])-1), 58)
        for i, record in enumerate(records):
            for col, text in enumerate(record):
                box = tab.cell(i, col)
                props = box._tc.get_or_add_tcPr()
                if paper:
                    edge = _element(props, "tcBorders")
                    if not i:
                        _element(edge, "top", val="single", sz=7, color="202020")
                    if i in (0, 3, 5):
                        _element(edge, "bottom", val="single", sz=6 if i==5 else 3, color="202020")
                else:
                    bg = (("DDEAF4", "D8EEE9")[j] if not i else ("F1F5F8" if i%2 else "FAFBFC"))
                    _element(props, "shd", fill=bg)
                main = i == 0 or i == 1
                _text(box.paragraphs[0], text, 8.55 if paper else 9.45, 14 if paper else 17,
                      font, main, color if main else "192631", right=col>0)
        cell.paragraphs[-1].paragraph_format.line_spacing = Pt(1)
        cell.paragraphs[-1].paragraph_format.space_after = Pt(0)


def add_transition(report):
    values = results()
    report.heading("From Phase 2 to the final models", page=True)
    for lead, explanation in STEPS:
        p = report.doc.add_paragraph()
        p.add_run(lead + " ").bold = True
        p.add_run(explanation)
    paired_tables(report.doc, values)
    note = report.doc.add_paragraph()
    note.paragraph_format.space_before = Pt(4)
    n = note.add_run("Both tables use the Phase 1 fixed U-Net as the reference. Acc. gain is the difference in percentage points (pp). Relative gain divides that difference by the original accuracy. Calculations use unrounded scores.")
    n.font.size = Pt(9.5)
    report.figure(PLOT, "Figure 2. Test scores for the fixed U-Net and Firefly (left) and accuracy gains for all three finalists against each Phase 1 model (right). The dashed line marks the ten-point target.", width=6.82)
    report.p(summary(values))
    p = report.doc.add_paragraph()
    p.add_run("Next experiment. ").bold = True
    p.add_run(NEXT)

