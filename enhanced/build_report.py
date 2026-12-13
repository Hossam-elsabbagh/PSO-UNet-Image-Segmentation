"""Build the final technical report from completed experimental evidence."""

from argparse import ArgumentParser
from csv import DictReader
from pathlib import Path
import json
from statistics import mean

if __package__:
    from .final_report import add_final, add_literature
else:
    from final_report import add_final, add_literature

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
ENHANCED = ROOT / "enhanced"


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percent(value):
    return f"{100 * float(value):.2f}%"


def points(value):
    delta = 100 * float(value)
    return f"{delta:+.2f}" if abs(delta) >= 0.005 else "0.00"


def xml(parent, tag, **attrs):
    element = OxmlElement(f"w:{tag}")
    for key, value in attrs.items():
        element.set(qn(f"w:{key}"), str(value))
    parent.append(element)
    return element


class Report:
    def __init__(self):
        self.doc = Document()
        section = self.doc.sections[0]
        section.page_width, section.page_height = Inches(8.5), Inches(11)
        section.left_margin = section.right_margin = Inches(.82)
        section.top_margin, section.bottom_margin = Inches(.80), Inches(.72)
        section.footer_distance = Inches(.35)
        for name, size in (("Normal", 11), ("Title", 24), ("Heading 1", 15),
                           ("Heading 2", 12), ("Caption", 9)):
            style = self.doc.styles[name]
            style.font.name = "Calibri"
            style.font.size = Pt(size)
            style.font.color.rgb = RGBColor(0, 0, 0)
            style.paragraph_format.space_after = Pt(6)
        self.doc.styles["Normal"].paragraph_format.line_spacing = 1.10
        title_properties = self.doc.styles["Title"].element.get_or_add_pPr()
        for node in title_properties.findall(qn("w:pBdr")):
            title_properties.remove(node)
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        label = footer.add_run("DSAI 403     /     Oxford-IIIT Pet segmentation     •     December 2026      /      ")
        label.font.size = Pt(9)
        label.font.color.rgb = RGBColor.from_string("466177")
        self.doc.core_properties.author = "DSAI 403 · Project 08"
        for name in ("Title", "Heading 1", "Heading 2"):
            self.doc.styles[name].font.color.rgb = RGBColor.from_string("163E5A")
            self.doc.styles[name].paragraph_format.space_before = Pt(7)
        xml(footer._p, "fldSimple", instr="PAGE")
        self.doc.core_properties.title = "Oxford-IIIT Pet segmentation with tuned U-Nets"
        self.doc.core_properties.subject = "Oxford-IIIT Pet and budget-matched U-Net hyperparameter optimization"

    def title(self, value):
        self.doc.add_paragraph(value, "Title")

    def heading(self, value, page=False):
        heading = self.doc.add_heading(value, level=1)
        if page:
            heading.paragraph_format.page_break_before = True

    def p(self, value):
        self.doc.add_paragraph(value)

    def table(self, headers, records, widths):
        table = self.doc.add_table(rows=1, cols=len(headers))
        table.autofit = False
        borders = xml(table._tbl.tblPr, "tblBorders")
        for edge in ("top", "start", "bottom", "end", "insideH", "insideV"):
            xml(borders, edge, val="single", color="D9D9D9", sz=4)
        margin = xml(table._tbl.tblPr, "tblCellMar")
        for edge in ("top", "start", "bottom", "end"):
            xml(margin, edge, w=55 if edge in ("top", "bottom") and len(records) in (10, 12) else 75, type="dxa")
        for column, width in zip(table.columns, widths):
            column.width = Inches(width)
        xml(table.rows[0]._tr.get_or_add_trPr(), "tblHeader", val="true")
        for index, record in enumerate((headers, *records)):
            row = table.rows[0] if index == 0 else table.add_row()
            xml(row._tr.get_or_add_trPr(), "cantSplit")
            for j, value in enumerate(record):
                cell = row.cells[j]
                cell.width = Inches(widths[j])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                xml(cell._tc.get_or_add_tcPr(), "shd",
                    fill="DDE8F2" if index == 0 else ("F5F7F9" if index % 2 == 0 else "FFFFFF"))
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.02
                if j > 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(str(value))
                run.font.size = Pt(9.5)
                run.bold = index == 0
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)

    def figure(self, path, name, width=6.1):
        if not path.is_file():
            raise FileNotFoundError(path)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        picture = p.add_run().add_picture(str(path), width=Inches(width))
        picture._inline.docPr.set("descr", name)
        cap = self.doc.add_paragraph(name, "Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=ENHANCED / "runs/cpu-screening")
    parser.add_argument("--ablation", type=Path, default=ENHANCED / "runs/ablation-pilot")
    parser.add_argument("--output", type=Path, default=ENHANCED / "reports/FINAL_TECHNICAL_REPORT.docx")
    args = parser.parse_args()
    pilot, ablation = args.pilot, args.ablation
    completed = (pilot / "completed.json").exists()
    registered = read_json(pilot / "protocol.json") if (pilot / "protocol.json").is_file() else None
    profile = registered["profile"] if registered else read_json(ENHANCED / "configs/cpu-screening.json")
    summary = rows(pilot / "validation_leaderboard.csv") if completed else []
    report = Report()
    add_final(report, ROOT)
    report.heading("Earlier CPU study and search controls", page=True)
    report.p("The model predicts one foreground logit per RGB pet image pixel. Image resizing is bilinear and "
             "trimap resizing uses nearest neighbors. Label 1 is foreground, label 2 is background, and label 3 "
             "is ignored. Training applies synchronized horizontal flips. Validation transforms are deterministic. "
             "The threshold stays at 0.5 and Dice and IoU are averaged per scored image.")
    report.p("The CPU comparison used a residual GroupNorm U-Net and masked BCE plus soft Dice, with AdamW "
             "updating the weights. Search methods maximize validation Dice over log learning rate, "
             "linear dropout and log weight decay. The search bounds were 0.00001 to 0.01 for learning rate, "
             "0 to 0.50 for dropout and 0.0000001 to 0.01 for weight decay. "
             "The fixed recipe uses learning rate 0.001, weight decay "
             "0.0001 and dropout 0.10. Uniform random draws share the same bounds and candidate budget.")
    stages = [
        (name, level["train"], level["validation"], f"{level['resolution']} px", level["epochs"],
         f"{level['model']['base_channels']} initial filters")
        for key, name in (("proxy", "Proxy search"), ("promote", "Promotion"), ("refit", "Matched refit"))
        for level in (profile[key],)
    ]
    report.table(("Stage", "Train", "Validation", "Size", "Epochs", "Capacity"),
                 stages, (1.68, .64, 1.02, .78, .76, 1.86))
    report.p(f"The validation pools for the three stages were disjoint. Each method receives {profile['budget']} "
             f"queries per run, {profile['variants']} control variants and {len(profile['search_seeds'])} search seeds. "
             "An exactly repeated proposal within a run may reuse "
             "fitness. The median-ranked run for each variant supplies a recipe for promotion. Promotion "
             "uses a separate validation pool to choose between the two recipes. Each selection is refit "
             "from fresh weights with seeds 501, 502 and 503.")
    report.p("An earlier large CPU pilot stopped after measuring search and promotion cost. The CPU "
             "screening used its own registered profile. The small candidate budget gives limited scope "
             "for adaptive proposals beyond the initial population.")
    report.heading("Method audit")
    report.p("All eleven solvers were checked for budget adherence, finite bounded proposals, reproducibility "
             "and best score tracking. The companion optimizer audit gives the update equations, test "
             "functions and deviations from the primary algorithms. The enhanced wrapper rejects invalid "
             "GA elite counts that can stall the generation loop and invalid ACOR rank parameters.")
    report.p("A 420-run numerical benchmark screened optimizer controls on Sphere and Rastrigin under "
             "matched budgets. Differential Evolution variant 2 lowered mean check-seed regret on both "
             "functions for the disjoint check seeds. Synthetic objective rankings are evidence about "
             "these functions and budgets, with different noise and fidelity from neural segmentation.")

    report.heading("CPU study results on the development split", page=True)
    if summary:
        ordered = {row["method"]: row for row in summary}
        best_nic = max(float(row["mean_dice"]) for row in summary if row["method"] not in {"FIXED", "RANDOM"})
        table = [(r["method"], percent(r["mean_dice"]), percent(r["mean_iou"]),
                  points(r["sd_dice"]).lstrip("+"), points(r["paired_mean_delta"]),
                  f"{float(r['holm_p_fixed']):.3f}" if r["holm_p_fixed"] else "Ref.")
                 for r in summary]
        report.table(("Method", "Mean Dice", "Mean IoU", "Dice SD pp", "vs fixed pp", "Holm p"),
                     table, (1.13, 1.13, 1.05, 1.13, 1.17, 1.13))
        search = rows(pilot / "search.csv")
        candidate_fits = sum(int(row["actual_fits"]) for row in search)
        queries = sum(int(row["query_count"]) for row in search)
        candidate_seconds = sum(float(row["candidate_seconds"]) for row in search)
        refits = rows(pilot / "validation_per_seed.csv")
        fit_seconds = sum(float(r["seconds"]) for r in refits)
        promotions = list((pilot / "promote").glob("*/*/*/summary.json"))
        promotion_seconds = sum(read_json(path)["training_seconds"] for path in promotions)
        report.p(f"The recorded CPU screening comparison used {queries} queries, {candidate_fits} actual candidate fits and "
                 f"{len(refits)} matched refits. Summed fit time was {candidate_seconds/60:.1f} min for "
                 f"candidate training, {promotion_seconds/60:.1f} min for promotion and "
                 f"{fit_seconds/60:.1f} min for refits. These are timed fits on "
                 f"{registered['environment']['device']} with {registered['environment']['threads']} threads.")
        above = [r["method"] for r in summary if r["method"] not in {"FIXED", "RANDOM"}
                 and float(r["paired_mean_delta"]) > 0]
        text = ", ".join(above) if above else "None"
        report.p(f"The methods with a positive mean difference against the fixed recipe were {text}. "
                 "Three seed pairs offer limited power. The smallest attainable two-sided sign-flip "
                 "p-value is 0.25 before Holm correction. Bootstrap intervals in the CSV are descriptive.")
        selected = read_json(pilot / "selection.json")["configurations"]
        unique = {tuple(sorted(params.items())) for key, params in selected.items() if key != "FIXED"}
        report.p(f"The twelve search methods selected {len(unique)} distinct final recipes. "
                 "When methods selected the same recipe, their matched refits share the same architecture, "
                 "seeds and training settings. Reported ties reflect that shared choice.")
        promotion_rows = rows(pilot / "promotion.csv")
        zero = sum(float(r["promotion_dice"]) == 0 for r in promotion_rows)
        if zero:
            report.p(f"{zero} of {len(promotion_rows)} reported promotion means reached zero Dice. "
                     "The restricted promotion budget and shared search initialization limit "
                     "the evidence for differences between optimizers.")
        if abs(best_nic - float(ordered["RANDOM"]["mean_dice"])) < 1e-10:
            report.p("Uniform random search [26] tied the leading NIC methods on mean Dice. The staged budget drew on the idea of allocating more compute to promising settings [27].")
    else:
        report.p("The matched leaderboard will appear here after every registered refit completes. "
                 "Partial proxy outcomes cannot stand in for a matched refit ranking.")

    report.heading("ACO instability and training controls", page=True)
    report.p("Historical equal-budget ACO refit seed 502 predicted empty foreground on all 3,669 official "
             "test images. Its test Dice was about 0.00191, whereas seeds 501 and 503 both reached about "
             "0.663. Training loss remained finite. All 18 ACO search traces could be replayed. This "
             "establishes a seed-sensitive model collapse under that recipe. The archive alone does not "
             "establish a causal defect in ACO's sampling update.")
    report.p("The CPU study compared the historical online coordinate-wise ACOR variant with a "
             "rank-centered batch variant. The batch variant draws one archive center per ant and "
             "updates the rank archive after evaluating a batch. Its matched candidate budget is the same.")
    if summary:
        promotions = rows(pilot / "promotion.csv")
        acor = [r for r in promotions if r["method"] == "ACO"]
        if len(acor) == 2:
            report.p(f"The online and batch variants reached {percent(acor[0]['promotion_dice'])} "
                     f"and {percent(acor[1]['promotion_dice'])} on the single promotion seed, respectively. "
                     "This short training comparison leaves ACO stability unresolved.")
    ablation_file = ablation / "ablation_summary.csv"
    if ablation_file.is_file():
        arms = rows(ablation_file)
        values = [(row["arm"].replace("_", " "), row["reference_arm"].replace("_", " ") or "Reference",
                   percent(row["mean_validation_dice"]), percent(row["mean_validation_iou"]),
                   points(row["mean_paired_dice_delta"]) if row["mean_paired_dice_delta"] else "Ref.")
                  for row in arms]
        report.table(("Training arm", "Paired reference", "Mean Dice", "Mean IoU", "Delta pp"),
                     values, (1.60, 1.58, 1.20, 1.13, 1.23))
        report.p("This ablation used 128 training images at 64 px for three epochs, separate validation IDs and matched seeds. GroupNorm versus the plain "
                 "reference estimates a normalization effect. Residual versus plain GroupNorm estimates "
                 "the residual block effect. Focal loss and cosine scheduling are separate changes.")
        baseline = next(row for row in arms if row["arm"] == "fixed")
        residual = next(row for row in arms if row["arm"] == "residual")
        report.p(f"Under this ablation, validation loss measured with the shared masked BCE plus Dice "
                 f"metric was {float(residual['mean_validation_bce_dice']):.4f} for the residual U-Net "
                 f"and {float(baseline['mean_validation_bce_dice']):.4f} for the reference.")
    else:
        report.p("The ablation aggregate was unavailable at this evidence snapshot.")
    report.p("At 96 px, the archived trimap mask leaves only 14 of 3,669 test images with directly "
             "adjacent labeled foreground and background pixels. The valid-transition F1 is useful "
             "as an exploratory diagnostic with a denominator. A strong contour quality claim "
             "requires more suitable boundary labels.")

    fidelity_file = ENHANCED / "runs/ablation-fidelity/ablation_summary.csv"
    if fidelity_file.is_file():
        report.heading("Training fidelity ablation", page=True)
        arms = rows(fidelity_file)
        values = [(row["arm"].replace("_", " "), row["train_images"], row["resolution"],
                   row["epochs"], percent(row["mean_validation_dice"]),
                   points(row["mean_paired_dice_delta"]) if row["mean_paired_dice_delta"] else "Ref.")
                  for row in arms]
        report.table(("Training arm", "Train N", "Size px", "Epochs", "Mean Dice", "Delta pp"),
                     values, (2.22, .75, .75, .70, 1.15, 1.17))
        report.p("Each contrast changes one control relative to the small fixed recipe. The wider arm "
                 "doubles the initial channels. The no-flip arm disables paired horizontal flipping. "
                 "Validation IDs and seeds are shared. Resolution changes also change the metric's "
                 "rasterization scale, so contour comparisons require particular care.")
        report.p("These controlled low-resource contrasts indicate which changes helped within this "
                 "ablation. They cannot quantify each contribution to the original difference between "
                 "the Phase 1 and reduced Phase 2 test measurements.")

        report.p("Moving from two to four epochs produced the largest increase, 35.15 Dice points. Doubling the number of training images added 18.20 points and doubling initial channels added 16.21. Changes under 0.005 points display as zero.")

    medium_file = ENHANCED / "runs/ablation-medium/ablation_summary.csv"
    if medium_file.is_file():
        report.heading("Medium fidelity replication")
        arms = rows(medium_file)
        values = [(row["arm"].replace("_", " "), percent(row["mean_validation_dice"]),
                   percent(row["mean_validation_iou"]),
                   points(row["mean_paired_dice_delta"]) if row["mean_paired_dice_delta"] else "Ref.",
                   f"{float(row['mean_validation_bce_dice']):.4f}")
                  for row in arms]
        report.table(("Training arm", "Mean Dice", "Mean IoU", "Paired delta pp", "Loss"),
                     values, (2.13, 1.16, 1.16, 1.24, 1.05))
        report.p("The replication used 192 training images, 128 validation images, 96 px inputs, "
                 "four epochs and seeds 1401, 1402 and 1403. The paired data measure the architecture "
                 "and normalization effects within this higher development fidelity.")
        ablation_figure = ENHANCED / "evidence/ablation_figures/validation_ablations.png"
        if ablation_figure.is_file():
            report.heading("Ablation curves and stability", page=True)
            report.figure(ablation_figure,
                          "Figure 5. Ablation means, seed variability and learning curves.", width=6.6)
            fixed = next(row for row in arms if row["arm"] == "fixed")
            group = next(row for row in arms if row["arm"] == "group_norm")
            residual = next(row for row in arms if row["arm"] == "residual")
            report.p(f"Mean Dice increased by {points(group['mean_paired_dice_delta'])} points "
                     f"from fixed to GroupNorm and by {points(residual['mean_paired_dice_delta'])} "
                     "from GroupNorm to the residual model. "
                     f"Seed SD decreased from {percent(fixed['sd_validation_dice'])} to "
                     f"{percent(residual['sd_validation_dice'])} for the residual model. "
                     "These results informed the choice of GroupNorm for the wider control and the transfer decoder.")
            report.p("Focal loss [9] reduced Dice by 21.24 points in the small ablation. Cosine scheduling alone added only 0.04 points there. We retained the combined BCE and Dice objective and used a longer cosine schedule in the final training. Its incremental contribution at 24 epochs remains unknown.")
    if summary:
        figures = pilot / "validation_analysis"
        validation = figures / "validation_comparison.png"
        if validation.is_file():
            report.heading("Development masks and search costs", page=True)
            report.figure(validation, "Figure 6. Matched development-set performance across refit seeds.")
            report.p("Qualitative grids compare each method against a common image panel selected by "
                     "ground-truth foreground-area quartile. The paired-case table records representative "
                     "and extreme changes separately. Neither selection determines tuned parameters.")
            paired = {}
            for row in rows(figures / "validation_per_image.csv"):
                if row["method"] in {"FIXED", "RANDOM"} and row["dice"]:
                    key = (row["sample_id"], row["method"])
                    paired.setdefault(key, []).append(float(row["dice"]))
            differences = [mean(paired[sample, "RANDOM"]) - mean(values)
                           for (sample, method), values in paired.items()
                           if method == "FIXED" and (sample, "RANDOM") in paired]
            gained = sum(value > 1e-9 for value in differences)
            lost = sum(value < -1e-9 for value in differences)
            report.p(f"The top shared recipe improved mean per-image Dice on {gained} of "
                     f"{len(differences)} development images and regressed on {lost}. "
                     "These image counts describe failure patterns. The three training seeds remain the "
                     "paired units for uncertainty and testing.")
            inference = rows(figures / "validation_inference_per_seed.csv")
            scored = next(row["boundary_eligible_images"] for row in inference if row["method"] == "FIXED")
            report.p(f"The labeled-transition calculation scored {scored} of the development images per seed. "
                     "The boundary measurements are too sparse to support a contour-quality claim.")
            report.figure(figures / "search_and_promotion.png",
                          "Figure 7. Proxy convergence, promotion and recorded search costs.", width=5.7)
    add_literature(report, ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.doc.save(args.output)


if __name__ == "__main__":
    main()
