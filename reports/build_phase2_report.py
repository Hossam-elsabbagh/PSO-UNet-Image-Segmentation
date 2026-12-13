"""Generate the Phase 2 report from verified experimental outputs."""
import csv
import json
from pathlib import Path

from reports._export_pdf import ReportDoc, parse_markdown

REPORTS = Path(__file__).resolve().parent
ROOT = REPORTS.parent
RESULTS = ROOT / "results/phase2"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def table(headings, rows):
    return "\n".join(
        "| " + " | ".join(map(str, line)) + " |"
        for line in [headings, ["---"] * len(headings), *rows]
    )


def main():
    comparison = read_csv(ROOT / "results/results.csv")
    baseline, pso = [r for r in comparison if r["split"] == "test"]
    search = read_csv(RESULTS / "search_summary.csv")
    runs = read_csv(RESULTS / "search_runs.csv")
    refits = read_csv(RESULTS / "study_refits.csv")
    groups = read_csv(RESULTS / "foreground_groups.csv")
    examples = read_csv(RESULTS / "failure_examples.csv")
    summaries = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    params = json.loads((ROOT / "results/best_pso_parameters.json").read_text(encoding="utf-8"))
    arm = summaries["selected_study_arm"]
    d, j = (float(pso[k]) - float(baseline[k]) for k in ("dice", "iou"))
    train_baseline = float(baseline["training_seconds"])
    train_pso = float(pso["training_seconds"])
    full_search = float(pso["search_seconds"])
    refit_seconds = sum(float(r["seconds"]) for r in refits)
    original_seconds = train_baseline + train_pso + full_search
    refit_delta = sum(float(r["dice"]) * (1 if r["model"] == "pso" else -1)
                      for r in refits) / 3
    refit_changes = [float(refits[i + 1]["dice"]) - float(refits[i]["dice"])
                     for i in range(0, len(refits), 2)]
    biggest = examples[0]
    main_error = ("extra foreground" if int(biggest["pso_fp"]) > int(biggest["pso_fn"])
                  else "missed foreground")
    case_note = (f"The largest regression was {biggest['id']}. Its Dice fell by "
                 f"{-100 * float(biggest['dice_delta']):.1f} points. The PSO mask's dominant "
                 f"error was {main_error}, with {biggest['pso_fp']} false positives and "
                 f"{biggest['pso_fn']} false negatives among valid pixels.")
    best = max(runs, key=lambda r: float(r["best_dice"]))
    candidate_rows = read_csv(RESULTS / "candidates.csv")
    stationary = sum(len({(r["learning_rate"], r["dropout"], r["weight_decay"])
                          for r in candidate_rows if r["arm"] == run["arm"] and r["seed"] == run["seed"]}) < 8
                     for run in runs)
    f = lambda value: f"{float(value):.4f}"
    sections = [
        ("Executive summary", f"On {summaries['images']:,} official test images, the fixed baseline scored {f(baseline['dice'])} Dice and {f(baseline['iou'])} IoU. The PSO-selected model scored {f(pso['dice'])} Dice and {f(pso['iou'])} IoU. Phase 2 adds 72 real PSO candidate trainings, six matched validation refits, and paired analysis of both original full-model checkpoints."),
        ("Problem description and objectives", "Predict pet foreground from an RGB photograph. The research question is whether a limited Particle Swarm Optimization (PSO) search improves a Compact U-Net compared with a fixed AdamW recipe, and what that gain costs."),
        ("NIC algorithm and mathematical formulation", "Each particle has three coordinates: log10(learning rate), dropout and log10(weight decay). Coordinates start uniformly within bounds and velocity starts at zero. With independently sampled uniform vectors r1 and r2, the update is v(t+1) = w v(t) + c1 r1 (p - x(t)) + c2 r2 (g - x(t)), followed by x(t+1) = clip(x(t) + v(t+1)). Velocity is reset on clipped coordinates. Personal best p and global best g minimize 1 minus validation Dice. Every particle is evaluated once per round. The fixed round limit terminates the search."),
        ("AI model architecture", "The full Compact U-Net uses four encoder stages (16, 32, 64, 128 channels), a 256-channel bottleneck, skip connections, and a symmetric decoder producing one logit per pixel. It has 1,962,625 trainable parameters. Optimization uses AdamW and equal weights on masked binary cross-entropy and soft Dice loss."),
        ("NIC and AI integration", "Every candidate starts with fresh weights and the same training randomness within its seed. Its best validation Dice becomes the swarm objective. The winning settings are used to train a fresh model and checkpoint selection uses validation Dice. The held-out labels are accessed only after training decisions are fixed."),
        ("Dataset and preprocessing", "Oxford-IIIT Pet contains cat and dog photos from 37 breeds. Fixed seed 42 yields 2,944 training and 736 validation images from the official development split. All 3,669 official test IDs are disjoint. RGB uses bilinear resize and [0, 1] scaling. Trimaps use nearest-neighbor resize. Label 1 means pet, label 2 means background, and label 3 is excluded. Only training uses synchronized random flips."),
        ("Experimental methodology", "The main comparison uses the two original full-resolution checkpoints and their verified hashes. Each used 128 by 128 inputs and eight epochs. Phase 2 reproduced their held-out scores from inference. For CPU affordability, the separate sensitivity study uses 256 training and 128 validation images sampled from the fixed development splits, 64 by 64 inputs, narrower channels (8/16/32/64/128), two epochs per candidate, and seeds 42, 137 and 271. The winning study arm is selected by mean best validation Dice, then its per-seed winners and fixed defaults are refit for four epochs on the same study data. Those refits are exploratory validation results."),
        ("Hyperparameter configurations", f"The full run used 3 particles, 2 rounds, inertia 0.7, and cognitive and social weights of 1.5. Bounds were [0.0001, 0.003] for learning rate, [0, 0.3] for dropout, and [0.000001, 0.001] for weight decay. Its chosen LR was {params['learning_rate']:.8f}, dropout {params['dropout']:.6f}, and decay {params['weight_decay']:.8f}. The study uses the same bounds and acceleration weights with eight evaluations per arm per seed. Wide uses 4 x 2 with inertia 0.7, deep uses 2 x 4 with inertia 0.7, and low_inertia uses 2 x 4 with inertia 0.35."),
        ("Evaluation metrics", "Dice = 2TP / (2TP + FP + FN) and IoU = TP / (TP + FP + FN). Both quantify foreground overlap, with a probability threshold of 0.5 and equal weighting per valid image. Empty foreground on both sides scores one. Pixel FP and FN distinguish excess coverage and missed foreground. Fitness is 1 minus validation Dice. Best-so-far fitness shows convergence, sample SD summarizes seed variability, and wall time captures CPU cost."),
        ("Baseline versus NIC comparison", table(
            ["Model", "Split", "Dice", "IoU", "Train (s)", "Search (s)"],
            [[r["model"], r["split"], f(r["dice"]), f(r["iou"]),
              f"{float(r['training_seconds']):.1f}", f"{float(r['search_seconds']):.1f}" if r["search_seconds"] else "0"]
             for r in comparison]
        ) + f"\n\nTest Dice changed by {d*100:+.2f} percentage points ({d/float(baseline['dice']):+.2%} relative). IoU changed by {j*100:+.2f} points ({j/float(baseline['iou']):+.2%} relative)."),
        ("Experimental results", table(
            ["Study arm", "Mean best Dice", "SD across seeds", "Mean search (s)"],
            [[r["arm"], f(r["mean_best_dice"]), f(r["sd_best_dice"]), f"{float(r['mean_seconds']):.1f}"]
             for r in search]
        ) + f"\n\nThe mean winner was {arm}. The highest individual candidate score was {f(best['best_dice'])} in {best['arm']} at seed {best['seed']}. Refit mean paired validation Dice change was {refit_delta*100:+.2f} points. PSO improved {sum(delta > 0 for delta in refit_changes)} of three refits.\n\n" + table(
            ["Seed", "Model", "Dice", "IoU", "Training (s)"],
            [[r["seed"], r["model"], f(r["dice"]), f(r["iou"]), f"{float(r['seconds']):.1f}"] for r in refits]
        )),
        ("Graphs and tables", "![Figure 1. Best validation Dice at equal search budget. Bars show sample SD.](../results/phase2/search_study.png)\n\n![Figure 2. Paired test differences and the mean comparison.](../results/phase2/test_comparison.png)\n\n![Figure 3. Original full-budget PSO convergence.](../figures/training_curves/pso_convergence.png)\n\n![Figure 4. Original baseline loss curves.](../figures/training_curves/baseline_loss.png)\n\n![Figure 5. Original PSO-selected model loss curves.](../figures/training_curves/pso_final_loss.png)"),
        ("Results discussion", f"The full comparison met the objective for the evaluated model pair. Search plus final PSO training cost {(full_search+train_pso)/60:.1f} minutes versus {train_baseline/60:.1f} minutes for the baseline ({(full_search+train_pso)/train_baseline:.2f}x). Original training and search totaled {original_seconds:.1f} s. The additional searches took {summaries['study_seconds']:.1f} s and refits took {refit_seconds:.1f} s. A wider initial swarm samples more distinct positions early. Deeper swarms spend more of the budget following remembered positions. {stationary} of nine study searches repeated at least one position, reducing effective exploration. The full search reached its best by evaluation 2 and matched it at evaluation 5. Such plateaus and repeated positions are consistent with stagnation, though the data cannot establish a local or global optimum."),
        ("Error analysis", f"PSO improved {summaries['improved']:,} images, regressed on {summaries['regressed']:,}, and tied on {summaries['tied']:,}. The 5th, 50th and 95th percentiles of paired Dice change were {', '.join(f'{x:+.3f}' for x in summaries['dice_delta_quantiles_05_50_95'])}. Baseline validation Dice peaked at epoch 7 (0.8017) then dropped to 0.7885 while train Dice rose to 0.8027. This is a warning against blindly choosing the last epoch. The foreground bins below quantify imbalance and show how progress varies with pet area. FP and FN count only valid pixels.\n\n" + table(
            ["Foreground fraction", "Images", "Baseline Dice", "PSO Dice", "PSO FP", "PSO FN"],
            [[f"{float(r['foreground_fraction_min']):.2f}-{min(1,float(r['foreground_fraction_max_exclusive'])):.2f}",
              r["images"], f(r["mean_baseline_dice"]), f(r["mean_pso_dice"]),
              f"{float(r['mean_pso_fp']):.0f}", f"{float(r['mean_pso_fn']):.0f}"] for r in groups]
        ) + "\n\n" + table(["Image", "Selection", "Baseline / PSO Dice", "PSO FP / FN"],
            [[r["id"], r["group"], f"{f(r['baseline_dice'])} / {f(r['pso_dice'])}", f"{r['pso_fp']} / {r['pso_fn']}"]
             for r in examples]
        ) + f"\n\n{case_note}\n\n![Figure 6. Largest regressions and weakest PSO cases. Photos from Oxford-IIIT Pet, CC BY-SA 4.0.](../results/phase2/failure_examples.png)"),
        ("Limitations", "The full comparison represents one training seed. The three-seed study uses proxy models and one fixed small subset, so its ranking need not transfer to full resolution or new splits. Population and rounds move together between wide and deep. The deep versus low inertia comparison isolates inertia. Post hoc test error inspection cannot supply revised hyperparameters. A matched-budget random search would be needed to attribute improvement to swarm dynamics rather than hyperparameter search generally."),
        ("Conclusion and future work", "The measured PSO checkpoint had better average overlap but regressed on some images and required more computation. A confirmatory follow-up should compare matched-budget random search and PSO on multiple development splits and seeds, then reserve untouched data for confirmation."),
        ("References", "Kennedy and Eberhart (1995), [Particle swarm optimization](https://doi.org/10.1109/ICNN.1995.488968). Ronneberger, Fischer and Brox (2015), [U-Net](https://arxiv.org/abs/1505.04597). Parkhi et al. (2012), Cats and Dogs, IEEE CVPR, [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)."),
        ("Reproducibility instructions", "Install requirements in Python 3.11. Run python -m scripts.prepare_dataset (or use --mirror huggingface). Run python run_phase2.py --no-download to repeat paired inference and resume completed search and refit stages. Use --retrain to recreate the full-model protocol in results/phase2/retrained. Run python -m pytest -q for tests and python -m reports.build_phase2_report for this report. CSV and JSON evidence is in results and results/phase2. Two original checkpoints and six study checkpoints are included."),
    ]
    source = "# Particle Swarm Optimization for U-Net Pet Segmentation\n\nDSAI 403 | Project 08 | Phase 2 - Optimization and Experimental Evaluation\n"
    for i, (title, body) in enumerate(sections, 1):
        source += f"\n## {i}. {title}\n\n{body}\n"
    (REPORTS / "Phase_2_Report.md").write_text(source, encoding="utf-8")
    pdf = ReportDoc(REPORTS / "Phase_2_Report.pdf", phase_label="Phase 2")
    pdf.build(parse_markdown(source, phase1_diagrams=False, max_image_height=590))


if __name__ == "__main__":
    main()
