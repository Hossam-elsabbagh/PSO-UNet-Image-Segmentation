"""Evidence tables and annotated sources for the DSAI 403 submission."""
import csv
import json
from statistics import mean, stdev

if __package__:
    from .phase_comparison import add_transition
else:
    from phase_comparison import add_transition

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Pt, RGBColor

ORDER = ("FA", "ABC", "BA", "WIDE_UNET", "FIXED")
NAME = dict(zip(ORDER, ("Firefly (FA)", "Artificial Bee Colony (ABC)", "Bat (BA)", "Wide U-Net", "Fixed U-Net")))
METRICS = ("pixel_accuracy", "dice", "iou")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_table(path, header, data):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(header)
        w.writerows(data)


def sub(report, title):
    report.doc.add_heading(title, 2)


def metric_row(row):
    return tuple(f"{row[k]:.2%}" for k in METRICS)


def prose_table(report, header, data, widths, columns):
    report.table(header, data, widths)
    for row in report.doc.tables[-1].rows:
        for i in columns:
            row.cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_final(r, root):
    e = root / "enhanced"
    rep = e / "reports"
    gpu = e / "runs/final-gpu"
    archived = read(e / "runs/final-pilot/archived_test_reassessment.json")
    by = {x["method"]: x for x in read(gpu / "test_leaderboard.json")}
    logs = {(k, s): read(gpu / k / str(s) / "summary.json") for k in ORDER for s in (501, 502, 503)}
    per = rows(rep / "final_per_seed.csv")
    if len(logs) != len(per) or sum(len(t["history"]) for t in logs.values()) != 312:
        raise ValueError("The report requires 15 complete training histories")
    for k in ORDER:
        group = [x for x in per if x["method"] == k]
        for met in METRICS:
            observed = mean(float(x[f"test_{met}_pct"]) for x in group)
            if len(group) != 3 or abs(observed - 100*by[k][met]) > 1e-6:
                raise ValueError(f"Inconsistent results for {k} / {met}")
    r.title("Oxford-IIIT Pet segmentation with tuned U-Nets")
    r.p("DSAI 403  •  Nature-Inspired Computation  •  Project 08  •  Zewail City  •  13 December 2026")
    r.p("Can a larger U-Net tuned with nature-inspired search improve pixel accuracy by ten percentage points? The Firefly configuration led the final experiment at 98.67% pixel accuracy, 97.84% Dice and 96.35% intersection over union (IoU). Its mean accuracy gain was 10.80 points over the fixed model retrained on the same seeds.")
    sub(r, "Test results on 3,669 photographs")
    table = []
    for k in ORDER:
        diff = 100*(by[k]["pixel_accuracy"]-by["FIXED"]["pixel_accuracy"])
        table.append((NAME[k], f"{logs[k,501]['parameters']:,}", *metric_row(by[k]), f"{diff:+.2f}" if k != "FIXED" else "Ref."))
    r.table(("Configuration", "Parameters", "Pixel acc.", "Dice", "IoU", "Acc. Δ pp"), table, (2.12,1.10,.95,.86,.86,.95))
    r.figure(rep / "figures/final_gains.png", "Figure 1. Mean gains over the fixed refit. The three dots per bar show seeds 501, 502 and 503. The dashed line marks ten percentage points (pp).", width=6.55)
    r.p("All three finalists exceeded ten points on average for both accuracy and Dice. The Dice target held for every seed. For accuracy, seed 503 fell just short for all three. The scores describe the complete training procedure, including pretraining and extra epochs.")
    r.p("The official test split had been examined in earlier phases. We froze the final checkpoints and decision rules before reassessing it. The paper comparisons on pages 16–18 distinguish pixel accuracy from overlap and image classification.")

    add_transition(r)
    r.heading("How much did each model improve?", page=True)
    r.p("Phase 1 used seed 42. Each six-epoch pilot used seed 501. The refits and final models used seeds 501–503. All rows below use the same test set. The 576-image pilot check is reported separately on page 6.")
    base = {"Phase 1 fixed":archived["baseline"], "Phase 1 PSO":archived["pso"], "Fixed refit":by["FIXED"], "Wide refit":by["WIDE_UNET"]}
    cmp = [(name, "1" if name.startswith("Phase") else "3", "24" if name=="Wide refit" else "8", *metric_row(x)) for name,x in base.items()]
    cmp += [(k+" pilot","1","6",*metric_row(archived[k+"/501"])) for k in ORDER[:3]]
    cmp += [(k+" final","3","24",*metric_row(by[k])) for k in ORDER[:3]]
    r.table(("Experiment","Seeds","Epochs","Pixel accuracy","Dice","IoU"),cmp,(1.65,.75,.86,1.38,1.1,1.1))
    sub(r, "Final gains in percentage points")
    r.p("We subtracted unrounded reference scores. FA gained 10.80 accuracy points over the fixed refit, equivalent to a 12.29% relative improvement.")
    deltas = []
    full = []
    for name,b in base.items():
        for met,label in zip(METRICS,("Pixel accuracy","Dice","IoU")):
            deltas.append((name,label,*(f"{100*(by[k][met]-b[met]):+.2f}" for k in ORDER[:3])))
            for k in ORDER[:3]:
                v = by[k][met]
                full.append((name,k,met,*(round(x,6) for x in (100*b[met],100*v,100*(v-b[met]),100*(v/b[met]-1)))))
    write_table(rep / "baseline_comparison.csv",("reference","finalist","metric","reference_pct","final_pct","gain_pp","relative_gain_pct"),full)
    r.table(("Reference","Metric","FA","ABC","BA"), deltas,(1.65,1.62,1.19,1.19,1.19))
    r.p("All three models exceeded ten accuracy points against both fixed references. The wider control reduced the Firefly advantage to 2.67 accuracy points and 4.23 Dice points.")

    r.heading("How the three finalists were selected",page=True)
    sub(r,"Phase 1  /  Fixed settings and particle swarm search")
    r.p("The compact U-Net trained for eight epochs on 2,944 images. PSO [13, 14] evaluated three particles over two rounds, including initialization, for two epochs each. Its selected learning rate was 0.001072, dropout 0.02825 and weight decay 0.000845. Replaying both saved checkpoints on 736 validation images reproduced 80.17% Dice for fixed and 85.16% for PSO.")
    r.p("The fixed run took 1,618.93 seconds. PSO took 4,208.44 seconds including 2,441.94 seconds of search. The test improvement was 4.62 Dice points. These timings include a single final fit per method.")
    sub(r,"Phase 2  /  Eleven optimizers and random search")
    r.p("The campaign allocated 204 equal-budget queries per method and 72 extra queries in the extended track. It used three search seeds and three refit seeds. The smaller six-epoch refits used 512 training images at 96 × 96. Columns show validation Dice, test Dice and test IoU in percent. Pixel accuracy was absent from this leaderboard.")
    old = {(x["method"],x["track"]):x for x in rows(root/"results/optimizer_campaign/leaderboard.csv")}
    def display(x):
        return tuple(f"{100*float(x[m]):.2f}" for m in ("mean_validation_dice","test_dice","test_iou"))
    phase = [("Fixed",*display(old["FIXED","baseline"]),"—","—","—")]
    for k,track in old:
        if track=="equal":
            phase.append((k.title() if k=="RANDOM" else k,*display(old[k,"equal"]),*display(old[k,"extended"])))
    r.table(("Method","Equal val.","Test Dice","Test IoU","Ext. val.","Test Dice","Test IoU"),phase,(1.08,.96,.96,.96,.96,.96,.96))
    r.p("We kept the best validation track per distinct optimizer and excluded the two controls. BA extended led at 68.96%, followed by ABC equal at 68.19% and FA equal at 67.53%. ABC tied across tracks. This choice preceded the transfer experiments. References [13–25] describe the search methods.")
    r.p("The refit budget, architecture and raster size changed between phases, so the lower Phase 2 scores cannot isolate a search effect. The equal-budget ACO failure is retained in the table and investigated in the CPU study.")

    r.heading("Final training and evaluation protocol",page=True)
    sub(r, "Which pixels counted?")
    r.p("The Oxford-IIIT Pet data [1] cover 37 breeds. With seed 42, we split the 3,680 development images into 2,944 training and 736 validation images. The official test contains 3,669 other images. Each trimap defines pet (1), background (2) and an uncertain band (3). We excluded the band from both loss and scoring.")
    r.p("A true positive (TP) is a correctly detected pet pixel. FP and FN denote extra and missed pet pixels, respectively. TN counts correctly rejected background pixels. Each image contributes equally to the mean and each seed contributes equally to the final score.")
    prose_table(r,("Measure","Per-image score","What it measures"),[
        ("Pixel accuracy","(TP + TN) / all valid pixels","Correct pet and background decisions"),
        ("Dice","2TP / (2TP + FP + FN)","Foreground agreement with double weight on TP"),
        ("IoU or Jaccard","TP / (TP + FP + FN)","Intersection divided by foreground union")],(1.35,2.08,3.41),(1,2))
    sub(r,"What changed in the network?")
    r.p("The fixed U-Net [2] starts with 16 channels and runs at 128 px. The wide model starts with 24 channels, uses residual blocks and GroupNorm [8, 10], and trains from scratch. The finalists pair a U-Net decoder with an ImageNet-pretrained ResNet-18 encoder [10]. They have 6.35 times the parameter count of the fixed model.")
    r.p("AdamW [11] updated batches of 16. The transfer encoder used one fifth of the decoder learning rate. The masked loss averaged binary cross-entropy (BCE) and soft Dice loss. The wide control used 35% BCE and 65% Dice loss. Training paired every horizontal flip with its mask.")
    r.p("For the wide model and finalists, epochs 1–8 used 128 px and epochs 9–24 used 192 px. We varied brightness and contrast, clipped gradient norm at 3 and used cosine decay [12] to 15% of the initial rate. The fixed model retained its constant rate and eight-epoch budget.")
    sub(r,"How was each prediction chosen?")
    r.p("We selected the epoch with highest validation Dice at a 0.50 cutoff without flip averaging. For each enhanced checkpoint we compared seven cutoffs from 0.35 to 0.65 in steps of 0.05, with and without averaging the original and horizontally flipped probabilities. The fixed model kept 0.50 and a single view. We resized logits to a common 128 × 128 grid before scoring and froze the choices before testing.")


    r.heading("Pilot, local search and final settings",page=True)
    sub(r,"Six-epoch pilot on 320 training images")
    r.p("Each transfer model used seed 501 at 128 px. We chose checkpoints and cutoffs on 160 validation images and confirmed them on the remaining 576. The two Phase 1 checkpoints had trained on all 2,944 images. Their original validation pool included these confirmation images.")
    pilot = e/"runs/final-pilot"
    confirm = read(pilot/"confirmation_scores.json")
    confirm["ensemble"] = read(pilot/"ensemble/confirmation.json")
    comparisons = [("Phase 1 fixed","baseline"),("Phase 1 PSO","pso"),("FA","FA/501"),("ABC","ABC/501"),("BA","BA/501"),("Three-model ensemble","ensemble")]
    r.table(("Pilot comparison","Pixel accuracy","Dice","IoU"),[(name,*metric_row(confirm[key])) for name,key in comparisons], (2.40,1.64,1.40,1.40))
    r.p("The probability ensemble had the highest pixel accuracy on this subset. ABC alone gave slightly better Dice, our selection metric. On the smaller tuning set, the fixed and wide models trained on the pilot subset scored 68.48% and 74.40% Dice, respectively.")
    sub(r, "Did further search improve the starting settings?")
    r.p("Each method evaluated its archived setting and eight proposals with a population of four and search seed 24601. All 27 fits used two epochs at 128 px, training seed 501, 320 training images and 160 validation images. The table reports validation Dice.")
    search = []
    for k in ORDER[:3]:
        folder = e/"runs/final-full/search"/k
        selection = read(folder/"selection.json")
        start = read(folder/"archive/summary.json")["validation"]["dice"]
        proposed = max(x["score"] for x in selection["trace"]["queries"])
        spec = logs[k,501]["spec"]
        if any(spec[f]!=v for f,v in selection["recipe"].items()):
            raise ValueError(f"Search and refit differ for {k}")
        search.append((k,f"{start:.2%}",f"{proposed:.2%}","Archived" if start>=proposed else "New", f"{spec['learning_rate']:.7f}", f"{spec['dropout']:.4f}", f"{spec['weight_decay']:.3g}"))
    r.table(("Model","Start","Best new","Kept","Initial LR","Dropout","Decay"),search,(.70,.85,.93,.92,1.15,.96,1.33))
    r.p("The archived FA setting narrowly beat its best new proposal. ABC and BA improved on their own starting points. The wide control reused the BA settings. The fixed control used learning rate (LR) 0.001, dropout 0.10 and weight decay 0.0001.")
    sub(r,"From local training to Kaggle")
    r.p("Nine fits finished locally. We retained those and the partial histories for ABC 503 and wide 502. The CPU contributed 221 epochs. A Kaggle Tesla T4 completed the remaining 91 and scored all 15 checkpoints. The nine finalist runs account for 216 epochs, with 72 more for the wide model and 24 for the fixed model. The Kaggle execution took about 45 minutes, including setup, evaluation and output preparation.")

    r.heading("Results for all 15 training runs",page=True)
    r.p("Epoch refers to the selected checkpoint. Every finalist and wide run completed 24 epochs and every fixed run completed eight. Validation Dice reflects the selected cutoff. All enhanced rows used horizontal flip averaging. Accuracy gain uses the fixed model with the same seed.")
    seed_rows = []
    for x in per:
        seed_rows.append((x["method"].replace("WIDE_UNET","Wide"),x["seed"],x["selected_epoch"],f"{float(x['threshold']):.2f}",
            *(f"{float(x[col+'_pct']):.2f}" for col in ("validation_dice","test_dice","test_iou","test_pixel_accuracy")),
            f"{float(x['pixel_gain_vs_matched_fixed_pp']):+.2f}" if x["method"]!="FIXED" else "Ref."))
    r.table(("Model","Seed","Epoch","Cutoff","Val. Dice %","Test Dice %","Test IoU %","Pixel acc. %","Gain pp"),seed_rows,(.75,.57,.61,.65,.85,.86,.81,.94,.8))
    sub(r,"Variation across training seeds")
    variation = []
    for k in ORDER:
        g = [x for x in per if x["method"]==k]
        def val(m):
            a = [float(x["test_"+m+"_pct"]) for x in g]
            return f"{mean(a):.3f} ± {stdev(a):.3f}"
        variation.append((NAME[k],*(val(m) for m in METRICS)))
    r.table(("Mean ± sample SD (%)","Pixel accuracy","Dice","IoU"),variation,(2.13,1.57,1.57,1.57))
    r.p("FA led ABC by 0.05 points in pixel accuracy and 0.11 in Dice. FA also led on each of the three seeds. With only three paired runs, the minimum two-sided exact sign-flip p-value is 0.25. The ranking describes these runs and offers limited evidence about future seeds [29, 30].")
    r.p("The largest paired accuracy gains came from seed 501, where the fixed model was weakest. Seed 503 had the strongest fixed baseline, 88.94%. Against that reference the gains were 9.74 points for FA, 9.67 for ABC and 9.63 for BA.")

    r.heading("Learning curves and checkpoint selection",page=True)
    r.figure(rep/"figures/final_learning_curves.png","Figure 3. Final training histories. Each curve summarizes three seeds. The fixed model ends at epoch 8. The remaining models switch training resolution at epoch 9.",6.7)
    sub(r,"Validation Dice at four milestones")
    def at(k,n):
        if n>len(logs[k,501]["history"]):
            return "—"
        return f"{mean(logs[k,s]['history'][n-1]['dice'] for s in (501,502,503)):.2%}"
    r.table(("Model","Epoch 1","Epoch 8","Epoch 16","Epoch 24","Selected + calibrated"),[(k.replace("WIDE_UNET","Wide"),*(at(k,n) for n in (1,8,16,24)),f"{mean(logs[k,s]['validation']['dice'] for s in (501,502,503)):.2%}") for k in ORDER],(1.02,1.0,1.0,1.02,1.02,1.78))
    r.p("The milestone columns use the single-view 0.50 validation rule. The last column averages the chosen checkpoint after validation calibration. A dash marks an epoch beyond the training budget. All estimates use the same 736 validation images.")
    r.p("The transfer models already showed strong foreground overlap in the first epoch. Longer training improved the means, although the best checkpoint could come earlier. BA selected epochs 18, 22 and 23. Selecting epoch 24 automatically would have discarded all three validation choices.")
    r.p("Differences between the first eight and last sixteen epochs combine training time and resolution. The earlier controlled experiments examine these changes individually at smaller scale.")

    r.heading("Where the masks still fail",page=True)
    r.p("Four validation images were sampled with seed 403. The columns compare predictions from training seed 501 on the same inputs. Gray indicates the ignored trimap band. Coral highlights extra foreground and gold marks missed pet pixels.")
    r.figure(rep/"figures/final_masks.png","Figure 4. Paired validation examples. The bottom row illustrates a shared failure around the animal’s lower outline.",6.65)
    r.p("All three finalists missed part of the lower body or tail in the last example. A high pixel score can coexist with a visible error when most background pixels are easy to classify. Dice and IoU focus attention on overlap with the pet.")
    r.p("The ignored band removes ambiguous contours from all three metrics. These examples illustrate error types. Estimating their frequency or claiming precise recovery of thin fur would require a separate annotated analysis.")


# Each reference pairs a primary work with the part of the project it informed.
REFS = [
("Parkhi, Vedaldi, Zisserman & Jawahar (2012), CVPR","Cats and Dogs","https://www.robots.ox.ac.uk/~vgg/publications/2012/parkhi12a/parkhi12a.pdf","Oxford-IIIT Pet annotations and task definitions. Tables 2 and 4 distinguish segmentation from recognition."),
("Ronneberger, Fischer & Brox (2015), MICCAI","U-Net: Convolutional Networks for Biomedical Image Segmentation","https://arxiv.org/pdf/1505.04597","Encoder–decoder with skip connections. Our compact, residual and pretrained models preserve that structure."),
("Sundarrajan, Rajendran & Balasubramanian (2023), Traitement du Signal 40, 297–307","Fusion of Ensembled UNET and Ensembled FPN for Semantic Segmentation","https://www.iieta.org/journals/ts/paper/10.18280/ts.400129","Tables 1–4 supply a same-dataset reference for backbone selection and probability fusion. The class policy differs."),
("Saifullah & Dreżewski (2024), PPSN XVIII, 333–351","Automatic Brain Tumor Segmentation Using Convolutional Neural Networks: U-Net Framework with PSO-Tuned Hyperparameters","https://doi.org/10.1007/978-3-031-70071-2_21","Table 1 motivates tuning learning rate and dropout. We added weight decay to the PSO search."),
("Saifullah & Dreżewski (2025), GECCO Companion","PSO-UNet: Particle Swarm-Optimized U-Net Framework for Precise Multimodal Brain Tumor Segmentation","https://arxiv.org/pdf/2503.19152","Tables 2–3 report MRI results. We evaluated capacity separately from the search over continuous training settings."),
("Isensee et al. (2021), Nature Methods 18, 203–211","nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation","https://doi.org/10.1038/s41592-020-01008-z","Dataset-dependent configuration inspired our resolution and capacity controls. We implemented our own pipeline."),
("Ioffe & Szegedy (2015), ICML","Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift","https://proceedings.mlr.press/v37/ioffe15.html","The ensemble reported 4.82% ImageNet top-five error. We tested batch normalization against a plain compact U-Net without normalization."),
("Wu & He (2018), ECCV","Group Normalization","https://arxiv.org/abs/1803.08494","They reported 10.6% lower ResNet-50 error than BatchNorm at batch size two. We tested group statistics in small-batch segmentation."),
("Lin et al. (2017), ICCV","Focal Loss for Dense Object Detection","https://arxiv.org/abs/1708.02002","The detection study weighted difficult examples more heavily. We isolated focal loss in an ablation and retained BCE plus Dice for final training."),
("He et al. (2016), CVPR","Deep Residual Learning for Image Recognition","https://arxiv.org/abs/1512.03385","An ImageNet ensemble achieved 3.57% classification error. We used an ImageNet-initialized ResNet-18 encoder."),
("Loshchilov & Hutter (2019), ICLR","Decoupled Weight Decay Regularization","https://arxiv.org/abs/1711.05101","AdamW decouples decay from the gradient update. All final models used it for network weights."),
("Loshchilov & Hutter (2017), ICLR","SGDR: Stochastic Gradient Descent with Warm Restarts","https://arxiv.org/abs/1608.03983","We used the cosine schedule for the transfer and wide models in a single cycle without restarts."),
("Kennedy & Eberhart (1995), ICNN","Particle Swarm Optimization","https://doi.org/10.1109/ICNN.1995.488968","PSO moves particles using individual and shared best positions. It was our first tuning baseline."),
("Shi & Eberhart (1998), IEEE ICEC","A Modified Particle Swarm Optimizer","https://doi.org/10.1109/ICEC.1998.699146","Inertia scales the previous velocity. Phase 1 used 0.7 inertia and 1.5 for each attraction coefficient."),
("Mirjalili, Mirjalili & Lewis (2014), Advances in Engineering Software","Grey Wolf Optimizer","https://doi.org/10.1016/j.advengsoft.2013.12.007","GWO uses three leading candidates to guide moves through the same bounded search space."),
("Socha & Dorigo (2008), European Journal of Operational Research","Ant Colony Optimization for Continuous Domains","https://doi.org/10.1016/j.ejor.2006.06.046","Continuous ACO draws from ranked solutions. We compared coordinate-wise sampling with a shared-center batch variant."),
("Karaboga & Basturk (2007), Journal of Global Optimization","A Powerful and Efficient Algorithm for Numerical Function Optimization: Artificial Bee Colony (ABC) Algorithm","https://doi.org/10.1007/s10898-007-9149-x","ABC uses employed bees, onlookers and scouts. The equal-budget setting supplied a finalist."),
("Yang (2009), SAGA","Firefly Algorithms for Multimodal Optimization","https://doi.org/10.1007/978-3-642-04944-6_14","FA combines distance-dependent attraction and noise. Our one-peer implementation follows the brightest previous member."),
("Mirjalili & Lewis (2016), Advances in Engineering Software","The Whale Optimization Algorithm","https://doi.org/10.1016/j.advengsoft.2016.01.008","WOA alternates encircling and spiral moves. It tied the leading random setting in the small CPU comparison."),
("Yang (2010), NICSO","A New Metaheuristic Bat-Inspired Algorithm","https://arxiv.org/abs/1004.4170","BA adjusts frequency, pulse and loudness for global and local proposals. It led the archived validation ranking."),
("Yang & Deb (2009), NaBIC","Cuckoo Search via Lévy Flights","https://arxiv.org/abs/1003.1594","CS competes with sampled nests and replaces poor candidates. We audited feasible proposals and query limits."),
("Holland (1992 edition), MIT Press","Adaptation in Natural and Artificial Systems","https://doi.org/10.7551/mitpress/1090.001.0001","Genetic search motivates population selection and variation. The project used tournament selection and elitism."),
("Eshelman & Schaffer (1993), Foundations of Genetic Algorithms 2","Real-Coded Genetic Algorithms and Interval-Schemata","https://www.sciencedirect.com/science/article/pii/B9780080948324500180","Our genetic algorithm (GA) used blend crossover for real-valued settings followed by Gaussian mutation."),
("Storn & Price (1997), Journal of Global Optimization","Differential Evolution – A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces","https://doi.org/10.1023/A:1008202821328","DE uses vector differences and crossover. We checked tuning changes on separate numerical benchmark seeds."),
("Geem, Kim & Loganathan (2001), Simulation","A New Heuristic Optimization Algorithm: Harmony Search","https://doi.org/10.1177/003754970107600201","Harmony search (HS) combines remembered values, pitch adjustment and fresh samples under a shared budget."),
("Bergstra & Bengio (2012), JMLR","Random Search for Hyper-Parameter Optimization","https://jmlr.org/papers/v13/bergstra12a.html","Uniform random search provided a control with the same search coordinates and query count as adaptive methods."),
("Li et al. (2018), JMLR","Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization","https://www.jmlr.org/papers/v18/16-558.html","Staged allocation motivated proxy fits and promotion. Our fixed schedules use a simplified design."),
("Cawley & Talbot (2010), JMLR","On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation","https://jmlr.org/papers/v11/cawley10a.html","Repeated tuning can bias evaluation. We separated tuning from final scoring and documented prior test access."),
("Bouthillier et al. (2021), MLSys","Accounting for Variance in Machine Learning Benchmarks","https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html","Variation across training runs motivated paired seeds, individual results and sample standard deviations."),
("Demšar (2006), JMLR","Statistical Comparisons of Classifiers over Multiple Data Sets","https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf","The study discusses paired comparisons across datasets. Here only three training seeds are paired, limiting inference.")
]


def link(p, title, url):
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = p.add_run(title)
    run.font.color.rgb = RGBColor.from_string("165F8D")
    run.underline = True
    h.append(run._r)
    p._p.append(h)


def bibliography(r):
    sections = [(1,6,"Datasets and segmentation studies"),(7,14,"Network design and particle swarms"),(15,22,"Population search methods"),(23,30,"Search controls and evaluation")]
    for start,end,title in sections:
        r.heading("References  /  "+title, page=True)
        if start==1:
            r.p("Select a linked title to open the publication. Each note explains how the work informed this project. The numerical tables above use the metrics and task definitions in the cited studies.")
        if start==15:
            r.p("These sources define search procedures. The Oxford scores for their implementations are our measurements in the Phase 2 and CPU tables. The optimizer audit records changes to the original updates.")
        for i in range(start,end+1):
            author,title,url,note = REFS[i-1]
            p = r.doc.add_paragraph()
            p.paragraph_format.keep_together = True
            p.paragraph_format.space_after = Pt(11)
            p.paragraph_format.line_spacing = 1.04
            p.add_run(f"[{i}]  {author}. ").bold = True
            link(p,title,url)
            p.add_run(". "+note)


def add_literature(r,root):
    rep = root/"enhanced/reports"
    final = read(root/"enhanced/runs/final-gpu/test_leaderboard.json")
    pilot = read(root/"enhanced/runs/final-pilot/archived_test_reassessment.json")
    records = []
    def record(source, locator, dataset, model, acc=None, dice=None, iou=None, f1=None, precision=None, recall=None, note=""):
        url = REFS[source-1][2] if source else "enhanced/reports/final_results.csv" if locator=="Final" else "enhanced/runs/final-pilot/archived_test_reassessment.json"
        records.append((f"[{source}]" if source else "Project",locator,dataset,model,acc,dice,iou,f1,precision,recall,note,url))
    for key in ("baseline","pso"):
        record(0,"Phase 1","Oxford-IIIT Pet",key,*(round(pilot[key][m]*100,6) for m in METRICS),note="Binary masked test, one seed")
    for x in final:
        record(0,"Final","Oxford-IIIT Pet",x["method"],*(round(x[m]*100,6) for m in METRICS),note="Binary masked test, three seeds")
    def disp(v):
        return f"{v:.2f}" if v is not None else "—"

    r.heading("Oxford-IIIT Pet in the published literature",page=True)
    r.p("Parkhi et al. [1, Table 2] called their measure mean segmentation accuracy and defined it as intersection over union. They reported 45% IoU for labeling the entire image as pet, 61% for a prior method and 65% for their approach. Their Table 4 also reports 95.37% family and 59.21% joint breed and family recognition for one configuration. Those two scores concern image classification.")
    for name,score in (("All foreground",45),("Earlier method",61),("Proposed method",65)):
        record(1,"Table 2","Oxford-IIIT Pet",name,iou=score,note="Mean segmentation accuracy is IoU")
    sub(r,"Single networks and ensembles on the same dataset")
    r.p("Sundarrajan et al. [3, Tables 1–4] resized inputs to 128 × 128, used three mask classes and combined Dice and focal losses. They averaged class predictions across selected backbones. Below, F1 and Dice remain in the columns used by each study. All entries are percentages. A dash indicates no corresponding value in the cited row.")
    ox = [(1,"U-Net",33.30,46.40),(1,"U-Net + VGG16",89.40,94.20),(1,"U-Net + InceptionV3",91.60,91.50),(1,"U-Net + ResNet-34",91.00,95.10),(1,"U-Net + DenseNet",91.50,95.30),(1,"U-Net + MobileNetV2",89.60,92.30),
          (2,"FPN + VGG16",95.91,97.88),(2,"FPN + InceptionV3",93.29,96.44),(2,"FPN + ResNet-34",94.10,96.88),(2,"FPN + DenseNet",92.73,96.12),(2,"FPN + MobileNetV2",90.79,94.98),
          (3,"U-Net ensemble",94.80,95.60),(3,"FPN ensemble",97.40,98.70),(4,"Fused U-Net and FPN",98.68,99.78)]
    oxrows = []
    for table,name,iou,f1 in ox:
        record(3,"Table "+str(table),"Oxford-IIIT Pet",name,iou=iou,f1=f1,note="Three classes. F1 and IoU transcribed independently.")
        oxrows.append((name,f"[3] T{table}",disp(iou),disp(f1),"—","—"))
    for x in final:
        oxrows.append((NAME[x["method"]],"Project",disp(100*x["iou"]),"—",disp(100*x["dice"]),disp(100*x["pixel_accuracy"])))
    r.table(("Configuration","Source","IoU","F1","Dice","Pixel acc."),oxrows,(2.36,.92,.82,.82,.82,1.1))
    r.p("FA measured 96.35% IoU. This is numerically above the paper’s U-Net ensemble (94.80%) and below its fused result (98.68%). Our 98.67% measures pixel accuracy. Class definitions, boundary treatment, split membership and averaging would need to match to establish a ranking.")

    r.heading("PSO-tuned U-Net in brain MRI",page=True)
    r.p("Saifullah and Dreżewski [4] tuned learning rate and dropout for 50-epoch U-Net training on Figshare brain MRI. Their Table 1 separates training and validation. The rows below give the validation percentages, including both fixed comparisons for the full image pool.")
    mri = [("Meningioma","PSO",99.86,94.14,89.02),("Glioma","PSO",99.75,91.46,84.36),("Pituitary","PSO",99.92,92.05,85.46),
           ("All images","LR 0.001, dropout 0",99.83,92.53,86.21),("All images","LR 0.001, dropout 0.5",99.80,91.50,84.49),("All images","PSO",99.85,93.12,87.22)]
    r.table(("Figshare [4]","Training settings","Accuracy","Dice","Jaccard"),[(name,recipe,disp(a),disp(d),disp(j)) for name,recipe,a,d,j in mri],(1.48,2.21,1.12,.99,1.04))
    for name,recipe,a,d,j in mri:
        record(4,"Table 1","Figshare MRI / "+name,recipe,a,d,j,note="Validation. Jaccard index equals IoU.")
    r.p("The all-image PSO run used learning rate 0.00867392 and dropout 0.48442245. Against zero dropout its validation gain was 0.02 accuracy points, 0.59 Dice points and 1.01 Jaccard points. These contrasts illustrate how high background accuracy can conceal larger changes in overlap.")
    sub(r,"The 2025 multimodal study")
    r.p("The follow-up [5] tuned filter count, kernel size and learning rate. Table 2 reports separate accuracies by modality or tumor class. These rows mix two groupings and cannot supply one overall accuracy by simple averaging.")
    classes = [("T1",99.60,93.11,94.15,93.62),("T2",99.61,95.28,92.05,93.64),("T1Gd",99.45,92.65,89.44,91.02),("FLAIR",99.68,95.47,94.05,94.75),("Meningioma",99.89,96.75,96.96,96.85),("Glioma",99.84,97.38,95.19,96.27),("Pituitary",99.93,95.96,95.93,95.94)]
    r.table(("MRI group [5]","Accuracy %","Precision %","Recall %","F1 %"),[(k,*map(disp,vs)) for k,*vs in classes],(1.76,1.34,1.34,1.2,1.2))
    for k,a,pr,re,f1 in classes:
        record(5,"Table 2","MRI / "+k,"PSO-UNet",a,f1=f1,precision=pr,recall=re,note="Individual modality or class")
    r.p("The paper’s Table 3 gives dataset-level overlap results. We retain its BraTS 2021 label on the next page because the modality figure refers to 2019. Class-level accuracy and dataset-level Dice summarize different groups.")
    r.p("In our project PSO adjusted learning rate, dropout and weight decay on natural images. Phase 1 used a compact network throughout. The final phase changed the encoder and training schedule as well as the search method. The results address different experimental questions.")

    r.heading("What can be compared across studies?",page=True)
    r.p("The table aligns the available measures from the segmentation studies with our original and final results. Each row retains its dataset and evaluation context. All numeric entries are percentages. No missing accuracy was inferred from overlap scores.")
    cross = [
        ("Parkhi et al. [1]","Oxford Pet, Table 2",None,None,65),
        ("U-Net [2]","PhC-U373, ISBI",None,None,92.03),
        ("U-Net [2]","DIC-HeLa, ISBI",None,None,77.56),
        ("Fusion [3]","Oxford Pet, 3 classes",None,None,98.68),
        ("PSO U-Net [4]","Figshare, validation",99.85,93.12,87.22),
        ("PSO-UNet [5]","BraTS 2021, Table 3",None,95.78,91.94),
        ("PSO-UNet [5]","Figshare, Table 3",None,95.23,90.97)]
    for _,dataset,a,d,j in cross[1:3]:
        record(2,"Table 2",dataset,"U-Net",iou=j,note="Cell tracking challenge")
    for _,dataset,a,d,j in cross[-2:]:
        record(5,"Table 3",dataset,"PSO-UNet",dice=d,iou=j,note="Dataset-level overlap")
    for k in ("baseline","pso"):
        cross.append(("Phase 1 "+("fixed" if k=="baseline" else "PSO"),"Oxford Pet, 1 seed",*(100*pilot[k][m] for m in METRICS)))
    for x in final[::-1]:
        cross.append((x["method"].replace("WIDE_UNET","Wide").replace("FIXED","Fixed")+" refit","Oxford Pet, 3 seeds",*(100*x[m] for m in METRICS)))
    prose_table(r,("Network or study","Evaluation","Accuracy","Dice","IoU"),[(a,b,*map(disp,v)) for a,b,*v in cross],(1.65,2.1,1.09,1,1),(1,))
    sub(r, "What the papers contributed")
    r.p("The original U-Net [2] used an encoder, skip connections and an expanding path for biomedical images. Its Table 2 reports cell IoU. Its electron microscopy benchmark instead reports warping, Rand and pixel errors of 0.000353, 0.0382 and 0.0611. These measures cannot establish an Oxford baseline.")
    r.p("The self-configuring nnU-Net study [6] motivated testing capacity and resolution together with data handling. The normalization and loss papers [7–9] informed the controlled ablations. The residual design, AdamW and cosine schedule [10–12] informed the final recipe. Their classification errors and detection results have different denominators from foreground Dice.")
    r.p("The search and evaluation literature [13–30] supplies algorithms and experimental controls. Our experiments supply the Oxford scores for these search implementations. Only within-project comparisons on the same scoring protocol support the improvement figures reported at the start.")
    write_table(rep/"literature_comparison.csv",("source","locator","dataset_or_group","model","accuracy_pct","dice_pct","iou_pct","f1_pct","precision_pct","recall_pct","scope","source_link_or_path"),records)
    write_table(rep/"reference_index.csv",("ref","authors_year_venue","title","url","connection_to_project"),[(i,*row) for i,row in enumerate(REFS,1)])
    r.heading("Conclusions and reproducibility",page=True)
    r.p("The Firefly configuration is the preferred model for this Oxford-IIIT Pet protocol. It had the highest mean Dice, IoU and accuracy of the 15 final fits grouped by configuration. The fixed refit averaged 87.87% accuracy and FA averaged 98.67%. All three transfer configurations also gained more than ten accuracy points over the original 87.99% fixed baseline.")
    sub(r,"Limits of the evidence")
    r.p("Training size, pretraining, capacity, resolution, augmentation, inference rules and compute budget changed across stages. The matched seeds reduce one source of variation. The final experiment did not compare all optimizers against random search on the same pretrained model. It cannot show that FA alone caused the accuracy gain.")
    r.p("Test reuse limits claims about unseen data. The three final seeds are repeated training runs on one split. A separate five-seed study across the complete optimizer registry was proposed in the earlier protocol and was outside this three-finalist experiment. A follow-up could hold the pretrained model fixed, include random search and evaluate once on independent images.")
    sub(r,"Where to verify the results")
    prose_table(r,("Evidence","Project location"),[
        ("Saved analysis with cell outputs","notebooks/Final_Results.ipynb"),
        ("Kaggle code and execution log","notebooks/Kaggle_Resume.ipynb and Kaggle_Execution.ipynb"),
        ("Training and scoring rules","enhanced/final_phase.py"),
        ("Checkpoints and frozen choices","enhanced/runs/final-gpu/ under each method and seed, plus frozen.json and continuation.json"),
        ("All epochs and seed results","enhanced/reports/final_epoch_history.csv and final_per_seed.csv"),
        ("Baseline and paper comparisons","enhanced/reports/baseline_comparison.csv, literature_comparison.csv and reference_index.csv"),
        ("Search records and early results","results/optimizer_campaign/ and enhanced/runs/final-full/search/"),
        ("Audit and reproduction steps","enhanced/optimizer_audit.md and enhanced/REPRODUCIBILITY_GUIDE.md")], (2.31,4.53),(1,))
    r.p("Open the saved results notebook in VS Code to inspect the tables and figures without retraining. The per-seed CSV records the SHA-256 digest of every final checkpoint. Training again requires the Oxford-IIIT Pet images, the saved split lists and access to the pretrained encoder weights.")
    bibliography(r)

