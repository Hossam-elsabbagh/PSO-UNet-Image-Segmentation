# Eleven-optimizer Phase 2 campaign

This study adds GWO, continuous ACO, ABC, FA, WOA, BA, CS, GA, DE and HS to PSO.
The fixed U-Net recipe and uniform random search are reference baselines.
The prior full-size Phase 2 results and source are preserved separately.

From this project's root with the requirements installed:

```powershell
.\.venv\Scripts\python.exe -B run_optimizer_campaign.py --smoke --no-download
.\.venv\Scripts\python.exe -B run_optimizer_campaign.py --no-download --resume
.\.venv\Scripts\python.exe -B run_optimizer_campaign.py --no-download --resume --algorithm DE
.\.venv\Scripts\python.exe -B run_optimizer_campaign.py --report-only
```

Use `python -m scripts.prepare_dataset` when the dataset is absent. The verifier
loads completed checkpoints and independently recomputes metrics from packed masks:
`python -m scripts.finalize_optimizer_campaign`.

On Windows, run `pwsh -NoProfile -File .\scripts\execute_optimizer_campaign.ps1`
to execute both the campaign and the final verification. The runner writes a short
status to `PROGRESS.md` and can resume with completed runs intact. Use only one
campaign process per results directory. To monitor the unattended worker, read
`results/optimizer_campaign_stdout.log` and `results/optimizer_campaign_stderr.log`.

Predict on a new RGB image with
`python -m src.optimizer_evidence CHECKPOINT.pt IMAGE.jpg MASK.png`.
The output is a binary mask at campaign model resolution (96 by 96).

The registered run uses a practical improvement threshold of 0.01 mean Dice,
204 equal-budget queries and 72 additional queries per method. It uses 3
independent search seeds and 3 refit seeds because the local runtime is CPU-only.
Proxy model size, checkpoint selection data, and all other inputs are recorded
in the registered protocol. Only validation evidence determines the selection.
The larger refits use a narrower U-Net and 512 training images at 96 by 96.
The original 128 by 128 model outcomes are historical context. Compare the
new methods with the fixed and random baselines trained under this same protocol.
The Oxford official test set was already inspected in the earlier PSO study.
The campaign freezes its selections before re-evaluating those images and reports
the new test results as a reassessment.

## Search variants

All methods maximize mean per-image validation Dice. Candidate vectors use three
coordinates in [0, 1], decoded to log learning rate, linear dropout, and log
weight decay. The default repair clips coordinates. One GWO control variant
reflects at the boundaries.

| Method | Update and registered variants |
|---|---|
| PSO | Inertia, personal attraction and neighborhood attraction. The global variant uses the best result observed so far during the sweep. Other controls use ring neighborhoods and change force and velocity limits. |
| GWO | Average position proposals from the top three wolves of the preceding population. Compare the linear exploration schedule with two power schedules. |
| ACO | The continuous ACOR variant samples ranked archive entries with Gaussian rank weights and per-coordinate Gaussian kernels. Archive truncation favors better solutions. There is no discrete pheromone graph. |
| ABC | Employed and weighted onlooker mutations change a single coordinate by a scaled distance to another food source. Scouts replace abandoned sources. |
| FA | The one-brighter-peer variant attracts each firefly to the brightest member of the preceding population and adds uniform noise. Attraction decays with squared distance. |
| WOA | The decreasing coefficient controls when whales encircle the best or explore around a random whale. A separate branch samples the log spiral. |
| BA | Frequency changes velocity. A pulse decision can replace that step with a random local walk. Loudness controls acceptance and declines after successful updates. |
| CS | A Mantegna Lévy sample proposes a cuckoo that competes against a random nest. Periodic abandonment replaces the weakest nests with uniform samples. |
| GA | Tournament selection, blend crossover, Gaussian mutation, and elites operate on real-valued genes. |
| DE | Compare rand/1/bin and best/1/bin. Trial coordinates come from a weighted difference with binomial crossover and at least one mutant coordinate. |
| HS | Each coordinate either comes from memory or is sampled uniformly. The pitch step perturbs memory coordinates before attempting to replace the weakest harmony. |

Each fixed stage has three independent seeds and its own optimizer stream.
Random search uses distinct seeds across stage configurations even though it has
no optimizer control settings. Major variant settings and the primary paper
links are in `src/optimizers.py`.

Results and copyable artifacts are written to `results/optimizer_campaign/`.
Stop or resume with the same simulation inputs and code. Candidate traces are
replayed deterministically on interruption and model checkpoint and data hashes
guard resumption. A mismatched protocol requires a separate results directory.
