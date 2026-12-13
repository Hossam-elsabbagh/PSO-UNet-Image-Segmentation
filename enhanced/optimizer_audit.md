# Optimizer and ACO audit

## Common optimization contract

Each method initializes uniformly in \([0,1]^3\). The coordinates encode log learning rate, linear dropout and log weight decay. The archived objective maximizes the highest validation Dice from each candidate fit, which gives the same ordering as minimizing \(1-\mathrm{Dice}\). The first point to achieve a given global-best score is retained. Each query consumes budget, including initialization and cache hits. Code clips coordinates by default. Reflection, when enabled, uses \(1-|1-(x\bmod 2)|\) before clipping.

The enhanced entry point validates integer budgets and populations, control names, finite numeric controls, boundary policy, GA elites and tournament size, and ACOR rank bandwidth and spread. The legacy optimizer already rejects nonfinite objective values. Valid default traces are preserved exactly. The current API remains fixed to three coordinates. Larger mixed spaces require a separate protocol and an encoding that handles discrete and conditional controls.

## Algorithms and archive-specific choices

\(n\) is population size, \(g\) is the global best and \(U\) denotes a fresh uniform draw. Vector products and absolute values are coordinatewise unless written as a norm.

| Method | Implemented proposal and archive-specific behavior |
|---|---|
| PSO | \(v_i\gets wv_i+c_1U_1(p_i-x_i)+c_2U_2(g_i-x_i)\), then \(x_i\gets x_i+v_i\). The inertia variant supports ring or global guides, limits velocity and zeros it on repaired coordinates. The global guide can update within a sweep. [Kennedy and Eberhart](https://doi.org/10.1109/ICNN.1995.488968), [Shi and Eberhart](https://doi.org/10.1109/ICEC.1998.699146) |
| GWO | Average \(L_j-A_j\,\lvert C_jL_j-x_i\rvert\) across the three generation leaders, with \(A_j\sim U[-a,a]\) and \(C_j\sim U[0,2]\). The power schedule \(a=2(1-t)^s\) uses query progress at the start of each block. A partial final block may end before \(a=0\). [Mirjalili et al.](https://doi.org/10.1016/j.advengsoft.2013.12.007) |
| ACO | Zero-based rank \(r\) has weight \(\exp[-(r/(qn))^2/2]\). The Gaussian scale around center \(c_j\) is \(\max(10^{-4},\xi\sum_i\lvert x_{ij}-c_j\rvert/(n-1))\). Legacy samples an independent rank per coordinate and competes immediately with the current worst. The batch option uses one archive rank per ant across dimensions and replaces the archive after evaluating the ant batch, following section 3.3 of the paper. It uses \(n\) ants per complete batch and retains the shared repair rule and width floor. Discrete pheromone tables and their \(\alpha,\beta\) controls belong to a different ACO formulation. [Socha and Dorigo](https://iridia.ulb.ac.be/~mdorigo/Published_papers/2008/SocDor2008ejor.pdf) |
| ABC | Mutate one coordinate by \(u(x_{ij}-x_{kj})\) for \(u\sim U[-\phi,\phi]\). Greedy employed updates are followed by onlookers weighted by \(\max(f_i-\min f,0.001)^{\mathrm{bias}}\). Uniform scouts can replace multiple stalled sources in a sweep. [Karaboga and Basturk](https://doi.org/10.1007/s10898-007-9149-x) |
| FA | \(x_i\gets x_i+\beta e^{-\gamma\Vert x_j-x_i\Vert_2^2}(x_j-x_i)+\alpha\,\mathrm{decay}^{t}(U-\tfrac12)\). The archived one-peer variant moves toward the brightest previous member, which gets a random-only step. The original pairwise pseudocode can use several brighter peers. [Yang](https://arxiv.org/abs/1003.1466) |
| WOA | Encircle or explore via \(b-A\lvert Cb-x_i\rvert\), using \(b=g\) when \(\lvert A\rvert<1\) or a random whale otherwise. The alternate branch proposes \(g+\lvert g-x_i\rvert e^{s\ell}\cos(2\pi\ell)\) for \(\ell\sim U[-1,1]\). Uses scalar encircling coefficients, a tunable power schedule and a fixed half-probability branch. The global guide can update within the sweep. [Mirjalili and Lewis](https://www.math.ucdavis.edu/~saito/data/PSO-ACO/mirjalili-lewis_whale-opt-alg.pdf) |
| BA | Draw \(f_i\sim U[f_{\min},f_{\max}]\), then \(v_i\gets v_i+(x_i-g)f_i\). Use \(x_i+v_i\) or a random walk around \(g\) scaled by mean loudness. The original velocity sign is retained. Pulse rates start at zero, so the first proposal per bat is a local walk. Loudness gates entry into bat state, and the global best records every proposal. [Yang](https://arxiv.org/abs/1004.4170) |
| CS | \(x'_i=x_i+sU_\beta/\lvert V\rvert^{1/\beta}\) using Gaussian \(U_\beta,V\) with Mantegna scaling in the numerator. The proposal competes with a random nest. Uniform samples replace a rounded fraction of the worst nests, with a minimum of one when the remaining queries permit. Zero discovery therefore still abandons some nests in the archive implementation. [Yang and Deb](https://arxiv.org/abs/1003.1594) |
| GA | Tournament-select parents. BLX-style crossover uses \(a+u(b-a)\) with \(u\sim U[-\mathrm{blend},1+\mathrm{blend}]\), followed by coordinatewise Gaussian mutation. Generational elites are carried forward. Queries in a truncated final generation still compete for global best. The enhanced validator rejects elite counts that fill the population and stall the historical loop. [Eshelman and Schaffer](https://www.sciencedirect.com/science/article/pii/B9780080948324500180) |
| DE | Use \(b+F(x_{r_2}-x_{r_3})\) with a random or best base, then binomial crossover with at least one mutant coordinate. Uses generation snapshots, optional per-trial dithering and greedy replacement. The best-base branch can also draw the best as a difference donor. [Storn and Price](https://doi.org/10.1023/A:1008202821328) |
| HS | Sample each coordinate uniformly or from harmony memory with probability HMCR. Memory components can receive a pitch perturbation with probability PAR within a decaying bandwidth. Uses continuous pitch adjustment and replaces the worst harmony online. [Geem et al.](https://doi.org/10.1177/003754970107600201) |

The synthetic tests establish bounded reproducible queries and best-score accounting. They give limited evidence about convergence with larger budgets, noisy objectives or segmentation training.

## Matched synthetic control study

This audit evaluated the archived default and two archived broad controls for each NIC method, one additional batch ACOR option and a uniform random reference. Every run used population six and exactly 60 queries on either three-dimensional shifted Sphere or Rastrigin. The known optimal loss is zero. Regret is the loss at the best observed point.

The selection seeds were 42, 137 and 271. For each method, the selected control minimized the sum of its mean regret ratios to its own default across the two functions. The table compares the selected setting with its default on three different seeds, 619, 823 and 991. The evidence records 420 runs and 25,200 evaluations. Traces store repeated points, best-so-far scores and the mean coordinate standard deviation over proposed points. The last measure describes query spread.

| Method | Selected setting | Sphere regret, default → selected | Rastrigin regret, default → selected |
|---|---|---:|---:|
| PSO | Default | 0.003898 → 0.003898 | 7.864 → 7.864 |
| GWO | Default | 0.005282 → 0.005282 | 10.55 → 10.55 |
| ACO | Default | 0.0008081 → 0.0008081 | 9.403 → 9.403 |
| ABC | Default | 0.04713 → 0.04713 | 14.72 → 14.72 |
| FA | Variant 2 | 0.02724 → 0.03483 | 13.66 → 9.251 |
| WOA | Variant 1 | 0.05580 → 0.09279 | 12.73 → 7.077 |
| BA | Default | 0.0009956 → 0.0009956 | 11.19 → 11.19 |
| CS | Default | 0.006160 → 0.006160 | 18.15 → 18.15 |
| GA | Variant 1 | 0.001083 → 0.001485 | 4.396 → 12.87 |
| DE | Variant 2 | 0.09546 → 0.07547 | 18.98 → 14.43 |
| HS | Default | 0.01026 → 0.01026 | 13.40 → 13.40 |
| Random | Default | 0.01350 → 0.01350 | 20.94 → 20.94 |

DE was the only selected variant with lower mean check regret on both functions. Two helped on only one function. The GA selection performed worse on both. The batch ACOR variant had check regret of 0.007727 on Sphere and 11.93 on Rastrigin, both higher than the legacy default. Three check seeds per setting support a descriptive comparison. These runs used analytic objectives and give no evidence of a change in U-Net performance.

Run **python -m enhanced.optimizer_benchmark --output <new-directory>** from the project root to reproduce the benchmark. The manifest, per-run results, full traces and summary are in [optimizer benchmark evidence](evidence/optimizer_benchmark/). An earlier 408-run study used the same design before the additional batch ACOR option was implemented. [Earlier synthetic control study](evidence/optimizer_benchmark_legacy_controls/)

## Archived ACO instability

All 18 ACO runs, comprising 276 objective calls, replayed exactly from the stored proxy fitness. The replay matched repaired coordinates and recorded query order. Archived rank probabilities were finite and summed to one. All candidates had finite settings within the original bounds, with zero cache hits. A total of 174 queries hit the proxy Dice floor of \(1/96\). All 92 candidates trained with search seed 42 hit that floor across broad, focused and extended cohorts.

| Track | Refit seed | Best validation Dice | Historical test Dice | Historical test IoU | Empty predicted test masks |
|---|---:|---:|---:|---:|---:|
| Equal | 501 | 0.666070 | 0.663011 | 0.518794 | 0 |
| Equal | 502 | 0.003125 | 0.001908 | 0.001908 | 3,669 |
| Equal | 503 | 0.667917 | 0.662491 | 0.516644 | 0 |
| Extended | 501 | 0.662984 | 0.659535 | 0.514437 | 0 |
| Extended | 502 | 0.687531 | 0.693191 | 0.550904 | 0 |
| Extended | 503 | 0.616468 | 0.625297 | 0.484738 | 0 |

The equal-budget configuration used learning rate 0.0028043, dropout 0.063554 and weight decay \(4.8348\times10^{-6}\). With these identical settings, equal seed 502 had zero train Dice in all six epochs and constant validation Dice of \(2/640\). Loss remained finite. The archived masks contain empty predicted foreground on all 3,669 test images. Dice and IoU equal \(7/3669\) because seven valid reference foreground masks were empty and the metric assigns one to an empty/empty match. Median test Dice was zero for this seed.

Extended seed 502 recovered with learning rate 0.0027743, dropout 0.041878 and weight decay \(7.0065\times10^{-6}\). Both recipes were within bounds, with modest dropout and weight decay. Three hyperparameters changed at once across these tracks. The replayed search decisions and finite histories locate the observed failure at thresholded U-Net predictions during the refit. The archive cannot establish whether a specific hyperparameter or its interaction with training randomness caused the collapse. A matched validation experiment can fix the training seed and vary each setting individually, then evaluate additional training seeds under the same recipe.

Run **python -m enhanced.aco_archive_audit --output <new-file.json>** to reproduce [the archive diagnostics](evidence/aco_archive_audit.json). They include per-seed curves, foreground fractions and overlap quantiles reconstructed from hashed packed masks. This audit performs no fresh inference or training.

The learning-curve graphic shows the sustained equal-budget seed-502 failure and the extended seed's improvement with training. The mask panel uses official test-order indices (0,lfloor N/3floor,lfloor2N/3floor) chosen from order alone. Gray marks ignored trimap pixels. RGB images are from Oxford-IIIT Pet. [Learning curves](evidence/aco_figures/aco_learning_curves.pdf), [Archived mask examples](evidence/aco_figures/aco_archived_masks.pdf), [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
