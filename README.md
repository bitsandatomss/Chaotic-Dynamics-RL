# Predictability-Aware Surrogate Science (PAS)

Learned dynamical surrogates are often evaluated on average error. That hides the
question that matters for scientific use: **where is the surrogate trustworthy,
and when should we spend exact computation instead?**

This repository is a small, reproducible research platform for that question. The
first testbed is elementary cellular automata (ECA): the exact rule is known, the
dynamics range from fixed points to universal computation, and every local
neighbourhood can be enumerated. The platform builds a **predictability atlas**
over all 256 rules, then tests **adaptive exact-oracle scheduling** on rules where
the learned surrogate fails.

The project is deliberately a research prototype. It is not a claim that a neural
network replaces a known simulator; it is a controlled study of finite
observations, extrapolation, uncertainty and compute allocation.

## Choosing the next experiment

[Interactive rule explorer](docs/delay/explorer.html) · [Methods and results](docs/experiments.md) · [Updated atlas](docs/atlas-v3/atlas.csv)

Try rule 90 in the offline explorer. Move the delay from zero to one step
and see whether learning the correct local update repairs an earlier mistake.
The atlas stores each learned rule, so every trajectory can be replayed
without training a network again.

For a population-density forecast, we compared three ways to choose missing
labels. With a cap of two new labels per rule, each policy bought 250 labels
across all 256 rules. Mean density RMSE over three test seeds was **0.069**
for expected variance reduction, **0.081** for frequency and **0.088** for
random selection. All policies enumerate possible futures in this experiment.
The comparison measures observation cost. It does not establish a speedup.

![Density prediction under label budgets](docs/design/design.png)

## What survives trajectory divergence?

The [Lorenz-96 study](docs/climate/README.md) compares two learned local laws
and persistence at six unseen forcing values over three paired seeds. At F = 10
the learned differential equation stayed within the spatial RMSE threshold
for 69 of 1,200 steps on average. Its late-window standard deviation was
4.33 versus 4.37 for the reference. The direct increment model became
nonfinite on all three seeds at both F = 9 and F = 10, explaining the gaps.

![Held-out forcing results](docs/climate/climate.png)

Run from a checkout with dependencies installed in PowerShell.

```powershell
$env:PYTHONPATH="src"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python -m pas climate --out runs/climate
python -m pas lorenz --device cpu --out runs/lorenz-v2
python -m pas hybrid --rules 4,90,110 --policies surrogate,cache,uncertainty,hybrid,exact --budgets 0,0.001,0.01,0.1 --out runs/hybrid-v2
```

### Protocol changes

- The neural Lorenz experiment now measures spatial RMSE averaged over
  forecasts, excludes time zero and logs training and rollout costs. RK4 is
  a numerical reference. A query advances the current predicted state by
  one step and cannot undo past errors.
- Both schedulers carry fractional credits forward and evaluate only selected
  reference transitions. Full test trajectories are generated separately for
  scoring. ECA hybrid allocates up to half the budget to whole states and
  spends the remainder on cells. Plots show allowed budgets. Use
  `oracle_fraction` and `oracle_queries` in the hybrid CSV for actual usage.
- The optional ECA `cache` policy seeds a table from training pairs, buys
  the most frequent unseen labels first and shares them across the batch.
  It falls back to the neural ensemble on unresolved patterns. At most eight
  new labels are needed for a stationary deterministic elementary rule.
  This stronger reuse assumption makes it a separate information-cost baseline.
- Atlas protocol 3 counts only inputs with observed targets and excludes
  time zero from rollout averages. Use a fresh directory for older protocols.
  The original ECA tables below and in [results](docs/results.md) remain
  historical. See [the new study](docs/experiments.md) for the rerun.

## What is implemented

- Exact ECA simulator with periodic or fixed boundaries.
- Rule symmetries and a complete Wolfram class table (24/192/26/14 rules).
- Static Boolean-rule features: Langton lambda, Walsh/Fourier spectrum by
  interaction degree, low-degree weight, ANF degree/sparsity, influence and
  average sensitivity.
- Exact dynamical features: activity, density, spatial entropy, gzip
  compressibility and damage-spreading slope.
- Sparse training data with a distribution-shifted dense test set.
- A small **local neural surrogate** (three shifted bit planes -> pointwise MLP)
  that learns a 3-input Boolean transition rule.
- An ensemble wrapper with disagreement, entropy and probability statistics.
- Autoregressive rollout metrics: exact and graded horizons, cell accuracy,
  one-step accuracy, rule-table recovery, density and entropy error.
- A 256-rule atlas runner with resumable CSV output and publication-style figures.
- Exact-oracle scheduling policies at fixed per-step budgets: surrogate, random,
  whole-state uncertainty, cell-level uncertainty, hybrid and exact.
- Tests and a CLI.

## Quick start

Windows PowerShell:

```powershell
$env:PYTHONPATH="src"
python -m pytest -q

# Full atlas (about 14 minutes on the RTX 4050 used for development)
python -m pas atlas --rules all --out runs/atlas-v3 --device cpu `
  --epochs 300 --hidden 32 `
  --train-ics 1 --val-ics 1 --train-steps 8 `
  --test-ics 16 --test-steps 64 `
  --p-train 0.1 --p-test 0.5 `
  --examples 0,30,90,110

# Re-render figures from an existing atlas
python -m pas figures --out runs/atlas-v3
python -m pas delay --atlas runs/atlas-v3 --out runs/delay
python -m pas design --out runs/design

# Hybrid oracle-budget experiment on ten representative rules
python -m pas hybrid `
  --rules 0,4,30,90,110,150,170,184,106,255 `
  --out runs/hybrid --members 5 --epochs 300
```

Or install the package and use the `pas` entry point:

```powershell
python -m pip install -e .
pas atlas --rules 0,30,90,110 --out runs/smoke --epochs 60
```

## Experimental protocol

For each rule:

1. Generate **one short training trajectory** (length 64, 8 steps) from a
   single-seed state. With multiple initial states, the mixture uses
   floor(n/2) Bernoulli(p=0.1) states and single seeds for the rest.
2. Generate validation trajectories from the same distribution.
3. Generate a **distribution-shifted test set** of dense Bernoulli(p=0.5)
   states, plus an IID test set from the sparse distribution.
4. Train a local surrogate to predict the next state from the exact local
   neighbourhood.
5. Roll the surrogate autoregressively for 64 steps from exact initial states.
6. Measure one-step accuracy, recovery of all 8 rule-table entries, exact and
   graded error horizons, and mean cell accuracy.

The surrogate sees the three bits `(left, centre, right)` as shifted planes and
passes them through a two-layer pointwise MLP. It is a learned local Boolean
function, not a recurrent sequence model. Raw bits (rather than one-hot
neighbourhoods) allow interpolation between observed local patterns, which is
what makes finite coverage scientifically interesting.

## Historical atlas results

Across the 256 rules:

| Quantity | Value |
|---|---:|
| Rules with complete local coverage | 118 / 256 |
| Rules with perfect learned rule table | 137 / 256 |
| Mean OOD rollout cell accuracy | 0.874 |
| Median OOD rollout cell accuracy | 1.000 |
| Spearman(coverage, OOD accuracy) | 0.72 |

Rules with all eight local neighbourhoods observed are recovered essentially
perfectly. For incomplete-coverage rules, the interesting variation appears.
Conditional on incomplete coverage, higher activity is harder:

| Feature (partial-coverage rules, n=138) | Spearman with OOD accuracy |
|---|---:|
| Langton lambda | -0.40 |
| Spatial entropy | -0.34 |
| Average sensitivity | -0.33 |
| Activity | -0.27 |
| Low-degree Fourier weight | +0.21 |

These are univariate associations, not causal effects. They are consistent with
the idea that rules with more active, higher-sensitivity local functions are
harder to extrapolate from a finite sample. The low-degree Fourier hypothesis is
directionally supported but weaker than the dynamical-activity signal here.

The rule-table heatmap shows where the surrogate is exact and where it is not:

![Atlas heatmap](docs/figures/atlas_heatmap.png)

Example rollouts make the failure mode concrete. Rule 30 is recovered; rule 90,
trained with only 62.5% local coverage, produces a qualitatively wrong space-time
diagram.

![Exact vs surrogate rollouts](docs/figures/atlas_examples.png)

More figures: [class breakdown](docs/figures/atlas_class_horizons.png),
[spectral/entropy analysis](docs/figures/atlas_spectral_learnability.png),
[feature correlations](docs/figures/atlas_feature_correlations.png).

## Historical scheduler comparison

The hybrid experiment treats exact simulation as an expensive oracle with a
fixed per-step budget. Cell queries are counted individually; a whole-state
query costs `length` cell queries. Policies are compared on OOD rollouts from
five-member ensembles.

Hard rules where the surrogate baseline is below 95% accuracy: **4, 90, 106, 170,
184**. Mean rollout cell accuracy:

| Per-step budget | Surrogate | Random | Cell uncertainty | Hybrid | Whole-state uncertainty |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.615 | 0.615 | 0.615 | 0.615 | 0.615 |
| 0.05 | 0.615 | 0.631 | 0.640 | 0.640 | **0.654** |
| 0.10 | 0.615 | 0.634 | 0.649 | 0.657 | **0.677** |
| 0.20 | 0.615 | 0.641 | 0.686 | 0.697 | **0.702** |
| 0.40 | 0.615 | 0.659 | **0.815** | 0.772 | 0.775 |

At low and moderate budgets, querying the **whole state** for the most uncertain
samples is the most reliable policy. At a 40% budget, cell-level correction wins
on average because it can repair localized errors on rules such as 4 and 170.

The per-rule curves show why no single scheduler dominates:

![Hybrid curves](docs/figures/hybrid_curves.png)

![Hybrid summary](docs/figures/hybrid_summary.png)

- Rule 4 and rule 170: cell-level exact updates are extremely effective; by a
  40% budget they recover almost all achievable accuracy.
- Rule 90: cell-level updates *hurt* at low budgets. An exact update for one cell
  uses the current neighbourhood, and that neighbourhood may already contain
  surrogate errors. Whole-state queries are safer.
- Rule 184 and rule 106: errors are dense and spatially mixed, so localized
  exact correction gives little benefit; whole-state uncertainty is better.
- Rules 0, 30, 110, 150 and 255: the surrogate is already exact, so oracle
  queries only waste computation.

This suggests a practical rule: **use whole-state uncertainty for a safe fallback,
and use cell-level correction only when disagreement is localized and the budget
is large enough to repair entire neighbourhoods.** That is the next algorithmic
step, not a finished solution.

## Repository layout

```
src/pas/
  eca.py        exact simulator, rule tables, symmetries
  classes.py    complete Wolfram classification
  features.py   Boolean/Fourier/ANF and exact dynamical descriptors
  data.py       sparse trajectories, splits, coverage
  models.py     local surrogate, ensembles, persistence baseline
  train.py      training loops and early stopping
  rollout.py    autoregressive rollouts and metrics
  atlas.py      all-rule experiment and resumable CSV runner
  hybrid.py     exact-oracle scheduling policies and budget accounting
  plotting.py   atlas and hybrid figures
  cli.py        `python -m pas` / `pas` entry point
tests/          fast unit and integration tests
docs/
  research.md   literature, hypotheses and design rationale
  results.md    detailed results, tables and limitations
  data/         atlas.csv, hybrid.csv and run configurations
  figures/      generated figures
runs/           local experiment outputs (ignored)
```

## Reproducibility

- Tested with Python 3.13.3, torch 2.7.1+cu118, CUDA on an RTX 4050 Laptop GPU.
- CPU execution works; CUDA is used automatically when available.
- All seeds are fixed in `DataConfig.seed` and `TrainConfig.seed`.
- Atlas training uses one trajectory per rule, eight steps, 300 epochs, hidden
  width 32, batch size 512, AdamW, BCE-with-logits, early stopping.
- Hybrid experiments use five independently trained members, with bootstrap
  resampling for members 1-4.
- `runs/` is ignored; the curated CSVs and figures used in the documents are in
  `docs/data/` and `docs/figures/`.

## Research context

- Gilpin, W. (2023). "Model scale versus domain knowledge in statistical
  forecasting of chaotic systems." *Physical Review Research* 5, 043252.
  https://doi.org/10.1103/PhysRevResearch.5.043252
- Disselhoff & Wand (2026). "Probing the Inductive Bias of Neural Networks
  through Learning Random Cellular Automata." ICML 2026.
  https://icml.cc/virtual/2026/poster/60892
- "Learning missing physics from legacy simulators with alternating neural
  integrators." *Nature Communications* (2026).
  https://www.nature.com/articles/s41467-026-74002-2
- Martinez, G. J. (2013). "A Note on Elementary Cellular Automata
  Classification." arXiv:1306.5577. https://arxiv.org/abs/1306.5577
- Wolfram MathWorld, "Elementary Cellular Automaton."
  https://mathworld.wolfram.com/ElementaryCellularAutomaton.html

See [docs/research.md](docs/research.md) for the longer literature review and
[docs/results.md](docs/results.md) for detailed results and threats to validity.

## What this does not show

- It does not establish that Wolfram class or Fourier degree *causes*
  predictability. Coverage and class are confounded by which patterns a
  trajectory visits.
- It does not solve general hybrid simulation. ECA exact updates are cheap; this
  is a methodological testbed for scheduling, not a performance claim about a
  real expensive simulator.
- The 5% cell-error horizon is coarse. Mean cell accuracy and one-step accuracy
  are more informative.
- The current surrogate is small and intentionally data-limited. A larger model
  with more observations would make most rules exact and remove the phenomenon
  being studied.

## Next steps

1. **Controlled leave-one-pattern-out experiment**: hold out one local
   neighbourhood per rule and measure extrapolation directly, separating
   coverage from function complexity.
2. **Locality-aware scheduler**: estimate whether errors are spatially clustered;
   choose whole-state queries when they are not, and cell-level repair when they
   are.
3. **Calibrated uncertainty**: compare ensemble disagreement with predictive
   calibration and with an explicit coverage/novelty score.
4. **Continuous testbed**: measure sensitivity to sampling interval and noise
   in the Lorenz-96 forcing sweep.
5. **Search/self-reproduction demo**: use the surrogate to propose rules or
   initial conditions, then verify candidates with the exact simulator under a
   fixed oracle budget.

## License

Apache License 2.0. See [LICENSE](LICENSE).
