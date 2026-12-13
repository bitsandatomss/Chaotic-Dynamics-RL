# Detailed results

This document records the full experimental outputs for the predictability-atlas
and hybrid-oracle-scheduling experiments, plus the interpretation and
limitations. Source CSVs are in `docs/data/` and figures in `docs/figures/`.

## Contents

1. [Setup](#setup)
2. [Atlas results](#atlas-results)
3. [Hybrid scheduler results](#hybrid-scheduler-results)
4. [Per-rule case studies](#per-rule-case-studies)
5. [Figures](#figures)
6. [Reproducibility commands](#reproducibility-commands)
7. [Limitations](#limitations)

## Setup

- Machine: Windows, Python 3.13.3, torch 2.7.1+cu118, CUDA on an RTX 4050
  Laptop GPU (6141 MiB).
- ECA boundary: periodic.
- Surrogate: two-layer pointwise MLP over shifted `(left, centre, right)` bit
  planes, hidden width 32, AdamW (lr 3e-3, weight decay 1e-4), BCE-with-logits,
  early stopping.
- Ensemble: 5 independently trained members, bootstrap resampling for members
  1-4. Point prediction uses majority vote.

### Atlas protocol (sparse training)

For each rule:

1. One training trajectory, length 64, 8 steps.
2. Training initial states: half Bernoulli(p=0.1), half single-seed states.
3. Validation: same sparse distribution.
4. Test: dense Bernoulli(p=0.5), 64 steps (distribution shifted).
5. IID test: sparse distribution, 64 steps (same distribution as training).
6. Metrics: one-step accuracy, all-8 rule-table recovery, exact and graded
   (5% cell-error) horizons, mean cell accuracy, density/entropy error.

### Hybrid protocol (exact-oracle budget)

Exact simulation is treated as an expensive oracle with a per-step cell-query
budget. A whole-state query costs `length` cell queries. Policies:

- `surrogate`: never query.
- `random`: random cells.
- `uncertainty`: whole state for the samples with largest ensemble
  disagreement (mean per-cell standard deviation).
- `cell_uncertainty`: individual cells with largest disagreement.
- `hybrid`: half budget whole-state, half budget cell-level.
- `exact`: all cells.

Policies are compared at the same nominal per-step budget; realised oracle
fractions are recorded.

## Atlas results

### Data

`docs/data/atlas.csv` (256 rules × 60 metrics), config in
`docs/data/atlas_config.json`.

| Quantity | Value |
|---|---:|
| Rules with complete local coverage (8/8 patterns) | 118 / 256 |
| Rules with incomplete local coverage | 138 / 256 |
| Rules with perfect learned rule table | 137 / 256 |
| Rules with perfect one-step accuracy | 137 / 256 |
| Mean OOD rollout cell accuracy | 0.874 |
| Median OOD rollout cell accuracy | 1.000 |
| Mean IID rollout cell accuracy | ~0.99 |
| Spearman(coverage, OOD cell accuracy) | 0.72 |

### Main finding

Coverage dominates extrapolation. Rules with all eight local neighbourhoods
observed are recovered essentially perfectly. Failures concentrate among the
138 incomplete-coverage rules.

Conditional on incomplete coverage (n=138), univariate Spearman associations
with OOD mean cell accuracy:

| Feature | Correlation |
|---|---:|
| Langton lambda | -0.40 |
| Spatial entropy | -0.34 |
| Average sensitivity | -0.33 |
| Activity (flip rate) | -0.27 |
| Compressibility | -0.20 |
| Low-degree Fourier weight (W0+W1) | +0.21 |

These are correlational, not causal. They are consistent with the spectral /
Junta hypothesis (simpler functions extrapolate better), but dynamical
activity/entropy are stronger predictors here than Fourier degree alone.

### Class breakdown (incomplete-coverage rules only)

Restricting to incomplete-coverage rules removes the confounding that
class-IV rules tend to visit more patterns.

| Class | n | Mean OOD cell accuracy | Mean one-step accuracy | Mean rule-table recovery |
|---|---:|---:|---:|---:|
| I | 19 | 0.896 | 0.892 | 0.816 |
| II | 109 | 0.767 | 0.874 | 0.815 |
| III | 8 | 0.717 | 0.860 | 0.828 |
| IV | 2 | 0.549 | 0.690 | 0.688 |

Class IV is only two rules here, so that estimate is not reliable. The broader
pattern is that incomplete-coverage rules of all classes span exact recovery to
complete failure; class is not a sufficient predictor.

### Notable cases

- Rules with coverage 0.5 (four patterns seen, four unseen) that extrapolate
  perfectly: 0, 4, 10, 16. These are low-complexity rules whose unseen values
  are inferable from shared raw-bit features.
- Coverage-0.5 rules that fail badly: 202 (~0.35 mean accuracy), 248 (~0.16),
  234, 216, 236 (~0.47). These are chaotic/complex rules whose missing patterns
  matter.
- Rule 90 (coverage 0.625): one-step accuracy 0.88 but rollout accuracy
  collapses (mean ~0.64 in hybrid, horizon 0) — one-step fit does not imply
  rollout fidelity under distribution shift.

Figures: `atlas_coverage_vs_accuracy.png`, `atlas_class_horizons.png`,
`atlas_spectral_learnability.png`, `atlas_feature_correlations.png`,
`atlas_heatmap.png`, `atlas_examples.png`.

## Hybrid scheduler results

### Data

`docs/data/hybrid.csv`, config in `docs/data/hybrid_config.json`.

Rules used: 0, 4, 30, 90, 110, 150, 170, 184, 106, 255. Five-member ensemble,
300 epochs, OOD dense test, 64 rollout steps.

Hard rules (surrogate baseline < 95%): **4, 90, 106, 170, 184**.
Surrogate-only mean accuracy on hard rules: **0.615**.

Mean OOD cell accuracy on hard rules:

| Nominal budget | Surrogate | Random | Cell uncertainty | Hybrid | Whole-state uncertainty | Exact |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.615 | 0.615 | 0.615 | 0.615 | 0.615 | — |
| 0.05 | 0.615 | 0.631 | 0.640 | 0.640 | **0.654** | — |
| 0.10 | 0.615 | 0.634 | 0.649 | 0.657 | **0.677** | — |
| 0.20 | 0.615 | 0.641 | 0.686 | 0.697 | **0.702** | — |
| 0.40 | 0.615 | 0.659 | **0.815** | 0.772 | 0.775 | 1.000 |
| 1.00 | — | — | — | — | — | 1.000 |

Notes on realised vs nominal budget: whole-state uncertainty with 16 test
samples rounds a nominal 10% budget to 12.5% (2/16 samples). Realised fractions
are recorded in the CSV.

### Interpretation

**Low and moderate budgets:** whole-state uncertainty is the most reliable
policy. Querying the entire state for the most uncertain samples avoids the
"exact update for wrong neighbourhood" problem.

**High budget (40%):** cell-level uncertainty wins on average because rules 4
and 170 benefit enormously from localized exact repair (cell_uncertainty reaches
1.0 and 0.987 respectively). But cell-level repair is rule-dependent: on rule
90 it *hurts* at low budgets (0.581 vs surrogate 0.640 at 10%), because exact
cell updates use surrogate-corrupted neighbours. On rules 184 and 106, errors
are dense and spatially mixed, so cell-level correction gives almost no benefit;
whole-state uncertainty is clearly better there.

**Easy rules** (0, 30, 110, 150, 255): the surrogate is already exact; any
oracle budget is wasted.

Practical takeaway: use whole-state uncertainty as a safe default fallback, and
only use cell-level repair when disagreement is spatially localized and the
budget is large enough to fix whole neighbourhoods. That requires an additional
error-locality estimate, which is future work (see docs/research.md).

Figures: `hybrid_curves.png`, `hybrid_summary.png`.

## Per-rule case studies

| Rule | Class | Coverage | Surrogate acc. | Best low-budget policy | Notes |
|---|---:|---:|---:|---|---|
| 0 | I | 0.50 | 1.000 | any (already exact) | Fixed point; no oracle needed |
| 4 | II | 0.50 | 0.750 | cell_uncertainty | Cell repair reaches 1.0 at 40% |
| 30 | III | 1.00 | 1.000 | any | Full coverage; exact recovery |
| 90 | III | 0.625 | 0.640 | uncertainty | Cell repair hurts at low budget |
| 110 | IV | 1.00 | 1.000 | any | Full coverage; exact recovery |
| 150 | III | 1.00 | 1.000 | any | Full coverage; exact recovery |
| 170 | II | 0.50 | 0.592 | cell_uncertainty | Cell repair reaches 0.987 at 40% |
| 184 | II | 0.50 | 0.545 | uncertainty | Dense errors; cell repair useless |
| 106 | IV | 0.50 | 0.546 | uncertainty | Mixed errors; uncertainty better |
| 255 | I | 0.625 | 1.000 | any | Constant; exact extrapolation |

## Figures

| Figure | Location | What it shows |
|---|---|---|
| Coverage vs accuracy | `docs/figures/atlas_coverage_vs_accuracy.png` | Coverage is the dominant limit; OOD vs IID |
| Class breakdown | `docs/figures/atlas_class_horizons.png` | Extrapolation by class, incomplete coverage only |
| Spectral / entropy | `docs/figures/atlas_spectral_learnability.png` | Simpler/calmer rules extrapolate better (conditional) |
| Feature correlations | `docs/figures/atlas_feature_correlations.png` | Spearman of static/dynamic features vs OOD accuracy |
| Rule heatmap | `docs/figures/atlas_heatmap.png` | Mean cell accuracy for all 256 rules |
| Example rollouts | `docs/figures/atlas_examples.png` | Exact vs surrogate for rules 0, 30, 90, 110 |
| Hybrid curves | `docs/figures/hybrid_curves.png` | Accuracy vs budget per rule |
| Hybrid summary | `docs/figures/hybrid_summary.png` | Normalised gain over surrogate; heatmap at ~10% budget |

## Reproducibility commands

Windows PowerShell, from the repository root:

```powershell
$env:PYTHONPATH="src"

# Unit tests
python -m pytest -q

# Full 256-rule atlas (~14 minutes on the development RTX 4050)
python -m pas atlas --rules all --out runs/atlas `
  --epochs 300 --hidden 32 `
  --train-ics 1 --val-ics 1 --train-steps 8 `
  --test-ics 16 --test-steps 64 `
  --p-train 0.1 --p-test 0.5 `
  --examples 0,30,90,110

# Re-render atlas figures
python -m pas figures --out runs/atlas

# Hybrid experiment on ten representative rules
python -m pas hybrid `
  --rules 0,4,30,90,110,150,170,184,106,255 `
  --out runs/hybrid --members 5 --epochs 300
```

Or install the package:

```powershell
python -m pip install -e .
pas atlas --rules all --out runs/atlas
pas hybrid --rules 0,4,30,90,110,150,170,184,106,255 --out runs/hybrid
```

Curated outputs are committed under `docs/data/` and `docs/figures/`;
`runs/` is ignored by `.gitignore`.

## Limitations

- Coverage, Wolfram class and dynamical features are confounded; class
  advantages in the raw atlas are largely coverage effects.
- One training seed per rule in the atlas; training-seed variance is not
  quantified.
- Horizons are bimodal in this regime; mean cell accuracy is more informative
  than a single threshold.
- ECA exact updates are cheap and local; results do not transfer directly to a
  continuous system with an expensive integrator.
- The surrogate is small and deliberately data-limited; more observations or a
  larger model would make most rules exact and remove the phenomenon under
  study.
