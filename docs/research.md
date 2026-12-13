# Research notes: predictability-aware surrogate science

## 1. Problem

A surrogate model can have low average one-step error and still be useless for a
long rollout. Conversely, a model that is wrong on a small fraction of local
inputs may produce a visually plausible but dynamically wrong trajectory. For
scientific use we need three things that are usually reported separately:

1. **Where** the surrogate is reliable (a map over systems, rules or regions of
   state space).
2. **Why** it fails (finite coverage, function complexity, error compounding,
   distribution shift).
3. **What to do** when it fails (spend exact computation adaptively rather than
   uniformly).

This project treats those as one experimental object: a predictability atlas
plus an exact-oracle scheduler.

## 2. Why elementary cellular automata

Elementary cellular automata (ECA) are a useful controlled testbed because:

- The exact local rule is a Boolean function of three inputs, so all eight
  neighbourhoods can be enumerated.
- The 256 rules span fixed points, periodic patterns, chaotic-looking dynamics
  and computationally universal behaviour (rule 110).
- Wolfram's four classes give an independent, if coarse, complexity label.
- Trajectories are cheap enough to run all 256 rules repeatedly.
- A local surrogate can be given exactly the same information as a cell: the
  left, centre and right bits.

ECA are not a substitute for a continuous chaotic system. They are a way to
isolate questions about local-rule learning, finite coverage and compounding
error before moving to a Lorenz-96 or reservoir testbed.

## 3. Literature anchors

### 3.1 Model scale versus domain knowledge

Gilpin (2023), *Model scale versus domain knowledge in statistical forecasting
of chaotic systems*, Phys. Rev. Research 5, 043252, compares a large collection
of forecasting methods across many chaotic systems and metrics. The central
lesson for this project is methodological: predictability is system-dependent and
metric-dependent, so a single average score is not enough. The atlas is a
response to that lesson: evaluate every rule, with several metrics, and preserve
the per-system variation.

https://doi.org/10.1103/PhysRevResearch.5.043252

### 3.2 Random cellular automata and inductive bias

Disselhoff & Wand (2026), *Probing the Inductive Bias of Neural Networks through
Learning Random Cellular Automata* (ICML 2026), studies when neural networks
learn random CA rules. The relevant hypothesis is that learnability depends on
the complexity of the target Boolean function, with circuit complexity and
Fourier/Junta structure as predictors. This project implements ECA analogues of
those descriptors:

- Walsh/Fourier weight by interaction degree;
- low-degree weight `W0 + W1`;
- algebraic normal form degree and sparsity;
- average sensitivity and per-input influence.

The observed atlas gives partial support: conditional on incomplete coverage,
low-degree weight is positively associated with extrapolation, while dynamical
activity, spatial entropy and average sensitivity are stronger negative
predictors. This is consistent with a complexity story, but the experiment is
observational over rules, not a controlled intervention on circuit complexity.

https://icml.cc/virtual/2026/poster/60892

### 3.3 Gray-box correction and alternating integrators

Wang et al. (2026), *Learning missing physics from legacy simulators with
alternating neural integrators*, Nature Communications, treats a trusted prior
simulator as a callable black box and alternates it with a learned residual
corrector. The design principle is operator splitting: keep the known physics,
learn only the discrepancy, and compose the two updates.

The hybrid scheduler here is a different but related idea. Instead of learning a
residual, it decides **when** to call the exact prior. Whole-state oracle queries
are a safe correction; cell-level queries are a local correction that can fail
when the surrounding state is already wrong. The ANI work motivates the broader
gray-box view: exact simulation and learned dynamics should be composed, not
treated as competitors.

https://doi.org/10.1038/s41467-026-74002-2

### 3.4 Wolfram classification

Martinez (2013), *A Note on Elementary Cellular Automata Classification*,
arXiv:1306.5577, provides a careful discussion of ECA classification and its
ambiguities. This project uses a representative-based table (88 representatives
expanded by mirror, complement and mirror-complement symmetries), not a claim
that every rule has an unambiguous class. The table is a covariate, not ground
truth about predictability.

https://arxiv.org/abs/1306.5577

Wolfram MathWorld, *Elementary Cellular Automaton*, is used for the standard rule
numbering and class descriptions.

https://mathworld.wolfram.com/ElementaryCellularAutomaton.html

## 4. Hypotheses

### H1: Coverage dominates extrapolation

If a local neighbourhood never appears in training, the surrogate has no direct
evidence for its output. The model may still extrapolate through shared raw-bit
features, but many rules should fail. The atlas tests this with sparse training
data and dense OOD test states.

**Result:** strongly supported. Coverage has Spearman rho 0.72 with OOD mean cell
accuracy; all 118 rules with complete coverage are recovered perfectly in this
setup, while failures concentrate among the 138 incomplete-coverage rules.

### H2: Conditional on coverage, simpler/calmer rules extrapolate better

Even with the same missing patterns, a low-complexity rule may be easier to infer
from its observed values. The relevant features are Fourier degree/low-degree
weight, ANF degree/sparsity, sensitivity and measured activity/entropy.

**Result:** partially supported. Among incomplete-coverage rules, the strongest
univariate associations with lower OOD accuracy are Langton lambda (-0.40),
spatial entropy (-0.34) and average sensitivity (-0.33). Low-degree Fourier
weight has a weaker positive association (+0.21). The result is correlational and
confounded by which particular patterns are missing.

### H3: Global uncertainty beats random oracle allocation

At a fixed per-step budget, querying the whole state for the samples with the
largest ensemble disagreement should outperform random queries, because
disagreement is a signal of epistemic uncertainty.

**Result:** supported at low and moderate budgets. On the five hard rules, the
mean OOD accuracy at a nominal 10% budget is 0.677 for whole-state uncertainty
versus 0.634 for random and 0.615 for the surrogate alone.

### H4: Cell-level correction only helps when errors are localized

An exact update for one cell uses the current neighbourhood. If neighbouring
cells are already wrong, the "exact" update is exact for the wrong input. Thus
cell-level correction should help only when errors are sparse/localized and the
budget is large enough to repair coherent regions.

**Result:** supported, with a clear non-monotonic pattern. Cell-level uncertainty
is worse than the surrogate on rule 90 at 10% budget (0.581 vs 0.640), but by 40%
it reaches 0.948. On rules 4 and 170 it is highly effective even at moderate
budgets. On rules 106 and 184, dense/mixed errors make cell-level repair nearly
useless; whole-state uncertainty is better.

## 5. Experimental design

### 5.1 Data regime

The training set is intentionally impoverished:

- length 64, periodic boundary;
- one training trajectory, eight steps;
- half Bernoulli(p=0.1) states, half single-seed states.

This yields a coverage distribution with 118 full-coverage rules and 138 partial
rules. The test set is dense Bernoulli(p=0.5), a distribution shift that visits
local patterns the training set may never have seen. An IID test set from the
sparse distribution separates "coverage failure" from "chaos under the training
distribution".

### 5.2 Surrogate

The model receives three shifted bit planes `(left, centre, right)` and applies a
two-layer pointwise MLP with hidden width 32. It is a learned 3-input Boolean
function. Raw bits are used instead of one-hot neighbourhoods because raw bits
share features across patterns; this is what makes finite-coverage extrapolation
interesting. A one-hot lookup table would assign arbitrary independent parameters
to unseen patterns.

Training uses BCE-with-logits, AdamW, batch size 512, learning rate 3e-3, weight
decay 1e-4 and early stopping. The atlas uses 300 epochs; in practice most rules
converge much earlier.

### 5.3 Metrics

- `one_step_accuracy`: next-state accuracy on all observed transitions.
- `rule_table_accuracy`: accuracy on all eight neighbourhoods, independent of
  trajectory coverage.
- `exact_horizon`: first step with any wrong cell.
- `error_horizon`: first step where more than 5% of cells are wrong.
- `cell_accuracy_mean`: mean cell accuracy over the whole rollout; more graded
  than the horizon.
- `density_mae`, `entropy_mae`: coarse dynamical statistics.
- `coverage`: fraction of the eight local patterns observed in training.

### 5.4 Hybrid scheduling

A policy is run step by step. At each step it may spend a per-step budget on
exact cell updates. A whole-state query costs `length` cell queries.

- `random`: random cells.
- `uncertainty`: whole state for the samples with largest mean ensemble standard
  deviation.
- `cell_uncertainty`: individual cells with largest standard deviation.
- `hybrid`: half the budget for whole states, half for cells.
- `exact`: all cells.
- `surrogate`: no oracle.

The realised oracle fraction is recorded, because with 16 test samples a nominal
10% whole-state budget rounds to 12.5% (one sample out of eight? in practice one
or two of sixteen).

## 6. What the results mean

The atlas and scheduler together suggest a three-regime picture:

1. **Covered and learnable**: the surrogate is exact; oracle calls are waste.
2. **Uncovered but low-complexity**: the surrogate often extrapolates correctly;
   a cheap uncertainty check is enough.
3. **Uncovered and complex/active**: the surrogate fails quickly; whole-state
   exact fallback is the robust choice. Cell-level repair only pays off when the
   error is spatially localized and the budget is sufficient to fix whole
   neighbourhoods.

This is more useful than a single "surrogate accuracy" number, and it directly
motivates a scheduler that uses both uncertainty and an estimate of error
locality.

## 7. Threats to validity

- **Confounding**: coverage, Wolfram class and dynamical features are correlated.
  Class IV rules tend to visit more patterns, so their apparent advantage in the
  raw atlas is mostly a coverage effect. The class figure therefore restricts to
  incomplete-coverage rules.
- **Single seed per rule**: the atlas is one training run per rule. The hybrid
  experiment uses five-member ensembles, but the atlas does not quantify
  training-seed variance.
- **Metric dependence**: horizons are bimodal in this regime; mean cell accuracy
  is more informative. Conclusions should not rely on a single threshold.
- **Small sample for class IV**: only two class IV rules have incomplete
  coverage, so the class comparison is not powered to estimate a class IV effect.
- **ECA-specific**: exact cell updates are cheap and local. A continuous system
  would require a different oracle cost model and a different notion of a "cell".
- **Observational feature analysis**: the feature correlations are over 256
  rules, not controlled interventions. They generate hypotheses, not causal
  claims.

## 8. Next experiments

1. **Leave-one-pattern-out**: for each rule, train on seven neighbourhoods and
   test the eighth. This removes coverage variation and isolates extrapolation.
2. **Coverage-matched sampling**: choose training states so that every rule sees
   the same set of patterns, then compare complexity features.
3. **Error-locality score**: measure the spatial clustering of ensemble
   disagreement and errors, and use it to switch between whole-state and
   cell-level queries.
4. **Calibration**: compare ensemble disagreement with held-out correctness and
   with a novelty/coverage score.
5. **Continuous testbed**: Lorenz-96 with an expensive RK4 oracle, where the
   surrogate is a neural one-step map and the scheduler decides when to
   integrate exactly.
6. **Search**: use the surrogate to propose candidate rules or initial
   conditions, then verify with the exact simulator under a fixed budget.
