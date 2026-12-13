# Which observation is worth buying?

Two experiments isolate **which label to ask for** and **when the answer arrives**. Each elementary cellular automaton has eight possible local inputs. A query reveals one deterministic output bit, reusable across all cells, states and future steps for that rule. Both experiments use 64-site rings, eight training transitions from one isolated live cell, and 64-step forecasts from batches of 16 dense random states. All 256 rules receive equal weight. Test seeds 0, 1 and 2 change the initial states. They share training data and the same fitted neural model for each rule.

## Choosing labels for a population forecast

![Density forecasting experiment](design/design.png)

| Cap per rule | Total labels per seed | Random RMSE | Frequency RMSE | Variance RMSE |
|---:|---:|---:|---:|---:|
| 0 | 0 | .1185 | .1185 | .1185 |
| 1 | 138 | .1041 | .1039 | .0973 |
| 2 | 250 | .0881 | .0811 | .0691 |
| 3 | 346 | .0564 | .0354 | .0230 |
| 4 | 410 | 0 | 0 | 0 |

These are means of three seed-level RMSEs. With three extra labels allowed, variance selection gets below .03 on every seed while 64 rules remain unidentified. All three policies reach zero error when allowed four extra labels.

Suppose we want the fraction of live cells at each future time. Several different microscopic configurations can have the same density. The decision problem is to reduce expected squared error in the density forecast with a small number of extra observations.

1. Begin with a uniform prior over all 256 rules. Reject every rule inconsistent with any training transition. A training path revealing k distinct inputs leaves exactly 2^(8−k) compatible rules. This follows because every unobserved output bit can independently take either value without changing that path.
2. Forecast the entire density curve from each known test initial state under each candidate rule. Average the compatible forecasts. This is the conditional mean for the uniform prior.
3. Select one still-unknown input. **Random** draws uniformly, **frequency** picks the most common neighborhood in the initial test batch, and **variance** picks the bit that most reduces expected density MSE. Each unknown bit divides the candidates into equal halves. If their mean forecasts are a and b, its expected reduction is the mean of (a − b)² / 4 over times and samples.
4. Reveal the true bit, filter the candidates and repeat. The policy receives the surviving candidates and hypothetical forecasts. The hidden rule selects the observed answer and the evaluator scores the resulting prediction. No observed future test state is used in selection.

This is a greedy one-query optimum under the stated prior and loss. It need not be optimal for a sequence of queries. Equal gains use the lowest neighborhood code. Random choices share a seed across indistinguishable training histories.

The [summary](design/summary.csv) pools MSE over all rules before taking its square root for each test seed. Solved rules stay in the denominator with zero error after they stop querying. [Individual records](design/trials.csv) end when the rule is identified. The budget counts new labels in addition to training. The final cap of four suffices because every training trajectory exposes at least four inputs in this setup. Exhaustively computing 256 candidate forecasts costs 16,777,216 cell updates per seed, shared across all policies and possible hidden rules. See [timings](design/timings.csv). This is a small-system reference for label efficiency. Enumeration scales poorly with neighborhood size.

## Delaying the same labels

![Effect of delay](delay/delay.png)

The rerun recovered **137 of 256** complete rule tables. The neural model
averaged 87.22% cell accuracy on the original dense test batch. Reusing
known labels increased this to 87.90% without further observations.

With immediate access to the 410 missing labels across all rules, every
trajectory was exact by construction. Waiting one step reduced mean final
cell accuracy to **91.22%** across the three test seeds. In each seed, 143 rules
had perfect trajectories and 161 had perfect final states. Thus 18 rules
recovered after earlier errors and 95 still had at least one incorrect
final cell across the batch. The delay experiment has no state reset.

The [neural atlas](atlas-v3/atlas.csv) records a learned rule by evaluating the network at the center of each possible three-cell input. This is sufficient to reproduce its deterministic local predictions because all convolution kernels are pointwise after shifting the input. The replay checks the raw forecast accuracy against the atlas at its original test seed.

- **Neural** applies the compiled network decisions without any correction.
- **Memory** overrides the network on every observed training input.
- **Delay d** uses memory for d steps and then obtains every missing rule bit at once. It continues from the state already predicted. No reference state is supplied. Each delay condition buys exactly the same labels for a given rule.

The shaded bands show the range over test seeds. An exact final state means every cell in all 16 samples is correct. An exact path requires this at every forecast step. A trajectory can rejoin the reference after an earlier mistake. Post-answer accuracy is measured over different numbers of steps as the delay changes. Compare final accuracy at a common horizon.

[Explore a single trajectory](delay/explorer.html) · [Per-rule trials](delay/trials.csv) · [Aggregates](delay/summary.csv) · [Atlas hash and configuration](delay/experiment.json)

## A finite-size effect in rule 90

The network learned rule 18 from five observed inputs. When the remaining
three labels arrived after step one, the 64-site experiment ended with a
perfect state despite trajectory errors. To check whether this generalizes,
we kept the learned tables, training support and 64-step horizon fixed, and
changed only the test ring length. For each seed we drew 16 states of width
129 and took common prefixes across widths. These batches differ from the
original delay experiment because the random draws are reshaped differently.

| Sites | Rule 90 mean cell accuracy | Final cell accuracy |
|---:|---:|---:|
| 63 | 53.66% | 75.66% |
| 64 | 76.99% | 100.00% |
| 65 | 53.46% | 75.58% |
| 96 | 52.82% | 50.17% |
| 127 | 52.26% | 46.19% |
| 128 | 52.19% | 39.58% |
| 129 | 52.40% | 48.77% |

There is an exact explanation. Rule 90 XORs the two neighboring cells.
Applying it twice cancels the two copies of the center bit, leaving the
XOR of cells two positions away. Repeated squaring gives shifts of ±32
after 32 updates. On a 64-site ring those positions coincide, so every
state becomes zero. Both the corrected forecast and the reference therefore
reach zero regardless of the first mistake. On a 128-site ring this
cancellation needs 64 correct updates. After a one-step delay only 63 remain.
This is why perfect final accuracy alone can give a misleading impression
of recovery.

[Width trials](widths/trials.csv) · [All-rule summary](widths/summary.csv)

## Run locally

```powershell
$env:PYTHONPATH="src"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python -m pas design --out runs/design
python -m pas atlas --rules all --device cpu --out runs/atlas-v3 --save-every 32
python -m pas delay --atlas runs/atlas-v3 --out runs/delay
python -m pas.widths --atlas runs/atlas-v3 --out runs/widths
node tests/check_explorer.mjs runs/delay/explorer.html
```

To replay the saved models immediately use `python -m pas delay --atlas docs/atlas-v3 --out runs/delay`. The optional Node check evaluates the embedded simulation logic against the exported neural accuracies. The explorer runs offline in a browser. For shorter atlases choose delays smaller than the number of forecast steps and include zero.
