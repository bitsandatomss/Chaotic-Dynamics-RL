# What survives trajectory divergence?

The forcing sweep measures two different abilities. A model can track the state from a new initial condition. It can also produce a realistic distribution of states long after the trajectories separate. We evaluate these abilities separately on the same autonomous forecasts.

![Held-out forcing sweep](climate.png)

**Read the gaps.** The orange line ends at F = 7 on both statistical panels because all six direct increment forecasts at F = 9 and 10 became nonfinite. The first panel still counts their valid prefixes. Lines connect discrete experiments. They do not locate bifurcations.

## Paired benchmark

Each seed generates one trajectory per forcing value on a periodic lattice of 40 sites. The reference uses float64 RK4 with a step of 0.025. Discard 400 spin-up steps before fitting or forecasting. Training uses 300 further steps each at F = 4, 6 and 8. Testing uses independent starts, a separate random stream and 1,200 forecast steps per forcing. Each method receives the identical initial frame and known forcing. No method gets later observations.

The two fitted laws share weights across sites. Both use the ordered variables (left two, left one, center, right one, forcing), a constant, and all quadratic products including squares. The 21 coefficients in [study.json](study.json) follow constant, linear, then row-major upper triangle order. Fit with ridge penalty 0.00001 on all coefficients, including the intercept.

- **Persistence** repeats the first state.
- **Increment** regresses the observed change over one sample interval and adds that prediction to the current state.
- **Field** regresses centered finite differences at interior times and applies RK4 to the learned derivative. The true derivative is never a training target. Locality and the choice of polynomial degree give this model an important advantage since the reference vector field lies in its hypothesis class. A finite-time flow map generally has more complex dependencies.

The polynomial baseline draws on [Gauthier et al. on nonlinear autoregression](https://arxiv.org/abs/2106.07688). We use the present state without delay taps. The known forcing input follows the motivation of [parameter-aware forecasting](https://pubmed.ncbi.nlm.nih.gov/39425425/). [Huang et al.](https://arxiv.org/abs/2607.00391) study fitting transfer statistics. Here the statistical diagnostics are strictly for evaluation.

## Findings

| Held-out F | Field valid steps, mean ± SD | Increment valid steps | Field W1 | Persistence W1 | Field spectrum TV |
|---:|---:|---:|---:|---:|---:|
| 2 | 1200 ± 0 | 969 | .004 | .076 | .001 |
| 3 | 1200 ± 0 | 562 | .010 | .133 | .026 |
| 5 | 185 ± 12 | 74 | .060 | .361 | .193 |
| 7 | 117 ± 24 | 40 | .091 | .462 | .097 |
| 9 | 81 ± 16 | 19 | .104 | .663 | .074 |
| 10 | 69 ± 13 | 16 | .110 | .562 | .093 |

The largest field spectrum discrepancy occurs at F = 5 despite its relatively small marginal error. At F = 10 the learned field gives a late-window standard deviation of 4.33 versus 4.37 for RK4. The marginal distance is about one fifth of persistence's. This is evidence for approximate statistical fidelity on this finite experiment. Matching a marginal cannot establish equivalent dynamics.

- Valid steps count the consecutive forecasts before spatial RMSE first exceeds 1 or becomes nonfinite. The common initial frame is excluded. A result of 1,200 is right-censored.
- Statistics use the final 600 forecasts. W1 averages absolute differences of sorted, pooled site values in state units. Spectrum TV is half the L1 distance between normalized time-averaged spatial power spectra, including the zero mode.
- Tail error compares exceedance frequencies at the reference window's empirical 99th percentile. It measures frequency bias only. Event timing and advance warning remain untested.
- [Trials](trials.csv) retain every seed. [Summary](summary.csv) reports sample dispersion and failure counts. Missing statistics indicate failed forecasts or undefined sample SD. Three seeds give descriptive evidence only. Correlated sites and times are not independent replications.
- [Timings](timings.csv) separate fit and rollout. The shared data and reference columns repeat once per model and should be counted once per seed. Reference timing includes spin-up. These single-pass CPU measurements do not establish speedup.

## Reproduce

From the project root after installation, run the following in PowerShell.

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
pas climate --out runs/climate
```

For a step-size sensitivity check at the same physical duration, use `pas climate --dt 0.0125 --spinup 800 --train-steps 600 --steps 2400 --out runs/half-step`. Compare horizons multiplied by the step size. This also changes the temporal sampling of the training set. Keep the original sweep separate.
