# Conditional survival in a Weibull mixture

Code and numerical results for *Conditional survival beyond an administrative cutoff in a Weibull mixture with informative label missingness*.

The study compares complete-label censored analysis (CC) and joint analysis (J) for the conditional survival probability at a specified horizon beyond the cutoff. An asymptotic relative efficiency (ARE) above one favours J at equal sample size. At equal expected expenditure the comparison uses ARE divided by the ratio of expected unit costs, J to CC.

## Results

Open the [results directory](results/) after extracting the ZIP. Table 1 in the paper defines the records used by CC and J. Table 2 defines the six coordinates for the population and study design. The numerical tables begin with Table 3.

| Result in the paper | Files |
| --- | --- |
| Table 3. Label-price and overhead thresholds | [Table 3](results/table3.csv) |
| Table 4. Relative efficiency, conditional survival and overhead thresholds | [Table 4A](results/table4a.csv), [Table 4B](results/table4b.csv) |
| Supplementary tables. Class-specific survival and the information decomposition | [Table S1](results/table_s1.csv), [Table S2](results/table_s2.csv) |
| Main figures (journal layout) | [Figure 1. Mechanism gain and label losses](results/figures/Fig1.pdf) · [Figure 2. Efficiency profiles through P and R](results/figures/Fig2.pdf) · [Figure 3. Efficiency crossings and changes in net gain](results/figures/Fig3.pdf) |
| Supplementary figures | [Figure S1. Class-1 proportion and cumulative-hazard multiplier profiles](results/figures/FigS1.pdf) · [Figure S2. Yarn conditional survival and bootstrap overhead thresholds](results/figures/FigS2.pdf) |
| Efficiency profiles | [Crossings](results/profile_crossings.csv), [Section 4.3 horizon reversal](results/horizon_reversal.csv), [figure coordinates](results/figures/figure_values.json.gz) |
| Yarn calibration and sensitivity | [Fitted parameters](results/calibration.json), [population summary](results/yarn_summary.json), [alternative settings](results/yarn_sensitivity.csv), [weak mechanism strengths](results/yarn_weak_strength.csv) |
| Within-group bootstrap | [Summary](results/bootstrap_summary.json), [1,000 refits](results/bootstrap_draws.csv), [27 settings per refit](results/bootstrap_grid.csv) |

In Table 3, thresholds are fractions of the expected CC unit cost (e.g. 0.1445 means 14.45%). Table 4B's `min_overhead_pct` is already a percentage. The bootstrap column `common_sM_threshold` is a fraction. In Table S1, the empirical survival fraction for each length group is the `end` count divided by the `cutoff` count.

For the yarn example with an assumed 71% missing-label rate in the abstract, select `cutoff=85`, `h=35`, `gamma=0.71` and `strength=3` in [the sensitivity results](results/yarn_sensitivity.csv). The two columns starting with `J_MSE_change_pct` give the percentage change in first-order MSE from CC to J at equal sample size and equal expected expenditure. Positive values mean higher MSE under J. The budget calculation uses a label price of 20% of the CC unit cost and zero overhead.

The [bootstrap summary](results/bootstrap_summary.json) uses one refitted population per draw. For the 71% example, `equal_size_then_equal_budget["CC/J"]` counts draws favouring CC at equal sample size and J at equal expected expenditure. For the separate 27-setting grid, `adverse_frequency_wilson95_pct` gives 95% Wilson intervals for the frequency of draws with at least one setting favouring CC under each comparison. The threshold percentiles describe the distribution of the common overhead threshold across refitted populations.

## Reproduce the results

The package requires Python 3.11 or later. The supplied results were generated with Python 3.12.4 and the dependency versions in `requirements.txt`. To reproduce this environment, use Python 3.12. Open a terminal in the extracted folder containing `reproduce.py`.

To use a fresh environment, run `python -m venv .venv`. In the commands below, replace `python` with `.\.venv\Scripts\python.exe` on Windows or `./.venv/bin/python` on macOS and Linux.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python reproduce.py --workers 4
```

The first run downloads the yarn data from a fixed SMRD revision. For offline use, replace the last command with `python reproduce.py --source /path/to/piccioto.RData --workers 4`. The script fits the lifetime model, calculates the population comparisons, refits the 1,000 resamples and regenerates the tables and figures in `results/`. [Data sources and resampling design](DATA_SOURCES.md)

After installation, `python -m weibull_efficiency.check` checks the supplied table values, selected text results and bootstrap outputs against the published values and reference files. This command can be run offline without fitting the model again.

### Run a single part

After installation, run the data command once before computing the yarn tables or bootstrap.

```sh
python -m weibull_efficiency.data
python -m weibull_efficiency.analysis --data data/piccioto.csv
python -m weibull_efficiency.check --tables-only
```

```sh
python -m weibull_efficiency.bootstrap --data data/piccioto.csv --indices data/bootstrap_indices.npz --workers 4
python -m weibull_efficiency.check
```

To draw the figures from stored plotting values, run `python -m weibull_efficiency.figures`. To calculate the values again from the model, use the command below after running the bootstrap. Append `--figures Fig1` to recompute Figure 1 alone. Its coordinates are saved in `figure_values_Fig1.json.gz`.

```sh
python -m weibull_efficiency.figures --recompute --bootstrap-grid results/bootstrap_grid.csv
```

### Numerical integration in Supplement S4.2

Run `python -m weibull_efficiency.quadrature` to compare successive integration rules on the Section 4 profiles, including those in Figure S1. The [quadrature results](results/quadrature.json) give the largest relative difference for each of the four coefficients $V_e$ and the largest absolute difference for log ARE and each of the four decomposition quantities, with the settings where they occur.

### Read the source

`model.py` constructs the expected information in canonical coordinates. Its arguments `rho` and `alpha` correspond to the initial missing-label rate γ and mechanism strength −ξ₁ in the paper. `physical.py` implements the calculation in physical time. `calibration.py` fits the common-shape model, and `profiles.py` locates crossings. The observation schemes A and B in the information code are intermediate steps in the decomposition in Supplement S2.
