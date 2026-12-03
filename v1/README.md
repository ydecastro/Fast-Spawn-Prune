# First version of the paper: companion material

This folder holds the notebooks, figures and saved results of the first version of the paper ([arXiv:2605.19784v1](https://arxiv.org/abs/2605.19784v1)). The second version, which the root of the repository follows, has a new numerical section and does not report these runs any more. The git tag `v1` gives the repository as it was for the first version.

The notebooks of this folder use a birth and death rule, the *companion rule*, which differs from Algorithm 1 of the paper. It is a heuristic: the theorems of the paper do not cover it. [`companion_rule.ipynb`](companion_rule.ipynb) writes it out and compares it with Algorithm 1.

Their section numbers are those of the first version: Sections 4.1 to 4.3 there correspond to Section 4.4 of the second version.

## Notebooks

| Notebook | Purpose | Budget |
|---|---|---|
| [`companion_rule.ipynb`](companion_rule.ipynb) | Added with the second version: the companion rule, its comparison with Algorithm 1, the figures and tables of the first version (as PNG, from `figures_png/`), and a light demo. Stored with its outputs. | a few minutes |
| [`section4_companion.ipynb`](section4_companion.ipynb) | Companion notebook of the first version, unchanged. Its figures are embedded as PDF frames and do not show on GitHub; `companion_rule.ipynb` shows them as PNG. | ~2-3 min |
| [`experiments_fastpart_gmm_fixed_covariance.ipynb`](experiments_fastpart_gmm_fixed_covariance.ipynb) | Full-budget Gaussian mixture experiment (Section 4.1 of the first version). Writes a `results_gmm_fixed_cov_*` directory. | ~10-20 min |
| [`big_experiment_fastpart_gmm_fixed_covariance.ipynb`](big_experiment_fastpart_gmm_fixed_covariance.ipynb) | Long-running Gaussian mixture variant ($T_{\mathrm{sto}}=10^{6}$, $K=25$, $R=30$). | hours |
| [`experiments_fastpart_nn_california.ipynb`](experiments_fastpart_nn_california.ipynb) | Full-budget California Housing experiment (Section 4.2 of the first version). Writes a `results_nn_california_*` directory. | ~30-60 min |

Run them from this folder, with the requirements of the root of the repository (`pip install -r ../requirements.txt`). `companion_rule.ipynb` imports `nb_helpers.py` from the root.

## Saved results and figures

`section4_companion.ipynb` loads figures from two timestamped directories:

- `results_gmm_fixed_cov_20260305_115544/` is a larger Gaussian mixture run (n = 100,000, 25 initial particles, 10^6 stochastic iterations). It is not the run of the first version of the paper, whose figures and table come from two runs of `experiments_fastpart_gmm_fixed_covariance.ipynb` with n = 30,000 (same parameters and same final results; only the times differ): run `20260303_163751` for `fig3*` (loss, birth and death events) and run `20260303_223824` for `fig4*` (final positions) and the table of results. These two runs are not in the repository; the figure files used in the paper are in [`figures/`](figures/).
- `results_nn_california_20260303_171130/` is the source of `fig1*` (baselines without birth and death) and `fig2*` (curves with birth and death), and of the table of results of the network. It also contains the panels `fig3*_dual_cert_*`, `fig4*_weights_*` and `fig5*_pos_*`, which are not in the paper; `companion_rule.ipynb` shows them as diagnostics.

To regenerate a snapshot at the full budget, run the corresponding experiment notebook end to end; it writes a new `results_*` directory next to itself with a fresh timestamp.

## Methods

| Method | Gradient | Birth and death |
|---|---|---|
| Full-batch CPGD | Exact | none |
| Stochastic CPGD | Mini-batch of size 256, constant steps | none |
| Full-batch CPGD + companion rule | Exact | Periodic: death of the largest score $2J'_\nu(t_j)/(\omega_jK(t_j,t_j))>5$, birth at the argmin of $J'_\nu$ over 1000 candidates if below a negative threshold |
| Stochastic CPGD + companion rule | Mini-batch of size 256, constant steps | Same rules with a positive birth threshold of the form $c\sqrt{\log m/m}$, $m=256$; decisions on the exact certificate |
