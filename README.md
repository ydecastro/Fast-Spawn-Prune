# Fast Spawn&Prune (FS&P): companion code

Code of the numerical experiments of

> **Fast Spawn&Prune (FS&P): Global convergence of stochastic conic particle gradient descent via birth/death process**
> Yohann De Castro, Sébastien Gadat, Clément Marteau, [arXiv:2605.19784](https://arxiv.org/abs/2605.19784) (2026, second version).

The repository follows the second version of the paper: Figure 1 (one run of the algorithm in dimension 2) and Section 4 (deconvolution on the cube, comparison with FastPart at equal work, Gaussian mixture, two-layer ReLU network on California Housing).

The material of the first version of the paper (notebooks, figures, saved results) is in the folder [`v1/`](v1/). The first version is [arXiv:2605.19784v1](https://arxiv.org/abs/2605.19784v1); the git tag `v1` gives the repository as it was for it.

## Start here: `companion_v2.ipynb`

[`companion_v2.ipynb`](companion_v2.ipynb) is stored with its outputs, so it can be read on GitHub without running it. It

- states Algorithm 1 and reruns Figure 1;
- redraws Figures 3 to 6 and Table 1 from the saved histories of the runs of the paper ([`paper_data/`](paper_data/));
- gives the numbers of the Gaussian mixture and of the neural network;
- runs Algorithm 1 at a small budget on the three problems.

## Quick start

```bash
git clone https://github.com/ydecastro/Fast-Spawn-Prune
cd Fast-Spawn-Prune
pip install -r requirements.txt
jupyter lab
```

Open `companion_v2.ipynb` at the root of the repository and run all cells (a few minutes on a laptop CPU; the first run downloads California Housing through scikit-learn).

## Algorithm 1 in short

The paper minimizes the BLASSO objective $J(\nu)=\tfrac{1}{2}\|y-\Phi(\nu)\|_{\mathbb{H}}^{2}+\kappa\|\nu\|_{\mathrm{TV}}$ over finite positive measures. Iteration $k$ of Algorithm 1 uses two independent mini-batches of size $m_k$:

1. a stochastic conic particle gradient step on the weights and the positions (steps $\alpha$ and $\beta_k=\beta_0/k$);
2. one death draw and one birth draw: a particle $V$ of the swarm is removed if $\widehat{J'_\nu}(V)\ge0$ and $\omega_V\le\sqrt2\,\varepsilon_k$; a uniform candidate $U$ is born with mass $\varepsilon_k$ if $\widehat{J'_\nu}(U)\le c_a\sqrt{\log m_k/m_k}$.

The runs start from the empty swarm, $\nu_0=0$, with the horizon-free schedules $m_k=k$ and $\varepsilon_k=\min(\bar\varepsilon,1/\sqrt{k})$.

## Files

| File | Content |
|---|---|
| `companion_v2.ipynb`, `nb_helpers.py` | The notebook and its plotting helpers |
| `fsp_core.py` | Deconvolution problem, stochastic oracle, Algorithm 1 (`fsp`), FastPart from a grid (`fastpart_grid`), reference value with an a posteriori bound (`reference`) |
| `conf.py` | Centers of the three sources for d = 1..5 |
| `run_deconv.py` | Sections 4.1 to 4.3: reference, FS&P (5 seeds), FastPart at equal work (d <= 3) |
| `run_fastpart_hd.py` | FastPart for d = 4, 5 at work W (sigma = 0.1) |
| `sweep_steps.py` | Sensitivity to the constants (appendix table) |
| `run_gmm.py` | Gaussian mixture: data, model and helpers; its own methods (An, Bn, C) are not used in the paper |
| `gmm_reference.py` | Gaussian mixture: loss at nu = 0, optimal weights on the 25 true means, certificate on a grid (reference values of Section 4.4) |
| `run_gmm_alg1.py` | Gaussian mixture: Algorithm 1 from nu_0 = 0 with the cap of eps_k and c_a as arguments, and the stochastic CPGD without birth and death (Figure 6) |
| `run_nn.py` | Network on California Housing: data, model and helpers; its own methods are not used in the paper |
| `run_nn_alg1.py` | Network: Algorithm 1 from nu_0 = 0 with c_a, alpha, beta_0 and the cap as arguments, and the stochastic CPGD without birth and death from 300 neurons |
| `analyze_deconv.py`, `analyze_gmm.py` | Summary tables and diagnostic figures |
| `paper_figs.py` | Figures 3, 4 and 6 of the paper |
| `paper_figs_swarm.py` | Figures 1 and 5 of the paper (the swarm in dimension 2) |
| `table_atW.py` | Table 1 of the paper (results at equal work W) |
| `paper_data/` | Compact histories of the runs of the paper, read by the notebook |
| `figs/` | The figures of the paper (PDF) |
| `v1/` | Material of the first version of the paper |

The scripts use NumPy and Matplotlib; the mixture and the network also need PyTorch and scikit-learn. Each script runs on one core. Set `OMP_NUM_THREADS=1` (and the other thread variables) if you run several scripts at the same time. Outputs go to `results/` (not stored in the repository) and `figs/`.

## Commands used for the paper

```bash
python run_deconv.py 10000 0.1            # sigma = 0.1, d = 1..5 at K = 10^4 (FastPart at 4 budgets)
FASTPART_BUDGETS=1 python run_deconv.py 10000 0.1 1 2 3     # FastPart at the work W of K = 10^4
python run_fastpart_hd.py 10000           # FastPart, d = 4, 5, at work W (Table 1)
FSP_ONLY=1 python run_deconv.py 100000 0.1     # FS&P at K = 10^5, d = 1..5 (Figures 3, 4)
FASTPART_BUDGETS=1 python run_deconv.py 100000 0.1 1 2 3    # FastPart at the work W of K = 10^5 (Table 1, d <= 3)
python run_deconv.py 10000 0.03 1 2 3     # sigma = 0.03, d = 1..3
FASTPART_BUDGETS=1 python run_deconv.py 10000 0.03 1 2 3
python sweep_steps.py 10000 1 2           # appendix table (needs results/sigma0.1/ref_d*.npz)
python gmm_reference.py                   # reference values of the Gaussian mixture
python run_gmm_alg1.py alg1 20000 0,1,2,3,4 0.005 1 1 0.0002 40   # Algorithm 1 (Figure 6)
python run_gmm_alg1.py nobd 20000 0,1,2,3,4 1 1 1 1 40            # without birth and death (Figure 6)
python run_nn_alg1.py alg1 100000 0,1,2,3,4 0.003 0.3 100 0.1 0   # Algorithm 1 on the network
python run_nn_alg1.py nobd 50000 0,1,2,3,4 0 0.3 30 0.1 0         # without birth and death
python analyze_deconv.py sigma0.1
python analyze_deconv.py sigma0.03
python paper_figs.py                      # Figures 3, 4 and 6
python paper_figs_swarm.py                # Figures 1 and 5
python table_atW.py                       # Table 1
```

Finished runs are skipped, so a command can be stopped and started again. `FSP_SEEDS=0,1` runs these seeds of FS&P only. The FastPart runs take most of the time (several hours per dimension). `run_deconv.py` can be split over processes with `DECONV_GRIDS=8,16` (run only these grid sizes) and `DECONV_REVERSE=1` (largest budget first). For a quick check, use a small horizon, for example `python run_deconv.py 40 0.1 1 2`.

`paper_figs_swarm.py` draws Figure 5 from `results/` when the runs are there, and from `paper_data/deconv_swarm2d.npz` otherwise; Figure 1 is a run of about ten seconds made by the script itself.

## Conventions

- **Relative excess**: `(J - J*)/(J(0) - J*)`. `J*` comes from `reference`, with the a posteriori bound `J(nu) - J* <= int J'_nu dnu + (J(0)/kappa) max(0, -min J'_nu)`, where `min J'_nu` is evaluated on random points and on points near the sources.
- **Random iterate**: its expected excess given the trajectory, with `P(khat = k)` proportional to `eps_{k-1}` (Theorems 3.1 and 3.2).
- **Work**: number of pairs (sample, particle) at which phi_t(X) or its gradient is evaluated, that is `m_k (p_k + 2)` for iteration k of FS&P (`fsp_core.fsp_work`) and `q^d m` for an iteration of FastPart on a grid of `q^d` points with m samples. The cost `p^2` of the kernel matrix is not counted.
- **FastPart**: for each grid and budget, the better of two step choices (the steps of its theorem, and the constants of FS&P), median over seeds; last iterate and Cesàro mean of `J(nu_k)`.

## Hardware and requirements

All the experiments of the paper ran on a laptop CPU (Apple Silicon, no GPU).

- Python ≥ 3.10
- `torch`, `numpy`, `matplotlib`, `scikit-learn`, `jaxtyping` (the last one for the notebooks of `v1/` only)
- `jupyterlab` (for interactive use)

See [`requirements.txt`](requirements.txt).

## Citing

```bibtex
@article{decastro2026fastpart2,
  title  = {Fast Spawn\&Prune ({FS\&P}): Global convergence of stochastic conic particle gradient descent via birth/death process},
  author = {De Castro, Yohann and Gadat, S{\'e}bastien and Marteau, Cl{\'e}ment},
  journal= {arXiv preprint arXiv:2605.19784},
  year   = {2026},
  url    = {https://arxiv.org/abs/2605.19784}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
