"""Summary and diagnostic figure of the Gaussian mixture runs (run_gmm.py), results/gmm/*.npz.
hist columns: k, train loss, 2 x test proximity, p, deaths, births, time, work (samples x particles).
The test proximity of the notebooks of the first version (folder v1, parameters.txt of their runs) is half of column 2.
Writes figs/gmm.pdf and results/summary_gmm.csv."""
import csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PAL = {"A": "#9bbbe6", "B": "#9fd9c2", "An": "#2a78d6", "Bn": "#1baf7a", "C": "#eb6834"}
LAB = {"A": "Algorithm 1, paper init (K(t,t) = 0.079)", "B": "Algorithm 1, $\\nu_0=0$ (K(t,t) = 0.079)", "An": "Algorithm 1, paper init, normalized", "Bn": "Algorithm 1, $\\nu_0=0$, normalized", "C": "companion rules (heuristic)"}
INK, MUTED = "#1f1f1e", "#8a8a85"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "legend.frameon": False})
runs = {}
for f in sorted(glob.glob(os.path.join(R, "gmm", "gmm_*_K*_s*.npz"))):
    meth = os.path.basename(f).split("_")[1]
    runs.setdefault(meth, []).append((os.path.basename(f), np.load(f)["hist"]))
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))
rows = []
for meth in ("A", "B", "An", "Bn", "C"):
    for i, (name, h) in enumerate(runs.get(meth, [])):
        lab = LAB[meth] if i == 0 else None
        axes[0].plot(np.maximum(h[1:, 7], 1), h[1:, 1], color=PAL[meth], lw=1.0, alpha=0.8, label=lab)
        axes[1].plot(h[:, 0] + 1, h[:, 3], color=PAL[meth], lw=1.0, alpha=0.8, label=lab)
        rows.append(dict(run=name, K=int(h[-1, 0]) + 1, loss=f"{h[-1, 1]:.6f}", prox_test=f"{h[-1, 2] / 2:.6f}", p_final=int(h[-1, 3]),
                         p_max=int(h[:, 3].max()), deaths=int(h[-1, 4]), births=int(h[-1, 5]), time_s=f"{h[-1, 6]:.0f}", work=f"{h[-1, 7]:.3e}"))
axes[0].axhline(0.001872, color=MUTED, ls="--", lw=1.0, label="published, stochastic, no BD")
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_xlabel("work (samples $\\times$ particles)"); axes[0].set_ylabel("training loss")
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("iteration $k$"); axes[1].set_ylabel("number of particles $p_k$")
axes[0].legend(loc="lower left", fontsize=7)
fig.tight_layout(); os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs"), exist_ok=True); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs", "gmm.pdf")); plt.close(fig)
with open(os.path.join(R, "summary_gmm.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for meth in ("A", "B", "An", "Bn", "C"):
    rs = [r for r in rows if r["run"].split("_")[1] == meth]
    if rs:
        print(meth, "K", rs[0]["K"], "loss median", np.median([float(r["loss"]) for r in rs]), "prox_test median", np.median([float(r["prox_test"]) for r in rs]),
              "p_final", [r["p_final"] for r in rs], "work median %.2e" % np.median([float(r["work"]) for r in rs]), "time median", np.median([float(r["time_s"]) for r in rs]))
