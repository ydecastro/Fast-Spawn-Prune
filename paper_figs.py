"""Figures 3, 4 and 6 of the paper (Section 4), from results/sigma0.1, results/sigma0.03 and
results/gmm_alg1. Same quantities as analyze_deconv.py. Writes figs/fig_exp_rate.pdf, figs/fig_exp_work.pdf and
figs/fig_exp_gmm.pdf. Usage: python paper_figs.py"""
import glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsp_core import fsp_work

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figs"); os.makedirs(OUT, exist_ok=True)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED = "#1f1f1e", "#8a8a85"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
                     "lines.linewidth": 1.3, "legend.frameon": False, "axes.titlesize": 8.5, "pdf.fonttype": 42})


def load_fsp(sub, d, K=10000):
    runs = []
    for f in sorted(glob.glob(os.path.join(R, sub, f"fsp_d{d}_K{K}_s*.npz"))):
        z = np.load(f); Js, den = float(z["Jstar"]), float(z["J0"] - z["Jstar"])
        ex = (z["J"] - Js) / den
        runs.append(dict(k=z["k"], best=np.minimum.accumulate(ex), last=ex, p=z["p"],
                         rnd=np.cumsum(z["eps"] * ex) / np.cumsum(z["eps"]),
                         work=fsp_work(z)))
    return runs


def fastpart(sub, d):
    out = {}
    for f in glob.glob(os.path.join(R, sub, f"fastpart_d{d}_g*_K*_s*.npz")):
        z = np.load(f); g = int(re.search(r"_g(\d+)_", f).group(1)); v = re.search(r"_(thm|fsp)_", f).group(1)
        den = float(np.load(os.path.join(R, sub, f"ref_d{d}.npz"))["J0"] - z["Jstar"])
        out.setdefault((g, float("%.3g" % float(z["work"]))), {}).setdefault(v, []).append(
            ((z["J"][-1] - z["Jstar"]) / den, (z["Jmean"][-1] - z["Jstar"]) / den, float(z["work"])))
    return {key: (min(np.median([r[0] for r in rs]) for rs in byv.values()),
                  min(np.median([r[1] for r in rs]) for rs in byv.values()),
                  next(iter(byv.values()))[0][2]) for key, byv in out.items()}


def band(ax, x, Y, color, ls="-"):
    Y = np.array(Y)
    ax.fill_between(x, Y.min(0), Y.max(0), color=color, alpha=0.15, linewidth=0)
    return ax.plot(x, np.median(Y, 0), color=color, ls=ls)[0]


def dims(sub, K=10000):
    return [d for d in (1, 2, 3, 4, 5) if glob.glob(os.path.join(R, sub, f"fsp_d{d}_K{K}_s*.npz"))]


# Figure 3 of the paper: rates (top) and swarm size (bottom), sigma = 0.1, K = 10^5
KRATE = int(os.environ.get("KRATE", "100000"))
D = dims("sigma0.1", KRATE)
fig, A = plt.subplots(2, len(D), figsize=(6.5, 2.9), sharex=True, gridspec_kw=dict(height_ratios=(1.5, 1)))
for j, d in enumerate(D):
    runs = load_fsp("sigma0.1", d, KRATE); ax = A[0, j]
    I = np.unique(np.round(np.logspace(0, np.log10(len(runs[0]["k"]) - 1), 1500)).astype(int))  # log-spaced subsample (file size)
    k = runs[0]["k"][I]
    for r in runs:
        for key in ("best", "last", "rnd", "p"):
            r[key] = r[key][I]
    mb = band(ax, k, [r["best"] for r in runs], PAL[0]).get_ydata()
    band(ax, k, [r["last"] for r in runs], PAL[2])
    band(ax, k, [r["rnd"] for r in runs], PAL[1])
    i0 = len(k) // 10
    ax.plot(k, mb[i0] * (k / k[i0]) ** (-1 / (2 * (2 + d))), color=MUTED, ls="--", lw=0.9)
    ax.set_yscale("log"); ax.set_ylim(1e-6, 1.5); ax.set_title(f"$d={d}$", color=INK)
    band(A[1, j], k, [r["p"] for r in runs], MUTED)
    A[1, j].axhline(3, color=PAL[1], ls=":", lw=1.0)  # number of atoms of the minimizer
    A[1, j].set_yscale("log"); A[1, j].set_ylim(0.8, 300); A[1, j].set_xscale("log"); A[1, j].set_xlabel("iteration $k$")
    if j:
        ax.tick_params(labelleft=False); A[1, j].tick_params(labelleft=False)
A[0, 0].set_ylabel("relative excess"); A[1, 0].set_ylabel("particles $p_k$")
fig.legend(handles=[Line2D([], [], color=PAL[0], label="best iterate"), Line2D([], [], color=PAL[2], label="last iterate"),
                    Line2D([], [], color=PAL[1], label=r"random iterate $\hat\nu_{\hat k}$"),
                    Line2D([], [], color=MUTED, ls="--", lw=0.9, label=r"slope $-1/(2(2+d))$"),
                    Line2D([], [], color=PAL[1], ls=":", lw=1.0, label="atoms of the minimizer")],
           loc="lower center", ncol=3, fontsize=7.5)
fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=0.4, w_pad=0.3); fig.savefig(os.path.join(OUT, "fig_exp_rate.pdf")); plt.close(fig)

# Figure 4 of the paper: equal work, sigma = 0.1, d = 1, 2, 3; FS&P at KWORK, FastPart runs placed by their work
KWORK = int(os.environ.get("KWORK", "100000"))
MK = ["o", "s", "^"]
fig, A = plt.subplots(1, 3, figsize=(6.5, 2.1), sharey=True)
for j, d in enumerate((1, 2, 3)):
    ax = A[j]; runs = load_fsp("sigma0.1", d, KWORK)
    x = np.logspace(np.log10(max(r["work"][0] for r in runs)), np.log10(min(r["work"][-1] for r in runs)), 300)
    for key, c in (("best", PAL[0]), ("last", PAL[2]), ("rnd", PAL[1])):
        band(ax, x, [np.interp(x, r["work"], r[key]) for r in runs], c)
    fp = fastpart("sigma0.1", d)
    for g, mk in zip(sorted({g for g, _ in fp}), MK):
        pts = sorted((v[2], v[0], v[1]) for (gg, _), v in fp.items() if gg == g)
        w = [p[0] for p in pts]
        ax.plot(w, [p[1] for p in pts], color=PAL[3], marker=mk, ms=3.5, lw=0.8, mec="white", mew=0.5)
        ax.plot(w, [p[2] for p in pts], color=PAL[4], marker=mk, ms=3.5, lw=0.8, mec="white", mew=0.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-6, 1.5); ax.set_xlim(1e5, 1e11)
    ax.set_xticks([1e5, 1e7, 1e9, 1e11]); ax.minorticks_off()
    ax.set_title(f"$d={d}$", color=INK); ax.set_xlabel("work")
A[0].set_ylabel("relative excess")
H = [Line2D([], [], color=PAL[0], label="FS&P best iterate"), Line2D([], [], color=PAL[2], label="FS&P last iterate"),
     Line2D([], [], color=PAL[1], label="FS&P random iterate"), Line2D([], [], color=PAL[3], marker="o", ms=3.5, label="FastPart last iterate"),
     Line2D([], [], color=PAL[4], marker="o", ms=3.5, label="FastPart Cesàro mean")]
H += [Line2D([], [], color=MUTED, marker=m, ms=3.5, ls="", label=l) for m, l in zip(MK, ("small grid", "medium grid", "large grid"))]
fig.legend(handles=H, loc="lower center", ncol=4, fontsize=6.8, handlelength=1.6)
fig.tight_layout(rect=(0, 0.19, 1, 1), w_pad=0.3); fig.savefig(os.path.join(OUT, "fig_exp_work.pdf")); plt.close(fig)

# Figure 6 of the paper: Gaussian mixture, Algorithm 1 from nu_0 = 0 with the cap eps_bar (run_gmm_alg1.py, EC = 2e-4, K = 20000, 5 seeds)
# against the stochastic CPGD without birth and death (same code, 20 initial particles, 5 seeds)
KGMM = int(os.environ.get("KGMM", 20000)); TAG = os.environ.get("GMMTAG", "alg1_CA0.005_A1_B1_E0.0002_D40")
GA = [np.load(f)["hist"] for f in sorted(glob.glob(os.path.join(R, "gmm_alg1", f"{TAG}_K{KGMM}_s*.npz")))]
GN = [np.load(f)["hist"] for f in sorted(glob.glob(os.path.join(R, "gmm_alg1", f"nobd_A1_B1_K{KGMM}_s*.npz")))]
JREF = 0.000260  # optimal weights on the 25 true means (24 nonzero), computed in gmm_reference.py
fig, A = plt.subplots(1, 2, figsize=(6.5, 2.3))
for i, h in enumerate(GA):
    A[0].plot(np.maximum(h[1:, 7], 1), h[1:, 1], color=PAL[0], lw=0.9, alpha=0.8, label=r"Algorithm 1, $\nu_0=0$" if i == 0 else None)
    q = h[:, 3] >= 1; A[1].plot(h[q, 0] + 1, h[q, 3], color=PAL[0], lw=0.9, alpha=0.8)
for i, h in enumerate(GN):
    A[0].plot(np.maximum(h[1:, 7], 1), h[1:, 1], color=MUTED, lw=0.9, alpha=0.8, label="stochastic CPGD without birth and death" if i == 0 else None)
    A[1].plot(h[:, 0] + 1, h[:, 3], color=MUTED, lw=0.9, alpha=0.8)
A[0].axhline(JREF, color=PAL[1], ls=":", lw=1.0, label="optimal weights on the true means")
A[1].axhline(25, color=PAL[3], ls="-.", lw=1.0, label="components of the mixture")
A[0].set_xscale("log"); A[0].set_yscale("log"); A[0].set_xlabel("work"); A[0].set_ylabel("training loss")
A[1].set_xscale("log"); A[1].set_yscale("log"); A[1].set_xlabel("iteration $k$"); A[1].set_ylabel("particles $p_k$")
H0, L0 = A[0].get_legend_handles_labels(); H1, L1 = A[1].get_legend_handles_labels()
fig.legend(H0 + H1, L0 + L1, loc="lower center", ncol=2, fontsize=7)
fig.tight_layout(rect=(0, 0.18, 1, 1), w_pad=1.0); fig.savefig(os.path.join(OUT, "fig_exp_gmm.pdf")); plt.close(fig)
