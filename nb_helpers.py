"""Helpers of companion_v2.ipynb and of v1/companion_rule.ipynb: plot style, display of tables and PNG files,
and the code of Figures 3, 4 and 6 of the paper drawn from the compact data of paper_data/ (same quantities as paper_figs.py, which draws
them from the raw results). Imported by the notebook; not used by the scripts of the paper."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from IPython.display import Image, Markdown, display

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED = "#1f1f1e", "#8a8a85"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
                     "lines.linewidth": 1.3, "legend.frameon": False, "axes.titlesize": 10, "figure.dpi": 110})


def show_png(path, caption=None, width=None):
    if caption:
        display(Markdown("**" + caption + "**"))
    display(Image(filename=path, width=width))


def png_grid(paths, caption=None, figsize=(12, 8)):
    """Several PNG files in a 2 x 2 grid (one matplotlib figure, so that the output is one image)."""
    if caption:
        display(Markdown("**" + caption + "**"))
    fig, A = plt.subplots(2, 2, figsize=figsize)
    for ax, p in zip(A.ravel(), paths):
        ax.imshow(plt.imread(p)); ax.axis("off"); ax.grid(False)
    fig.tight_layout(); plt.show()


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    display(Markdown("\n".join(lines)))


def sci(x, digits=1):
    """Plain scientific notation (7.5e-9), readable in the markdown tables whatever the renderer."""
    m, e = f"{float(x):.{digits}e}".split("e")
    return f"{m}e{int(e)}"


def band(ax, x, Y, color, ls="-"):
    """Median line and min-max band over the rows of Y."""
    Y = np.asarray(Y)
    ax.fill_between(x, Y.min(0), Y.max(0), color=color, alpha=0.15, linewidth=0)
    return ax.plot(x, np.median(Y, 0), color=color, ls=ls)[0]


def fig_rate(rate, dims=(1, 2, 3, 4, 5)):
    """Figure 3: relative excess of the best, last and random iterates, and swarm size, sigma = 0.1, K = 1e5."""
    fig, A = plt.subplots(2, len(dims), figsize=(12, 5.2), sharex=True, gridspec_kw=dict(height_ratios=(1.5, 1)))
    for j, d in enumerate(dims):
        k = rate[f"d{d}_k"]; ax = A[0, j]
        mb = band(ax, k, rate[f"d{d}_best"], PAL[0]).get_ydata()
        band(ax, k, rate[f"d{d}_last"], PAL[2]); band(ax, k, rate[f"d{d}_rnd"], PAL[1])
        i0 = len(k) // 10
        ax.plot(k, mb[i0] * (k / k[i0]) ** (-1 / (2 * (2 + d))), color=MUTED, ls="--", lw=0.9)
        ax.set_yscale("log"); ax.set_ylim(1e-6, 1.5); ax.set_title(f"$d={d}$", color=INK)
        band(A[1, j], k, rate[f"d{d}_p"], MUTED); A[1, j].axhline(3, color=PAL[1], ls=":", lw=1.0)
        A[1, j].set_yscale("log"); A[1, j].set_ylim(0.8, 300); A[1, j].set_xscale("log"); A[1, j].set_xlabel("iteration $k$")
    A[0, 0].set_ylabel("relative excess"); A[1, 0].set_ylabel("particles $p_k$")
    fig.legend(handles=[Line2D([], [], color=PAL[0], label="best iterate"), Line2D([], [], color=PAL[2], label="last iterate"),
                        Line2D([], [], color=PAL[1], label=r"random iterate $\hat\nu_{\hat k}$"),
                        Line2D([], [], color=MUTED, ls="--", lw=0.9, label=r"slope $-1/(2(2+d))$"),
                        Line2D([], [], color=PAL[1], ls=":", lw=1.0, label="atoms of the minimizer")],
               loc="lower center", ncol=5, fontsize=8.5)
    fig.suptitle(r"Figure 3: Algorithm 1 from $\nu_0=0$, $\sigma=0.1$, $K=10^5$; median and range over 5 seeds", color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); plt.show()


def fig_work(work, dims=(1, 2, 3)):
    """Figure 4: relative excess against work, FS&P bands and FastPart end points, sigma = 0.1, K = 1e5."""
    MK = ["o", "s", "^"]
    fig, A = plt.subplots(1, len(dims), figsize=(12, 4), sharey=True)
    for j, d in enumerate(dims):
        ax = A[j]; x = work[f"d{d}_work"]
        for key, c in (("best", PAL[0]), ("last", PAL[2]), ("rnd", PAL[1])):
            band(ax, x, work[f"d{d}_{key}"], c)
        fp = work[f"d{d}_fastpart"]  # columns: grid q, work, last iterate, Cesaro mean
        for g, mk in zip(sorted(set(fp[:, 0])), MK):
            pts = fp[fp[:, 0] == g]
            ax.plot(pts[:, 1], pts[:, 2], color=PAL[3], marker=mk, ms=4.5, lw=0.8, mec="white", mew=0.5)
            ax.plot(pts[:, 1], pts[:, 3], color=PAL[4], marker=mk, ms=4.5, lw=0.8, mec="white", mew=0.5)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-6, 1.5); ax.set_xlim(1e5, 1e11)
        ax.set_xticks([1e5, 1e7, 1e9, 1e11]); ax.minorticks_off(); ax.set_title(f"$d={d}$", color=INK); ax.set_xlabel("work")
    A[0].set_ylabel("relative excess")
    H = [Line2D([], [], color=PAL[0], label="FS&P best iterate"), Line2D([], [], color=PAL[2], label="FS&P last iterate"),
         Line2D([], [], color=PAL[1], label="FS&P random iterate"), Line2D([], [], color=PAL[3], marker="o", ms=4.5, label="FastPart last iterate"),
         Line2D([], [], color=PAL[4], marker="o", ms=4.5, label="FastPart Cesàro mean")]
    H += [Line2D([], [], color=MUTED, marker=m, ms=4.5, ls="", label=l) for m, l in zip(MK, ("small grid", "medium grid", "large grid"))]
    fig.legend(handles=H, loc="lower center", ncol=4, fontsize=8.5, handlelength=1.6)
    fig.suptitle(r"Figure 4: relative excess against work, $\sigma=0.1$, $K=10^5$", color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 1)); plt.show()


def fig_gmm(GA, GN, jref):
    """Figure 6: training loss against work and swarm size, Algorithm 1 (GA) and no birth and death (GN)."""
    fig, A = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, h in enumerate(GA):
        A[0].plot(np.maximum(h[1:, 7], 1), h[1:, 1], color=PAL[0], lw=0.9, alpha=0.8, label=r"Algorithm 1, $\nu_0=0$" if i == 0 else None)
        q = h[:, 3] >= 1; A[1].plot(h[q, 0] + 1, h[q, 3], color=PAL[0], lw=0.9, alpha=0.8)
    for i, h in enumerate(GN):
        A[0].plot(np.maximum(h[1:, 7], 1), h[1:, 1], color=MUTED, lw=0.9, alpha=0.8, label="stochastic CPGD without birth and death" if i == 0 else None)
        A[1].plot(h[:, 0] + 1, h[:, 3], color=MUTED, lw=0.9, alpha=0.8)
    A[0].axhline(jref, color=PAL[1], ls=":", lw=1.0, label="optimal weights on the true means")
    A[1].axhline(25, color=PAL[3], ls="-.", lw=1.0, label="components of the mixture")
    A[0].set_xscale("log"); A[0].set_yscale("log"); A[0].set_xlabel("work"); A[0].set_ylabel("training loss")
    A[1].set_xscale("log"); A[1].set_yscale("log"); A[1].set_xlabel("iteration $k$"); A[1].set_ylabel("particles $p_k$")
    H0, L0 = A[0].get_legend_handles_labels(); H1, L1 = A[1].get_legend_handles_labels()
    fig.legend(H0 + H1, L0 + L1, loc="lower center", ncol=2, fontsize=8.5)
    fig.suptitle("Figure 6: Gaussian mixture, $K=20{,}000$, one curve per seed (5 seeds)", color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 1)); plt.show()


def fig_gmm_swarms(gmm, seeds=range(5)):
    """Final swarms of Algorithm 1 against the true means (not in the paper)."""
    means, wts = gmm["true_means"], gmm["true_weights"]
    fig, A = plt.subplots(1, len(seeds), figsize=(14, 3.2))
    for i, ax in zip(seeds, A):
        a, T = gmm[f"alg1_a_s{i}"], gmm[f"alg1_T_s{i}"]
        ax.scatter(means[:, 0], means[:, 1], s=15 + 600 * wts, marker="*", color=PAL[1], alpha=0.6, label="true means (size: weight)")
        ax.scatter(T[:, 0], T[:, 1], s=8 + 400 * a / a.max(), color=PAL[0], alpha=0.8, edgecolors="white", linewidths=0.4, label="particles (size: mass)")
        near = np.min(np.linalg.norm(T[:, None, :] - means[None, :, :], axis=-1), axis=1)
        ax.set_title(f"seed {i}: $p_K={len(a)}$, {int((near < 1.5).sum())} within 1.5 of a mean", color=INK, fontsize=9)
        ax.set_aspect("equal"); ax.set_xlim(-42, 42); ax.set_ylim(-42, 42); ax.set_xticks([]); ax.set_yticks([])
    A[0].legend(fontsize=7, loc="center")
    fig.suptitle("Final swarms of Algorithm 1 at $K=20{,}000$ (not in the paper)", color=INK); fig.tight_layout(); plt.show()


def fig_nn(NA, NN, level=0.366):
    """Network: training and test MSE against work and number of neurons, Algorithm 1 (NA) and reference (NN)."""
    fig, A = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, h in enumerate(NA):
        A[0].plot(np.maximum(h[1:, 8], 1), h[1:, 2], color=PAL[0], lw=0.9, alpha=0.8, label=r"Algorithm 1, $\nu_0=0$" if i == 0 else None)
        A[1].plot(np.maximum(h[1:, 8], 1), h[1:, 3], color=PAL[0], lw=0.9, alpha=0.8)
        q = h[:, 4] >= 1; A[2].plot(h[q, 0] + 1, h[q, 4], color=PAL[0], lw=0.9, alpha=0.8)
    for i, h in enumerate(NN):
        A[0].plot(np.maximum(h[1:, 8], 1), h[1:, 2], color=MUTED, lw=0.9, alpha=0.8, label="no birth and death, 300 neurons" if i == 0 else None)
        A[1].plot(np.maximum(h[1:, 8], 1), h[1:, 3], color=MUTED, lw=0.9, alpha=0.8)
        A[2].plot(h[:, 0] + 1, h[:, 4], color=MUTED, lw=0.9, alpha=0.8)
    A[0].axhline(level, color=PAL[1], ls=":", lw=1.0, label="300 neurons, constant steps, 750,000 iterations (first version)")
    for ax, yl in zip(A, ("training MSE", "test MSE", "neurons $p_k$")):
        ax.set_xscale("log"); ax.set_ylabel(yl)
    A[0].set_xlabel("work"); A[1].set_xlabel("work"); A[2].set_xlabel("iteration $k$"); A[2].set_yscale("log")
    A[0].set_ylim(0.3, 1.0); A[1].set_ylim(0.3, 1.0)
    fig.legend(*A[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5)
    fig.suptitle("Neural network, one curve per seed (not in the paper)", color=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 1)); plt.show()
