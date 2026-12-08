"""Figures 1 and 5 of the paper: the swarm of Algorithm 1 in dimension 2, drawn on the certificate J'_nu / kappa.
  figs/fig_intro_film.pdf    Figure 1: one run from nu_0 = 0 on the deconvolution problem (d = 2, sigma = 0.1,
                             K = 10^4, constants of Section 4, generator seed 2000), five snapshots of the swarm.
  figs/fig_exp_swarm2d.pdf   Figure 5: final swarms for sigma = 0.1 (K = 10^5) and sigma = 0.03 (K = 10^4), seed 0,
                             read from results/ when the runs are there, else from paper_data/deconv_swarm2d.npz.
The functions film, fig_film and fig_swarm2d are also used by the notebook. Usage: python paper_figs_swarm.py"""
import math, os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsp_core import Deconv

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figs")
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED = "#1f1f1e", "#8a8a85"
STYLE = {"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.grid": False, "lines.linewidth": 1.3, "legend.frameon": False, "axes.titlesize": 8.5, "pdf.fonttype": 42}
C2 = [[0.3, 0.3], [0.7, 0.4], [0.45, 0.75]]  # the three sources for d = 2
AMPS = [0.5, 0.3, 0.2]
G = 160
gx = (np.arange(G) + 0.5) / G
GRID = np.stack(np.meshgrid(gx, gx), -1).reshape(-1, 2)
SNAP = (30, 300, 1000, 3000, 10000)
FINAL = (("sigma0.1", 0.1, 100000), ("sigma0.03", 0.03, 10000))  # (folder of the runs, sigma, K) of Figure 5
LEG2D = [Line2D([], [], marker="o", ls="", markerfacecolor=PAL[3], markeredgecolor=INK, markeredgewidth=0.4, label="particles (area: weight)"),
         Line2D([], [], marker="x", ls="", color=INK, label="sources"),
         Line2D([], [], ls="--", color=INK, lw=0.7, label=r"level $J'_\nu=0$")]


def certificate_panel(ax, pb, w, T, title, size=260.0, vmax=None):
    """Heat map of J'_nu / kappa on [0,1]^2 (white where it is 1, far from the data), the level J' = 0 as a
    dashed contour, the particles as discs of area proportional to their weight, the sources as crosses."""
    Z = (pb.Jprime(w, T, GRID) / pb.kappa).reshape(G, G)
    vmax = vmax or max(1.5, float(np.abs(Z - 1).max()) + 1)
    im = ax.imshow(Z, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu", vmin=2 - vmax, vmax=vmax, interpolation="bilinear", alpha=0.85)
    if Z.min() < 0:
        ax.contour(gx, gx, Z, levels=[0.0], colors=[INK], linewidths=0.7, linestyles="--")
    if len(w):
        ax.scatter(T[:, 0], T[:, 1], s=np.maximum(size * w / max(w.max(), 1e-12), 3), facecolor=PAL[3], edgecolor=INK, linewidth=0.4, zorder=3)
    ax.scatter(pb.T0[:, 0], pb.T0[:, 1], marker="x", s=26, color=INK, linewidth=0.9, zorder=4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.grid(False)
    ax.set_title(title)
    return im


def film(snap=SNAP, sigma=0.1, seed=2000):
    """One run of Algorithm 1 from nu_0 = 0 for d = 2 with the constants of Section 4 (same loop as
    fsp_core.fsp), keeping the swarm (w, T) after the iterations of snap. Returns the problem and the snapshots."""
    pb = Deconv(2, C2, AMPS, sigma=sigma); rng = np.random.default_rng(seed)
    alpha, beta0, a_exp = 0.5 / pb.ymax, 2 * pb.sigma**2 / pb.ymax, 2 / 8
    c_a = pb.M * math.sqrt(2 * a_exp); shots = {}
    w, T = np.zeros(0), np.zeros((0, 2))
    for k in range(max(snap)):
        mk = max(k, 1); eps = min(alpha, 1 / math.sqrt(mk)); beta = beta0 / mk
        if len(w):
            X = pb.sample(mk, rng); yh, ygh = pb.yhat(T, X); Kt = pb.K(T, T)
            jp = Kt @ w - yh + pb.kappa; diff = T[:, None, :] - T[None, :, :]
            gr = -((Kt * w)[:, :, None] * diff).sum(1) / pb.sigma**2 - ygh
            w = w * np.exp(-alpha * jp); T = np.clip(T - beta * gr, 0, 1)
        Xp = pb.sample(mk, rng); thr = c_a * math.sqrt(math.log(mk) / mk); U = rng.random((1, 2))
        jU = pb.K(U, T) @ w if len(w) else np.zeros(1); yU, _ = pb.yhat(U, Xp)
        birth = (jU - yU + pb.kappa)[0] <= thr
        if len(w):
            v = rng.integers(len(w)); yV, _ = pb.yhat(T[v:v + 1], Xp)
            jV = (pb.K(T[v:v + 1], T) @ w - yV + pb.kappa)[0]
            if jV >= 0 and w[v] <= math.sqrt(2) * eps:
                w = np.delete(w, v); T = np.delete(T, v, axis=0)
        if birth:
            w = np.append(w, eps); T = np.vstack([T, U])
        if k + 1 in snap:
            shots[k + 1] = (w.copy(), T.copy())
    return pb, shots


def fig_film(pb, shots, figsize=(6.5, 1.75)):
    """Figure 1: the snapshots of film() on the certificate of the current measure."""
    with plt.rc_context(STYLE):
        fig, A = plt.subplots(1, len(shots), figsize=figsize, sharey=True)
        for ax, k in zip(A, sorted(shots)):
            ws, Ts = shots[k]
            im = certificate_panel(ax, pb, ws, Ts, rf"$k={k}$, $p_k={len(ws)}$", size=60.0, vmax=11.0)
            ax.set_xticks([]); ax.set_yticks([])
        cb = fig.colorbar(im, ax=A, fraction=0.02, pad=0.015); cb.set_label(r"$J'_{\nu_k}/\kappa$"); cb.outline.set_edgecolor(MUTED)
        fig.legend(handles=LEG2D, loc="lower center", ncol=3, fontsize=7)
        fig.subplots_adjust(left=0.04, right=0.9, top=0.88, bottom=0.22, wspace=0.08)
    return fig


def final_swarm(sub, K):
    """Final swarm (w, T) of the run of seed 0 for d = 2: from the raw results when they are there."""
    f = os.path.join(R, sub, f"fsp_d2_K{K}_s0.npz")
    if os.path.exists(f):
        z = np.load(f); return z["wK"], z["TK"]
    z = np.load(os.path.join(HERE, "paper_data", "deconv_swarm2d.npz"))
    return z[f"w_{sub}"], z[f"T_{sub}"]


def fig_swarm2d(figsize=(6.5, 3.25)):
    """Figure 5: final swarms for the two kernel widths, on the certificate of the final measure."""
    with plt.rc_context(STYLE):
        fig, A = plt.subplots(1, 2, figsize=figsize)
        for ax, (sub, sig, K) in zip(A, FINAL):
            w, T = final_swarm(sub, K); pb = Deconv(2, C2, AMPS, sigma=sig)
            im = certificate_panel(ax, pb, w, T, rf"$\sigma={sig}$, $k=10^{int(round(math.log10(K)))}$: {len(w)} particles", vmax=2.0)
        cb = fig.colorbar(im, ax=A, fraction=0.035, pad=0.02); cb.set_label(r"$J'_\nu/\kappa$"); cb.outline.set_edgecolor(MUTED)
        fig.legend(handles=LEG2D, loc="lower center", ncol=3, fontsize=7)
        fig.subplots_adjust(left=0.07, right=0.88, top=0.92, bottom=0.17, wspace=0.18)
    return fig


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig = fig_swarm2d(); fig.savefig(os.path.join(OUT, "fig_exp_swarm2d.pdf")); plt.close(fig)
    pb, shots = film()
    print("particles at k =", {k: len(shots[k][0]) for k in sorted(shots)})
    fig = fig_film(pb, shots); fig.savefig(os.path.join(OUT, "fig_intro_film.pdf")); plt.close(fig)
    print("written to", os.path.abspath(OUT))
