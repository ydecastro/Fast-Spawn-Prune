"""Summary tables and diagnostic figures of the deconvolution runs (run_deconv.py, run_fastpart_hd.py)
in results/<sub>. Relative excess (J - J*)/(J(0) - J*). Random-iterate excess: E[J(nu_khat)] - J* with
P(khat = k) proportional to eps_{k-1} (Theorems 3.1, 3.2), computed from the recorded J(nu_k).
Work: fsp_core.fsp_work for FS&P; FastPart runs are placed by their work. FastPart: for each grid and
work, the better of the two step choices and the median over seeds, for the last iterate and for the
Cesaro mean of J(nu_k) (an upper bound for J of the Cesaro average).
Writes figs/<sub>_*.pdf and results/summary_<sub>.csv.
Usage: python analyze_deconv.py [sub]; sub = sigma0.1 (default) or sigma0.03."""
import csv, glob, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsp_core import fsp_work

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SUB = sys.argv[1] if len(sys.argv) > 1 else "sigma0.1"
DATA = os.path.join(R, SUB); FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs"); os.makedirs(FIG, exist_ok=True)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED = "#1f1f1e", "#8a8a85"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "legend.frameon": False})
KPIN = int(os.environ.get("KPIN", "10000"))  # horizon of the FS&P runs to analyse
DIMS = tuple(d for d in (1, 2, 3, 4, 5) if glob.glob(os.path.join(DATA, f"fsp_d{d}_K{KPIN}_s*.npz")))


def load_fsp(d):
    runs = []
    for f in sorted(glob.glob(os.path.join(DATA, f"fsp_d{d}_K{KPIN}_s*.npz"))):
        z = np.load(f); Js, den = float(z["Jstar"]), float(z["J0"] - z["Jstar"])
        ex = (z["J"] - Js) / den
        rnd = np.cumsum(z["eps"] * ex) / np.cumsum(z["eps"])
        work = fsp_work(z)
        runs.append(dict(k=z["k"], best=np.minimum.accumulate(ex), rnd=rnd, last=ex, p=z["p"], work=work, file=os.path.basename(f)))
    return runs


def band(ax, x, Y, color, label, ls="-"):
    Y = np.array(Y); med = np.median(Y, 0)
    ax.fill_between(x, Y.min(0), Y.max(0), color=color, alpha=0.15, linewidth=0)
    ax.plot(x, med, color=color, label=label, linestyle=ls)
    return med


def slope(k, y):
    m = k >= k[-1] / 10
    return np.polyfit(np.log(k[m]), np.log(np.maximum(y[m], 1e-300)), 1)[0]


def fastpart(d):
    den = None; out = {}
    for f in glob.glob(os.path.join(DATA, f"fastpart_d{d}_g*_K*_s*.npz")):
        z = np.load(f); g = int(re.search(r"_g(\d+)_", f).group(1)); v = re.search(r"_(thm|fsp)_", f).group(1)
        if den is None:
            den = float(np.load(os.path.join(DATA, f"ref_d{d}.npz"))["J0"] - z["Jstar"])
        key = (g, float("%.3g" % float(z["work"])))  # runs placed by their work (budgets were set from an older work count)
        out.setdefault(key, {}).setdefault(v, []).append(((z["J"][-1] - z["Jstar"]) / den, (z["Jmean"][-1] - z["Jstar"]) / den, float(z["work"])))
    res = {}
    for key, byv in out.items():
        last = min(np.median([r[0] for r in rs]) for rs in byv.values())
        ces = min(np.median([r[1] for r in rs]) for rs in byv.values())
        res[key] = (last, ces, next(iter(byv.values()))[0][2])
    return res


rows = []
# E3: rate
fig, axes = plt.subplots(1, len(DIMS), figsize=(2.7 * len(DIMS), 2.7), sharey=True, squeeze=False); axes = axes[0]
for ax, d in zip(axes, DIMS):
    runs = load_fsp(d); k = runs[0]["k"]
    mb = band(ax, k, [r["best"] for r in runs], PAL[0], "best iterate")
    band(ax, k, [r["rnd"] for r in runs], PAL[1], "random iterate")
    ax.plot(k, mb[len(k) // 10] * (k / k[len(k) // 10]) ** (-1 / (2 * (2 + d))), color=MUTED, ls="--", lw=1.0, label=r"slope $-1/(2(2+d))$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("iteration $k$"); ax.set_title(f"$d={d}$", color=INK)
    if d == 1:
        ax.set_ylabel("relative excess"); ax.legend(loc="lower left", fontsize=8)
    for r in runs:
        rows.append(dict(exp="rate", d=d, run=r["file"], best_rel=f"{r['best'][-1]:.3e}", random_rel=f"{r['rnd'][-1]:.3e}", last_rel=f"{r['last'][-1]:.3e}",
                         slope_best=f"{slope(r['k'], r['best']):.3f}", slope_random=f"{slope(r['k'], r['rnd']):.3f}",
                         p_final=int(r["p"][-1]), p_max=int(r["p"].max()), work=f"{r['work'][-1]:.3e}"))
fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{SUB}_rate.pdf")); plt.close(fig)

# E4: swarm size
fig, ax = plt.subplots(figsize=(4.0, 2.8))
for d, c in zip(DIMS, PAL):
    runs = load_fsp(d); band(ax, runs[0]["k"], [r["p"] for r in runs], c, f"$d={d}$")
ax.set_xscale("log"); ax.set_xlabel("iteration $k$"); ax.set_ylabel("number of particles $p_k$"); ax.legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{SUB}_swarm.pdf")); plt.close(fig)

# E5: equal work. Colour = method and output; marker = grid size (small, medium, large)
fig, axes = plt.subplots(1, len(DIMS), figsize=(2.7 * len(DIMS), 3.3), sharey=True, squeeze=False); axes = axes[0]
MK = ["o", "s", "^"]
for ax, d in zip(axes, DIMS):
    runs = load_fsp(d)
    x = np.logspace(np.log10(max(r["work"][0] for r in runs)), np.log10(min(r["work"][-1] for r in runs)), 300)
    band(ax, x, [np.interp(x, r["work"], r["best"]) for r in runs], PAL[0], "FS&P best iterate")
    band(ax, x, [np.interp(x, r["work"], r["last"]) for r in runs], PAL[2], "FS&P last iterate")
    band(ax, x, [np.interp(x, r["work"], r["rnd"]) for r in runs], PAL[1], "FS&P random iterate")
    fp = fastpart(d)
    for g, mk in zip(sorted({g for g, _ in fp}), MK):
        pts = sorted((v[2], v[0], v[1]) for (gg, _), v in fp.items() if gg == g)
        w = [p[0] for p in pts]
        ax.plot(w, [p[1] for p in pts], color=PAL[3], marker=mk, ms=4.5, lw=1.0, mec="white", mew=0.6)
        ax.plot(w, [p[2] for p in pts], color=PAL[4], marker=mk, ms=4.5, lw=1.0, mec="white", mew=0.6)
        ax.annotate(f"{g}$^{d}$", (w[-1], pts[-1][1]), textcoords="offset points", xytext=(4, -2), fontsize=6.5, color=INK)
        for (gg, fb), v in fp.items():
            if gg == g:
                rows.append(dict(exp="work", d=d, run=f"FastPart grid {g}^{d} work {fb:.3g}", last_rel=f"{v[0]:.3e}", cesaro_rel=f"{v[1]:.3e}", work=f"{v[2]:.3e}"))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("work (samples $\\times$ particles)"); ax.set_title(f"$d={d}$", color=INK)
    if d == 1:
        ax.set_ylabel("relative excess")
from matplotlib.lines import Line2D
H = [Line2D([], [], color=PAL[0], label="FS&P best iterate ($\\nu_0=0$)"), Line2D([], [], color=PAL[2], label="FS&P last iterate"),
     Line2D([], [], color=PAL[1], label="FS&P random iterate (covered by the theory)"), Line2D([], [], color=PAL[3], marker="o", label="FastPart last iterate"),
     Line2D([], [], color=PAL[4], marker="o", label="FastPart Cesàro mean (covered by its theorem)")]
H += [Line2D([], [], color=MUTED, marker=m, ls="", label=l) for m, l in zip(MK, ("small grid", "medium grid", "large grid"))]
fig.legend(handles=H, loc="lower center", ncol=4 if len(DIMS) < 4 else 8, fontsize=7.5)
fig.tight_layout(rect=(0, 0.09 if len(DIMS) >= 4 else 0.16, 1, 1)); fig.savefig(os.path.join(FIG, f"{SUB}_work.pdf")); plt.close(fig)

keys = sorted({k for r in rows for k in r}, key=lambda s: ["exp", "d", "run"].index(s) if s in ("exp", "d", "run") else 3)
with open(os.path.join(R, f"summary_{SUB}.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
for d in DIMS:
    runs = load_fsp(d); fp = fastpart(d)
    Wd = float(np.median([r["work"][-1] for r in runs]))
    atW = [v for (g, w), v in fp.items() if abs(w / Wd - 1) < 0.02]
    print(f"d={d}: FS&P median rel best {np.median([r['best'][-1] for r in runs]):.2e}, random {np.median([r['rnd'][-1] for r in runs]):.2e}, last {np.median([r['last'][-1] for r in runs]):.2e}, "
          f"p_final {[int(r['p'][-1]) for r in runs]}, slope best {np.median([slope(r['k'], r['best']) for r in runs]):.2f} random {np.median([slope(r['k'], r['rnd']) for r in runs]):.2f}"
          + (f" | FastPart at W: best last {min(v[0] for v in atW):.2e}, best Cesaro {min(v[1] for v in atW):.2e}" if atW else ""))
