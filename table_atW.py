"""Table 1 of the paper (Section 4.3): relative excess at work W (median FS&P work after K iterations,
counted with fsp_core.fsp_work). FS&P: medians over 5 seeds of the best, last and random iterates.
FastPart: runs whose work is within 2 % of W; for each grid, the better of the two step choices of the
median over seeds; then the best grid, separately for the last iterate and for the Cesaro mean.
Writes figs/table_atW.tex. Usage: python table_atW.py"""
import glob, math, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsp_core import fsp_work

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figs", "table_atW.tex")


def tex(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


KROW = {("sigma0.1", d): (100000 if d <= 3 else 10000) for d in range(1, 6)} | {("sigma0.03", d): 10000 for d in range(1, 4)}
rows = []
for sub, sig, dims in (("sigma0.1", "0.1", range(1, 6)), ("sigma0.03", "0.03", range(1, 4))):
    for d in dims:
        best, last, rnd, Ws = [], [], [], []
        for f in sorted(glob.glob(os.path.join(R, sub, f"fsp_d{d}_K{KROW[(sub, d)]}_s*.npz"))):
            z = np.load(f); ex = (z["J"] - z["Jstar"]) / float(z["J0"] - z["Jstar"])
            best.append(ex.min()); last.append(ex[-1]); rnd.append((np.cumsum(z["eps"] * ex) / np.cumsum(z["eps"]))[-1])
            Ws.append(fsp_work(z)[-1])
        W = float(np.median(Ws)); den = None; fp = {}
        for f in glob.glob(os.path.join(R, sub, f"fastpart_d{d}_g*_K*_s*.npz")):
            z = np.load(f)
            if abs(float(z["work"]) / W - 1) > 0.02:
                continue
            g = int(re.search(r"_g(\d+)_", f).group(1)); v = re.search(r"_(thm|fsp)_", f).group(1)
            den = den or float(np.load(os.path.join(R, sub, f"ref_d{d}.npz"))["J0"] - z["Jstar"])
            fp.setdefault(g, {}).setdefault(v, []).append(((z["J"][-1] - z["Jstar"]) / den, (z["Jmean"][-1] - z["Jstar"]) / den))
        per_grid = {g: (min(np.median([r[0] for r in rs]) for rs in byv.values()), min(np.median([r[1] for r in rs]) for rs in byv.values())) for g, byv in fp.items()}
        if not per_grid:
            print(f"sigma={sig} d={d}: no FastPart run at W"); continue
        gl = min(per_grid, key=lambda g: per_grid[g][0]); gc = min(per_grid, key=lambda g: per_grid[g][1])
        gmin = min(per_grid)
        beat = sorted(g**d for g, v in per_grid.items() if v[0] < np.median(last))
        print(f"sigma={sig} d={d} W={W:.2e}: FS&P best {np.median(best):.1e} last {np.median(last):.1e} random {np.median(rnd):.1e} | "
              f"FastPart last {per_grid[gl][0]:.1e} (q={gl}) Cesaro {per_grid[gc][1]:.1e} (q={gc}) coarsest q={gmin}: last {per_grid[gmin][0]:.1e}; "
              f"grid sizes beating FS&P last: {beat}")
        rows.append(f"${sig}$ & ${d}$ & $10^{{{int(round(math.log10(KROW[(sub, d)])))}}}$ & {tex(np.median(best))} & {tex(np.median(last))} & {tex(np.median(rnd))} & "
                    f"{tex(per_grid[gl][0])} ($q={gl}$) & {tex(per_grid[gc][1])} ($q={gc}$)\\\\")
body = "\n".join(rows[:5]) + "\n\\midrule\n" + "\n".join(rows[5:])
os.makedirs(os.path.dirname(OUT), exist_ok=True); open(OUT, "w").write(r"""\begin{table}[t]
\centering
\caption{Relative excess at work $W$, the median work of \textsf{FS\&P} after $K$ iterations. \textsf{FS\&P}: median over $5$ seeds. FastPart: best grid $q^d$ and step choice, median over $2$ seeds ($\sigma=0.1$, $d\le3$) or one seed. The best iterate needs the value of $J$; the random iterate of \textsf{FS\&P} and the Cesàro mean of FastPart are the outputs whose guarantee can be computed without it.}
\label{tab:exp_atW}
\small
\begin{tabular}{cccccccc}
\toprule
 & & & \multicolumn{3}{c}{\textsf{FS\&P}} & \multicolumn{2}{c}{FastPart}\\
\cmidrule(lr){4-6}\cmidrule(lr){7-8}
$\sigma$ & $d$ & $K$ & best & last & random & last & Cesàro\\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print("written", OUT)
