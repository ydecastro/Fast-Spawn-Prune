"""Deconvolution experiments of Sections 4.1 to 4.3: rates, swarm size, and FastPart against FS&P at
equal work, for d = 1..5.
Problem: fsp_core.Deconv on [0,1]^d, 3 spikes, amplitudes (0.5, 0.3, 0.2), s0 = 0.03, kappa = 0.1 ymax,
kernel width sigma (0.1 or 0.03 in the paper).
Reference: fsp_core.reference(local=True), a posteriori bound printed (sigma != 0.1: local grids 7^d,
30 insertion rounds, final weight solve).
FS&P: Algorithm 1 from nu_0 = 0, m_k = max(k,1), eps_k = min(alpha, 1/sqrt(max(k,1))), beta_k = beta0/max(k,1),
alpha = 0.5/ymax, beta0 = 2 sigma^2/ymax (chosen on d = 1 with sweep_steps.py, kept for every d), c_a = c sqrt(2a),
a = d/(2(2+d)), K iterations, seeds 0..4.
Work: FS&P fsp_core.fsp_work (m_k (p_k + 2) per iteration); FastPart n_grid^d x m x K'. FastPart (d <= 3):
uniform grid, total mass 1, m = K' samples per step, K' = sqrt(budget/n_grid^d), budget = W x fraction,
W = median FS&P work for this d; steps "thm" (alpha = sqrt(d/K'), eta = sqrt(d/K'^3)) and "fsp"
(alpha, beta0/K'); seeds 0..1 (sigma = 0.1) or 0. Finished runs are skipped. Outputs: results/sigma<sigma>/.
Environment variables: FASTPART_BUDGETS=1 (fractions of W, default 0.1,0.333,1,3; the paper table uses 1);
DECONV_GRIDS=8,16 runs only these grid sizes; DECONV_REVERSE=1 runs the largest budget first.
Usage: python run_deconv.py K [sigma [dims...]]; the paper uses K = 10000, sigma = 0.1 (dims 1..5) and
sigma = 0.03 (dims 1 2 3)."""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsp_core import Deconv, reference, fsp, fastpart_grid, fsp_work

K = int(sys.argv[1])
SIGMA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
DIMS = [int(x) for x in sys.argv[3:]] or [1, 2, 3, 4, 5]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"sigma{SIGMA}")
os.makedirs(OUT, exist_ok=True)
C = {1: [[0.3], [0.55], [0.8]], 2: [[0.3, 0.3], [0.7, 0.4], [0.45, 0.75]], 3: [[0.3, 0.3, 0.3], [0.7, 0.4, 0.6], [0.45, 0.75, 0.4]],
     4: [[0.3, 0.3, 0.3, 0.3], [0.7, 0.4, 0.6, 0.5], [0.45, 0.75, 0.4, 0.7]],
     5: [[0.3, 0.3, 0.3, 0.3, 0.6], [0.7, 0.4, 0.6, 0.5, 0.3], [0.45, 0.75, 0.4, 0.7, 0.5]]}
GRIDS = {1: [16, 64, 256], 2: [8, 16, 32], 3: [4, 8, 12]}
if os.environ.get("DECONV_GRIDS"):  # optional: run only these grid sizes (to split the FastPart runs over processes)
    GRIDS = {d: [g for g in GRIDS[d] if g in map(int, os.environ["DECONV_GRIDS"].split(","))] for d in GRIDS}
A, B = 0.5, 2.0
log = open(os.path.join(OUT, f"run_deconv_K{K}_d{''.join(map(str, DIMS))}.log" if SIGMA != 0.1 else f"run_deconv_K{K}.log"), "a")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
def work(z):
    return fsp_work(z)
pbs, W = {}, {}
for d in DIMS:
    pb = pbs[d] = Deconv(d, C[d], [0.5, 0.3, 0.2], sigma=SIGMA); t = time.time()
    if SIGMA == 0.1:
        w, T, Js, gap, mn = reference(pb, 0, fista_iters=5000, refine_iters=20000, rng=np.random.default_rng(123), local=True)
    else:  # narrower kernel: the minimiser has more atoms (see fsp_core.reference)
        w, T, Js, gap, mn = reference(pb, 0, fista_iters=5000, refine_iters=20000, beta=0.5 * pb.sigma**2 / pb.ymax,
                                      rng=np.random.default_rng(123), local=True, local_n=7, polish_rounds=30)
    say(f"d={d} reference J*={Js:.12f} J(0)={0.5*pb.f0sq:.6f} p={len(w)} certified_gap={gap:.3e} min_Jprime={mn:.3e} ({time.time()-t:.0f}s)")
    np.savez(os.path.join(OUT, f"ref_d{d}.npz"), w=w, T=T, J=Js, J0=0.5 * pb.f0sq, gap=gap, minJp=mn,
             params=json.dumps(dict(d=d, centers=C[d], amps=[0.5, 0.3, 0.2], s0=pb.s0, sigma=pb.sigma, kappa=pb.kappa, ymax=pb.ymax, M=pb.M)))
    alpha, beta0, a_exp = A / pb.ymax, B * pb.sigma**2 / pb.ymax, d / (2 * (2 + d))
    SEEDS = [int(x) for x in os.environ["FSP_SEEDS"].split(",")] if os.environ.get("FSP_SEEDS") else range(5)  # FSP_SEEDS=0,1: these seeds only
    for seed in SEEDS:
        f = os.path.join(OUT, f"fsp_d{d}_K{K}_s{seed}.npz")
        if not os.path.exists(f):
            t = time.time()
            r = fsp(pb, K, alpha=alpha, beta0=beta0, a_exp=a_exp, rng=np.random.default_rng(1000 * d + seed))
            np.savez(f, k=r["k"], J=r["J"], p=r["p"], eps=r["eps"], calls=r["calls"], Jstar=Js, J0=0.5 * pb.f0sq,
                     alpha=alpha, beta0=beta0, a=a_exp, c_a=pb.M * math.sqrt(2 * a_exp), wK=r["w"], TK=r["T"])
            say(f"  FS&P d={d} seed={seed}: ({time.time()-t:.0f}s)")
        z = np.load(f); ex = z["J"] - Js
        say(f"  FS&P d={d} seed={seed} K={K}: best excess {ex.min():.3e} (relative {ex.min()/(z['J0']-Js):.3e}), last {ex[-1]:.3e}, final p {z['p'][-1]}, max p {z['p'].max()}, work {work(z)[-1]:.3e}")
    if os.environ.get("FSP_ONLY"):  # FSP_ONLY=1: no FastPart runs (Figure 3 at a larger K)
        continue
    W[d] = float(np.median([work(np.load(os.path.join(OUT, f"fsp_d{d}_K{K}_s{s}.npz")))[-1] for s in range(5)]))
for d in [x for x in DIMS if x <= 3 and not os.environ.get("FSP_ONLY")]:
    pb = pbs[d]; Js = float(np.load(os.path.join(OUT, f"ref_d{d}.npz"))["J"])
    alpha, beta0 = A / pb.ymax, B * pb.sigma**2 / pb.ymax
    for ng in GRIDS[d]:
        BUD = tuple(float(x) for x in os.environ["FASTPART_BUDGETS"].split(",")) if os.environ.get("FASTPART_BUDGETS") else (0.1, 1 / 3, 1.0, 3.0)
        for fb in BUD[::-1 if os.environ.get("DECONV_REVERSE") else 1]:  # DECONV_REVERSE=1: largest budget first
            Kp = max(10, int(round(math.sqrt(fb * W[d] / ng**d))))
            for variant, (al, eta) in {"thm": (math.sqrt(d / Kp), math.sqrt(d / Kp**3)), "fsp": (alpha, beta0 / Kp)}.items():
                for seed in range(2 if SIGMA == 0.1 else 1):
                    f = os.path.join(OUT, f"fastpart_d{d}_g{ng}_{variant}_K{Kp}_s{seed}.npz")
                    if not os.path.exists(f) and not os.path.exists(f + ".lock"):
                        open(f + ".lock", "w").close(); t = time.time()
                        r = fastpart_grid(pb, ng, Kp, m=Kp, alpha=al, eta=eta, rng=np.random.default_rng(5000 * d + seed), record_every=max(1, Kp // 200))
                        np.savez(f, k=r["k"], J=r["J"], Jmean=r["Jmean"], calls=r["calls"], p=r["p"], Jstar=Js, alpha=al, eta=eta, m=Kp,
                                 work=r["p"] * Kp * Kp, budget_fraction=fb, W_fsp=W[d])
                        os.remove(f + ".lock")
                        say(f"  FastPart d={d} grid={ng}^{d} budget={fb:.2f}W K'={Kp} steps={variant} seed={seed}: last excess {r['J'][-1]-Js:.3e}, Cesaro-mean excess {r['Jmean'][-1]-Js:.3e} ({time.time()-t:.0f}s)")
say("done")
