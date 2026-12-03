"""Sensitivity of FS&P (Algorithm 1, horizon-free schedules, nu_0 = 0) to the constants alpha and beta0
(appendix table). alpha = A/ymax, beta0 = B sigma^2/ymax, A in {0.25, 0.5, 1}, B in {0.05, 0.5, 2, 10},
sigma = 0.1, seeds 0..2. Reads the reference results/sigma0.1/ref_d{d}.npz written by run_deconv.py.
Prints the median relative excess (J - J*)/(J(0) - J*). Raw outputs: results/sweep/*.npz.
Usage: python sweep_steps.py K [dims...]; the paper uses K = 10000, dims 1 2."""
import math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsp_core import Deconv, fsp
from conf import C
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(os.path.join(OUT, "sweep"), exist_ok=True)
K = int(sys.argv[1]); dims = [int(x) for x in sys.argv[2:]] or [1, 2]
log = open(os.path.join(OUT, f"sweep_steps_K{K}.log"), "a")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
for d in dims:
    pb = Deconv(d, C[d], [0.5, 0.3, 0.2]); ref = np.load(os.path.join(OUT, "sigma0.1", f"ref_d{d}.npz")); Js, den = float(ref["J"]), float(ref["J0"] - ref["J"])
    for A in (0.25, 0.5, 1.0):
        for B in (0.05, 0.5, 2.0, 10.0):
            res = []
            for seed in range(3):
                f = os.path.join(OUT, "sweep", f"fsp_d{d}_A{A}_B{B}_K{K}_s{seed}.npz")
                if not os.path.exists(f):
                    r = fsp(pb, K, alpha=A / pb.ymax, beta0=B * pb.sigma**2 / pb.ymax, a_exp=d / (2 * (2 + d)), rng=np.random.default_rng(1000 * d + seed))
                    np.savez(f, k=r["k"], J=r["J"], p=r["p"], calls=r["calls"], Jstar=Js, A=A, B=B)
                z = np.load(f); ex = (z["J"] - Js) / den
                res.append((ex.min(), ex[-1], z["p"][-1], z["p"].max()))
            res = np.array(res)
            say(f"d={d} A={A} B={B}: best relative excess {np.median(res[:,0]):.2e} [{res[:,0].min():.1e},{res[:,0].max():.1e}], last {np.median(res[:,1]):.2e}, final p {res[:,2].astype(int).tolist()}, max p {res[:,3].astype(int).tolist()}")
say("done")
