"""FastPart in d = 4, 5 at equal work (complement of run_deconv.py, same problem and conventions,
sigma = 0.1). Budget W (median FS&P work for this d, fsp_core.fsp_work), steps "thm", seed 0,
grids d = 4: 3, 4, 6; d = 5: 3, 4. Finished runs are skipped.
Usage: python run_fastpart_hd.py K (after run_deconv.py K)"""
import math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsp_core import Deconv, fastpart_grid, fsp_work
from conf import C5 as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sigma0.1")
K = int(sys.argv[1])
log = open(os.path.join(OUT, f"run_deconv_K{K}.log"), "a")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
for d, grids in ((4, [3, 4, 6]), (5, [3, 4])):
    pb = Deconv(d, C[d], [0.5, 0.3, 0.2]); Js = float(np.load(os.path.join(OUT, f"ref_d{d}.npz"))["J"])
    W = float(np.median([fsp_work(z)[-1]
                         for z in (np.load(os.path.join(OUT, f"fsp_d{d}_K{K}_s{s}.npz")) for s in range(5))]))
    for ng in grids:
        Kp = max(10, int(round(math.sqrt(W / ng**d)))); seed = 0
        f = os.path.join(OUT, f"fastpart_d{d}_g{ng}_thm_K{Kp}_s{seed}.npz")
        if os.path.exists(f):
            continue
        t = time.time()
        r = fastpart_grid(pb, ng, Kp, m=Kp, alpha=math.sqrt(d / Kp), eta=math.sqrt(d / Kp**3), rng=np.random.default_rng(5000 * d + seed), record_every=max(1, Kp // 200))
        np.savez(f, k=r["k"], J=r["J"], Jmean=r["Jmean"], calls=r["calls"], p=r["p"], Jstar=Js, alpha=math.sqrt(d / Kp), eta=math.sqrt(d / Kp**3),
                 m=Kp, work=r["p"] * Kp * Kp, budget_fraction=1.0, W_fsp=W)
        say(f"  FastPart d={d} grid={ng}^{d} budget=1.00W K'={Kp} steps=thm seed={seed}: last excess {r['J'][-1]-Js:.3e}, Cesaro-mean excess {r['Jmean'][-1]-Js:.3e} ({time.time()-t:.0f}s)")
say("done (d = 4, 5)")
