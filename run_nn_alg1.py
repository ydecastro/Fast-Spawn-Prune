"""Algorithm 1 on the California Housing network with a tuned c_a, and the stochastic CPGD without
birth and death as the reference level. Data, model and helpers are those of run_nn.py (imported). (H_P)
does not hold here (kernel not normalized, not bounded below): a test of the rule outside its assumptions.
  alg1   nu_0 = 0 (or INIT neurons on the unit sphere with weight 10/300); m_k = max(k,1),
         eps_k = min(EPS_CAP, 1/sqrt(m_k)), beta_k = BETA/m_k, weights w <- w exp(-ALPHA hat J'); birth of
         one uniform U in the unit ball with mass eps_k if hat J'(U) <= CA sqrt(log m_k/m_k); death of one
         uniform V if hat J'(V) >= 0 and w_V <= sqrt(2) eps_k.
  nobd   same updates without birth and death, from 300 neurons.
Outputs: results/nn_alg1/<tag>_K<K>_s<seed>.npz (hist: k, train loss, train MSE, test MSE, p, deaths,
births, time, work) and a line in results/nn_alg1/log.txt.
Usage: python run_nn_alg1.py alg1|nobd K seeds [CA ALPHA BETA EPS_CAP INIT]"""
import math, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_nn import Xtr, Xte, ytr, yte, D, KAPPA, phi, stats, jp_and_grad, proj_ball  # noqa

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "nn_alg1")
os.makedirs(OUT, exist_ok=True)


def run(method, K_it, seed, CA=0.01, ALPHA=0.1, BETA=0.01, EC=0.1, INIT=0, log_every=None):
    log_every = log_every or max(1, K_it // 400)
    g = torch.Generator().manual_seed(seed)
    n = len(Xtr)
    if method == "nobd" or INIT > 0:
        p0 = 300 if method == "nobd" else int(INIT)
        T = torch.randn(p0, D, generator=g); T = T / T.norm(dim=1, keepdim=True); w = torch.full((p0,), 10 / 300)
    else:
        T = torch.zeros(0, D); w = torch.zeros(0)
    deaths = births = 0; work = 0; hist = []; t0 = time.time()
    for k in range(K_it):
        m = max(k, 1); eps = min(EC, 1 / math.sqrt(m)); beta = BETA / m
        idx = torch.randint(0, n, (m,), generator=g)
        if len(w):
            jp, gr = jp_and_grad(w, T, Xtr[idx], ytr[idx])
            w = w * torch.exp(-ALPHA * jp)
            T = proj_ball(T - beta * gr)
            work += len(w) * m
        if method == "alg1":
            idx2 = torch.randint(0, n, (m,), generator=g); work += 2 * m
            thr = CA * math.sqrt(math.log(m) / m)
            U = torch.randn(1, D, generator=g); U = U / U.norm() * torch.rand(1, generator=g) ** (1 / D)
            jU, _ = jp_and_grad(w, T, Xtr[idx2], ytr[idx2], U)
            if len(w):
                v = int(torch.randint(0, len(w), (1,), generator=g))
                jV, _ = jp_and_grad(w, T, Xtr[idx2], ytr[idx2], T[v:v + 1])
                if jV.item() >= 0 and w[v].item() <= math.sqrt(2) * eps:
                    keep = torch.arange(len(w)) != v; w, T = w[keep], T[keep]; deaths += 1
            if jU.item() <= thr:
                w = torch.cat([w, torch.tensor([eps])]); T = torch.cat([T, U]); births += 1
        if k % log_every == 0 or k == K_it - 1:
            L, mse = stats(w, T, Xtr, ytr); _, mte = stats(w, T, Xte, yte)
            hist.append((k, L, mse, mte, len(w), deaths, births, time.time() - t0, work))
    h = np.array(hist)
    tag = f"alg1_CA{CA:g}_A{ALPHA:g}_B{BETA:g}_E{EC:g}_I{INIT:g}" if method == "alg1" else f"nobd_A{ALPHA:g}_B{BETA:g}"
    np.savez(os.path.join(OUT, f"{tag}_K{K_it}_s{seed}.npz"), hist=h, w=w.numpy(), T=T.numpy(), params=[CA, ALPHA, BETA, EC, INIT])
    return tag, h[-1]


if __name__ == "__main__":
    method, K_it = sys.argv[1], int(sys.argv[2])
    seeds = [int(x) for x in sys.argv[3].split(",")]
    pars = [float(x) for x in sys.argv[4:9]] if len(sys.argv) > 4 else []
    for s in seeds:
        tag_guess = (f"alg1_CA{pars[0]:g}_A{pars[1]:g}_B{pars[2]:g}_E{pars[3]:g}_I{pars[4]:g}" if method == "alg1" and pars else
                     (f"nobd_A{pars[1]:g}_B{pars[2]:g}" if method == "nobd" and pars else None))
        if tag_guess and os.path.exists(os.path.join(OUT, f"{tag_guess}_K{K_it}_s{s}.npz")):
            print(f"{tag_guess} seed={s} K={K_it}: exists, skipped", flush=True); continue
        tag, r = run(method, K_it, s, *pars)
        line = f"{tag} seed={s} K={K_it}: loss {r[1]:.6f} mse_train {r[2]:.6f} mse_test {r[3]:.6f} p {int(r[4])} deaths {int(r[5])} births {int(r[6])} time {r[7]:.0f}s work {r[8]:.3e}"
        print(line, flush=True)
        with open(os.path.join(OUT, "log.txt"), "a") as lg:
            lg.write(line + "\n")
