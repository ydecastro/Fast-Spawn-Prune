"""Algorithm 1 from nu_0 = 0 on the Gaussian mixture (normalized problem, K(t,t) = 1) with tunable
constants, and the stochastic CPGD without birth and death as the reference level. Data, model and helpers
are those of run_gmm.py (imported). Constants in the original units of run_gmm.py; the normalization
(phi_t / sqrt(K0)) acts through the mass unit of births and deaths.
  alg1   nu_0 = 0; m_k = max(k,1), eps_k = min(cap, 1/sqrt(m_k)) with cap = EPS_CAP * 0.5 sqrt(K0)/ymax,
         beta_k = beta0/m_k with beta0 = BETA_FAC * 2 s2k/ymax, alpha = ALPHA_FAC * 0.5/ymax; birth of one
         uniform U on [-DOM, DOM]^2 with mass eps_k (normalized units) if hat J'(U) <= c_a sqrt(log m_k/m_k),
         c_a = CA_FAC * M/sqrt(2) (M/sqrt(2) is the value of the theory for a = 1/4); death of one uniform V
         if hat J'(V) >= 0 and its normalized weight <= sqrt(2) eps_k.
  nobd   stochastic CPGD without birth and death from 20 particles N(0, 15^2 I) of weight 1/20
         (same alpha, beta_k, m_k as alg1).
Outputs: results/gmm_alg1/<tag>_K<K>_s<seed>.npz (hist: k, train loss, 2 x test proximity, p, deaths,
births, time, work; a, T; constants) and a line in results/gmm_alg1/log.txt.
Usage: python run_gmm_alg1.py alg1|nobd K seeds [CA_FAC ALPHA_FAC BETA_FAC EPS_CAP DOM]"""
import math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_gmm import Xtr, Xte, gauss, mb_terms, jp_grad_exact, loss, OFF_TR, OFF_TE, YMAX, K0, kappa, s2k, s2s  # noqa
import torch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "gmm_alg1")
os.makedirs(OUT, exist_ok=True)


def run(method, K_it, seed, CA=1.0, AF=1.0, BF=1.0, EC=1.0, DOM=40.0, log_every=None):
    log_every = log_every or max(1, K_it // 400)
    rng = np.random.default_rng(seed); torch.manual_seed(314 + seed)
    if method == "alg1":
        a, T = np.zeros(0), np.zeros((0, 2))
    else:
        T = (15.0 * torch.randn(20, 2)).double().numpy(); a = np.full(20, 1 / 20)
    M = 1 / (2 * math.pi * s2s); c_a = CA * M / math.sqrt(2)
    alpha, beta0 = AF * 0.5 / YMAX, BF * 2 * s2k / YMAX
    cap = EC * 0.5 * math.sqrt(K0) / YMAX; unit = 1 / math.sqrt(K0)
    LO = (-DOM, DOM)
    deaths = births = 0; work = 0; hist = []; t0 = time.time()
    for k in range(K_it):
        m = max(k, 1); eps = min(cap, 1 / math.sqrt(m)); beta = beta0 / m
        if len(a):
            Xb = Xtr[rng.integers(0, len(Xtr), m)]
            Sh, gS = mb_terms(T, Xb)
            jp = kappa + gauss(T, T, s2k) @ a - Sh
            gr = jp_grad_exact(a, T, T) - gS
            work += len(a) * m
            a = a * np.exp(-alpha * jp)
            T = np.clip(T - beta * gr, *LO)
        if method == "alg1":
            Xb = Xtr[rng.integers(0, len(Xtr), m)]
            work += 2 * m
            thr = c_a * math.sqrt(math.log(m) / m)
            U = rng.uniform(*LO, size=(1, 2))
            jU = kappa - mb_terms(U, Xb)[0][0] + ((gauss(U, T, s2k) @ a)[0] if len(a) else 0.0)
            if len(a):
                v = rng.integers(len(a))
                jV = kappa - mb_terms(T[v:v + 1], Xb)[0][0] + (gauss(T[v:v + 1], T, s2k) @ a)[0]
                if jV >= 0 and a[v] <= math.sqrt(2) * eps * unit:
                    a = np.delete(a, v); T = np.delete(T, v, 0); deaths += 1
            if jU <= thr:
                a = np.append(a, eps * unit); T = np.vstack([T, U]); births += 1
        if k % log_every == 0 or k == K_it - 1:
            hist.append((k, loss(a, T, Xtr, OFF_TR), 2 * (loss(a, T, Xte, OFF_TE) - kappa * a.sum()), len(a), deaths, births, time.time() - t0, work))
    h = np.array(hist)
    tag = f"{method}_CA{CA:g}_A{AF:g}_B{BF:g}_E{EC:g}_D{DOM:g}" if method == "alg1" else f"nobd_A{AF:g}_B{BF:g}"
    np.savez(os.path.join(OUT, f"{tag}_K{K_it}_s{seed}.npz"), hist=h, a=a, T=T, c_a=c_a, alpha=alpha, beta0=beta0, cap=cap, DOM=DOM, params=[CA, AF, BF, EC, DOM])
    return tag, h[-1]


if __name__ == "__main__":
    method, K_it = sys.argv[1], int(sys.argv[2])
    seeds = [int(x) for x in sys.argv[3].split(",")]
    pars = [float(x) for x in sys.argv[4:9]] if len(sys.argv) > 4 else []
    for s in seeds:
        tag_guess = (f"alg1_CA{pars[0]:g}_A{pars[1]:g}_B{pars[2]:g}_E{pars[3]:g}_D{pars[4]:g}" if method == "alg1" and pars else
                     (f"nobd_A{pars[1]:g}_B{pars[2]:g}" if method == "nobd" and pars else None))
        if tag_guess and os.path.exists(os.path.join(OUT, f"{tag_guess}_K{K_it}_s{s}.npz")):
            print(f"{tag_guess} seed={s} K={K_it}: exists, skipped", flush=True); continue
        tag, r = run(method, K_it, s, *pars)
        line = f"{tag} seed={s} K={K_it}: loss {r[1]:.6f} prox_test {r[2] / 2:.6f} p {int(r[3])} deaths {int(r[4])} births {int(r[5])} time {r[6]:.0f}s work {r[7]:.3e}"
        print(line, flush=True)
        with open(os.path.join(OUT, "log.txt"), "a") as lg:
            lg.write(line + "\n")
