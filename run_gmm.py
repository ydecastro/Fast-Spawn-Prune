"""Gaussian mixture of Section 4.4: K = 25 means on a circle of radius 30, Dirichlet weights,
n = 30000, 80/20 split, tau = 0.1, kappa = 1e-4; the data are generated as in
the notebooks of an earlier version of this work, not included (torch seeds 31415, 42, 0).
Methods, 5 seeds each, K_it iterations:
  An  Algorithm 1 (analyzed rules) on the normalized problem: (H_P) needs K(t,t) = 1, and here
      K(t,t) = K0 = 1/(4 pi (1 + tau^2)) = 0.079, so phi_t is divided by sqrt(K0). Horizon-free schedules
      of Theorem 3: m_k = max(k,1), eps_k = min(alpha', 1/sqrt(max(k,1))), beta_k = beta0/max(k,1);
      weights w <- w exp(-alpha hat J'), positions projected on X = [-40, 40]^2; one uniform birth U on X
      with mass eps_k (normalized units) if hat J'(U) <= c_a sqrt(log m_k/m_k); one uniform death draw V
      removed if hat J'(V) >= 0 and its normalized weight is <= sqrt(2) eps_k. Constants: alpha = 0.5/ymax,
      beta0 = 2 s2k/ymax, alpha' = alpha sqrt(K0), c_a = M sqrt(2a), M = 1/(2 pi s2s), a = 1/4 (in the
      original units). Initial swarm: 20 particles N(0, 15^2 I) of weight 1/20, as in the notebooks of an earlier version of this work.
  Bn  same as An from nu_0 = 0.
  A, B  same as An, Bn without the normalization (not used in the paper).
  C  rule of the notebooks of an earlier version of this work (reimplemented, a heuristic), mini-batch 256: r <- r - eta_w J'
     with a = r^2 (floor 1e-6), positions theta <- theta - eta grad J'; every 500 iterations after 10000,
     removal of the particle of largest score 2 J'/(a K(0)) if above 5; every 2000 iterations after 5000,
     birth at the argmin of the exact J' over 1000 candidates N(0, 15^2 I) if below 5 sqrt(2 log 256/256),
     weight |J'|/K(0); birth and death decisions use the exact certificate on the training set.
Outputs: results/gmm/gmm_<method>_K<K_it>_s<seed>.npz (history columns: k, train loss, 2 x test
proximity, p, deaths, births, time, work = samples x particles evaluated) and a summary line in the log.
Usage: python run_gmm.py K_it [methods] [seeds]; the paper uses K_it = 8000 for An,Bn and 200000 for C."""
import math, os, sys, time
import numpy as np
import torch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "gmm")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

# ---- data, exactly as the notebooks of an earlier version of this work ----
K_true, R = 25, 30
angles = torch.linspace(0, 2 * torch.pi, K_true + 1)[:-1]
true_means = R * torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
torch.manual_seed(31415)
true_weights = torch.distributions.Dirichlet(torch.ones(K_true)).sample()
torch.manual_seed(42)
probs = true_weights / true_weights.sum()
idx = torch.multinomial(probs, 30000, replacement=True)
Xall = true_means[idx] + torch.randn(30000, 2)
torch.manual_seed(0)
perm = torch.randperm(30000)
Xtr = Xall[perm[6000:]].double().numpy(); Xte = Xall[perm[:6000]].double().numpy()
tau, kappa = 0.1, 1e-4
s2k, s2s = 2 * (1 + tau**2), 1 + 2 * tau**2
K0 = 1 / (2 * math.pi * s2k)
LO = (-40.0, 40.0)


def gauss(A, B, s2):
    D = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.exp(-D / (2 * s2)) / (2 * math.pi * s2)


def S_exact(T, X, chunk=4000):
    out = np.zeros(len(T))
    for i in range(0, len(X), chunk):
        out += gauss(T, X[i:i + chunk], s2s).sum(1)
    return out / len(X)


def offset(X, chunk=3000):
    s = 0.0
    for i in range(0, len(X), chunk):
        s += gauss(X[i:i + chunk], X, 2 * tau**2).sum()
    return 0.5 * s / len(X) ** 2


OFF_TR, OFF_TE = offset(Xtr), offset(Xte)
_g = np.linspace(-40, 40, 161)
_G = np.stack(np.meshgrid(_g, _g, indexing="ij"), -1).reshape(-1, 2)
YMAX = float(max(S_exact(_G[i:i + 2000], Xtr).max() for i in range(0, len(_G), 2000)))  # by blocks of the grid: same value, smaller memory peak
VERBOSE = os.environ.get("GMM_VERBOSE") == "1"


def loss(a, T, X, off):
    if len(a) == 0:
        return off
    return off + 0.5 * a @ gauss(T, T, s2k) @ a - a @ S_exact(T, X) + kappa * a.sum()


def jp_exact(a, T, Q):
    v = kappa - S_exact(Q, Xtr)
    if len(a):
        v += gauss(Q, T, s2k) @ a
    return v


def jp_grad_exact(a, T, Q):
    # grad_q of kappa + sum_j a_j N(q; t_j, s2k) - mean_i N(X_i; q, s2s)
    g = np.zeros_like(Q)
    if len(a):
        G = gauss(Q, T, s2k) * a
        g -= (G[:, :, None] * (Q[:, None, :] - T[None, :, :])).sum(1) / s2k
    return g


def mb_terms(Q, Xb, chunk=1000):
    # chunked over the mini-batch: the p x m x 2 intermediates reached 2 GB when the swarm was large
    m = len(Xb); S = np.zeros(len(Q)); gS = np.zeros((len(Q), 2))
    for i in range(0, m, chunk):
        G = gauss(Q, Xb[i:i + chunk], s2s)
        S += G.sum(1); gS += (G[:, :, None] * (Xb[None, i:i + chunk, :] - Q[:, None, :])).sum(1)
    return S / m, gS / (m * s2s)


def run(method, K_it, seed, m=256, log_every=None):
    log_every = log_every or max(1, K_it // 200)
    rng = np.random.default_rng(seed)
    torch.manual_seed(314 + seed)
    norm = method.endswith("n"); base = method[0]
    if base == "B":
        a, T = np.zeros(0), np.zeros((0, 2))
    else:
        T = (15.0 * torch.randn(20, 2)).double().numpy(); a = np.full(20, 1 / 20)
    M = 1 / (2 * math.pi * s2s); c_a = M * math.sqrt(2 * 0.25)
    eps = 1 / math.sqrt(K_it)
    if base in ("A", "B"):
        alpha, beta0 = 0.5 / YMAX, 2 * s2k / YMAX
        alpha_eps = 0.5 * math.sqrt(K0) / YMAX if norm else alpha  # cap of eps_k (alpha of the normalized problem)
        unit = 1 / math.sqrt(K0) if norm else 1.0  # one unit of normalized mass in original units
    else:
        alpha, beta = 0.5 / (1 / (2 * math.pi * s2s)), 0.5
    deaths = births = 0; work = 0
    hist = []
    t0 = time.time()
    for k in range(K_it):
        if base in ("A", "B"):
            m = max(k, 1); eps = min(alpha_eps, 1 / math.sqrt(m)); beta = beta0 / m
            if len(a):
                Xb = Xtr[rng.integers(0, len(Xtr), m)]
                Sh, gS = mb_terms(T, Xb)
                Kt = gauss(T, T, s2k)
                jp = kappa + Kt @ a - Sh
                gr = jp_grad_exact(a, T, T) - gS
                work += len(a) * m
                a = a * np.exp(-alpha * jp)
                T = np.clip(T - beta * gr, *LO)
            Xb = Xtr[rng.integers(0, len(Xtr), m)]
            work += 2 * m
            thr = c_a * math.sqrt(math.log(m) / m)
            U = rng.uniform(*LO, size=(1, 2))
            jU = kappa - mb_terms(U, Xb)[0][0] + (gauss(U, T, s2k) @ a)[0] if len(a) else kappa - mb_terms(U, Xb)[0][0]
            if len(a):
                v = rng.integers(len(a))
                jV = kappa - mb_terms(T[v:v + 1], Xb)[0][0] + (gauss(T[v:v + 1], T, s2k) @ a)[0]
                if jV >= 0 and a[v] <= math.sqrt(2) * eps * unit:
                    a = np.delete(a, v); T = np.delete(T, v, 0); deaths += 1
            if jU <= thr:
                a = np.append(a, eps * unit); T = np.vstack([T, U]); births += 1
        else:  # C: rules of the notebooks of an earlier version of this work
            r = np.sqrt(a)
            Xb = Xtr[rng.integers(0, len(Xtr), m)]
            Sh, gS = mb_terms(T, Xb)
            jp = kappa + gauss(T, T, s2k) @ a - Sh
            gr = jp_grad_exact(a, T, T) - gS
            work += len(a) * m
            r = np.maximum(r - 0.5 * jp, 1e-6)
            T = T - 0.5 * gr
            a = r**2
            if k >= 10000 and k % 500 == 0 and len(a) > 1:
                work += len(a) * len(Xtr)
                sc = 2 * jp_exact(a, T, T) / (np.maximum(a, 1e-10) * K0)
                i = int(np.argmax(sc))
                if sc[i] > 5.0:
                    a = np.delete(a, i); T = np.delete(T, i, 0); deaths += 1
            if k >= 5000 and k % 2000 == 0:
                cand = 15.0 * rng.standard_normal((1000, 2))
                work += 1000 * len(Xtr)
                jc = jp_exact(a, T, cand)
                i = int(np.argmin(jc))
                if jc[i] < 5.0 * math.sqrt(2 * math.log(256) / 256):
                    a = np.append(a, math.sqrt(max(abs(jc[i]) / K0, 1e-6)) ** 2); T = np.vstack([T, cand[i]]); births += 1
        if k % log_every == 0 or k == K_it - 1:
            hist.append((k, loss(a, T, Xtr, OFF_TR), 2 * (loss(a, T, Xte, OFF_TE) - kappa * a.sum()), len(a), deaths, births, time.time() - t0, work))
            if VERBOSE:
                print(f"    {method} s{seed} k={k} loss {hist[-1][1]:.6f} p {len(a)} deaths {deaths} births {births} t {hist[-1][6]:.0f}s", flush=True)
    h = np.array(hist)
    np.savez(os.path.join(OUT, f"gmm_{method}_K{K_it}_s{seed}.npz"), hist=h, a=a, T=T, eps=eps, alpha=alpha, beta=beta, c_a=c_a, m=m)
    return h[-1]


if __name__ == "__main__":
    K_it = int(sys.argv[1])
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A", "B", "C"]
    seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(5))
    with open(os.path.join(OUT, f"run_gmm_K{K_it}.log"), "a") as lg:
        for meth in methods:
            for s in seeds:
                if os.path.exists(os.path.join(OUT, f"gmm_{meth}_K{K_it}_s{s}.npz")):
                    print(f"method={meth} seed={s} K={K_it}: exists, skipped", flush=True); continue
                r = run(meth, K_it, s)
                line = f"method={meth} seed={s} K={K_it}: loss {r[1]:.6f} prox_test {r[2]:.6f} p {int(r[3])} deaths {int(r[4])} births {int(r[5])} time {r[6]:.0f}s"
                print(line, flush=True); lg.write(line + "\n"); lg.flush()
