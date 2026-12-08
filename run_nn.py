"""Two-layer ReLU network on California Housing: data, model and helpers (train/test split 90/10
random_state=314, StandardScaler on inputs, raw targets, theta = (w, b) in the unit ball of R^9,
kappa = 5e-4). The methods of this file (A: fixed-horizon birth and death with the theoretical c_a; C: the
rule of the notebooks of an earlier version of this work, reimplemented) are not used in the paper; run_nn_alg1.py imports the
helpers. Usage: python run_nn.py K_it methods seeds"""
import math, os, sys, time
import numpy as np
import torch
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "nn")
os.makedirs(OUT, exist_ok=True)
h = fetch_california_housing()
Xtr, Xte, ytr, yte = train_test_split(h.data, h.target, test_size=0.1, random_state=314)
sc = StandardScaler(); Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
Xtr, Xte = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
ytr, yte = torch.tensor(ytr, dtype=torch.float32), torch.tensor(yte, dtype=torch.float32)
KAPPA, D = 5e-4, 9


def phi(T, X):
    return torch.relu(T[:, :-1] @ X.T + T[:, -1:])


def stats(w, T, X, y):
    if len(w) == 0:
        return 0.5 * (y**2).mean().item(), (y**2).mean().item()
    f = w @ phi(T, X)
    mse = ((f - y) ** 2).mean().item()
    return 0.5 * mse + KAPPA * w.sum().item(), mse


def jp_and_grad(w, T, X, y, Q=None):
    """J'(q) = kappa + mean_k (f(x_k) - y_k) phi_q(x_k) and its gradient in q, at q in Q (default T)."""
    Q = T if Q is None else Q
    res = (w @ phi(T, X) - y) if len(w) else -y
    P = phi(Q, X)
    jp = KAPPA + (P * res).mean(1)
    mask = (P > 0).float() * res
    g = torch.cat([mask @ X / len(X), mask.mean(1, keepdim=True)], 1)
    return jp, g


def proj_ball(T):
    return T / torch.clamp(T.norm(dim=1, keepdim=True), min=1.0)


def run(method, K_it, seed, m=256, log_every=5000):
    g = torch.Generator().manual_seed(seed)
    T = torch.randn(300, D, generator=g); T = T / T.norm(dim=1, keepdim=True)
    w = torch.full((300,), 10 / 300)
    eps = 1 / math.sqrt(K_it)
    M = float((ytr.abs() * (Xtr.norm(dim=1) + 1)).max())
    c_a = M * math.sqrt(2 * 9 / 22)
    thr_A = c_a * math.sqrt(math.log(m) / m)
    thr_C = 2 * math.sqrt(9 * math.log(256) / 256)
    deaths = births = 0
    hist = []; t0 = time.time()
    n = len(Xtr)
    for k in range(K_it):
        idx = torch.randint(0, n, (m,), generator=g)
        if len(w):
            jp, gr = jp_and_grad(w, T, Xtr[idx], ytr[idx])
            w = torch.clamp(w * torch.exp(-0.1 * jp), min=1e-9 if method == "C" else 0.0)
            T = proj_ball(T - 0.01 * gr)
        if method == "A":
            idx2 = torch.randint(0, n, (m,), generator=g)
            U = torch.randn(1, D, generator=g); U = U / U.norm() * torch.rand(1, generator=g) ** (1 / D)
            jU, _ = jp_and_grad(w, T, Xtr[idx2], ytr[idx2], U)
            if len(w):
                v = int(torch.randint(0, len(w), (1,), generator=g))
                jV, _ = jp_and_grad(w, T, Xtr[idx2], ytr[idx2], T[v:v + 1])
                if jV.item() >= 0 and w[v].item() <= math.sqrt(2) * eps:
                    keep = torch.arange(len(w)) != v; w, T = w[keep], T[keep]; deaths += 1
            if jU.item() <= thr_A:
                w = torch.cat([w, torch.tensor([eps])]); T = torch.cat([T, U]); births += 1
        else:
            if k >= 25000 and k % 1000 == 0 and len(w) > 1:
                jp, _ = jp_and_grad(w, T, Xtr, ytr)
                Kd = (phi(T, Xtr) ** 2).mean(1)
                s = 2 * jp / (w * Kd.clamp(min=1e-10))
                i = int(torch.argmax(s))
                if s[i].item() > 5:
                    keep = torch.arange(len(w)) != i; w, T = w[keep], T[keep]; deaths += 1
            if k >= 10000 and k % 25000 == 0:
                Q = torch.randn(1000, D, generator=g); Q = Q / Q.norm(dim=1, keepdim=True)
                jq, _ = jp_and_grad(w, T, Xtr, ytr, Q)
                i = int(torch.argmin(jq))
                if jq[i].item() < thr_C:
                    kd = (phi(Q[i:i + 1], Xtr) ** 2).mean().clamp(min=1e-10)
                    w = torch.cat([w, (jq[i].abs() / kd).reshape(1)]); T = torch.cat([T, Q[i:i + 1]]); births += 1
        if k % log_every == 0 or k == K_it - 1:
            L, mse = stats(w, T, Xtr, ytr); _, mte = stats(w, T, Xte, yte)
            hist.append((k, L, mse, mte, len(w), deaths, births, time.time() - t0))
    hst = np.array(hist)
    np.savez(os.path.join(OUT, f"nn_{method}_K{K_it}_s{seed}.npz"), hist=hst, eps=eps, c_a=c_a, thr=thr_A if method == "A" else thr_C, M=M, m=m)
    return hst[-1]


if __name__ == "__main__":
    K_it = int(sys.argv[1]); methods = sys.argv[2].split(","); seeds = [int(s) for s in sys.argv[3].split(",")]
    with open(os.path.join(OUT, f"run_nn_K{K_it}.log"), "a") as lg:
        for meth in methods:
            for s in seeds:
                r = run(meth, K_it, s)
                line = f"method={meth} seed={s} K={K_it}: loss {r[1]:.6f} mse_train {r[2]:.6f} mse_test {r[3]:.6f} p {int(r[4])} deaths {int(r[5])} births {int(r[6])} time {r[7]:.0f}s"
                print(line, flush=True); lg.write(line + "\n"); lg.flush()
