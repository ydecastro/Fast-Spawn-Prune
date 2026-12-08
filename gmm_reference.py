"""Reference values for the Gaussian mixture of Section 4.4: the regularized objective restricted to
the 25 true means, minimized over nonnegative weights (projected gradient, exact terms), its support, and the
minimum of the certificate J' on a grid. Data and helpers are those of run_gmm.py (imported).
Usage: python gmm_reference.py"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_gmm as E

T = E.true_means.double().numpy(); w_true = E.probs.double().numpy()
G = E.gauss(T, T, E.s2k); S = E.S_exact(T, E.Xtr); k = E.kappa
L = np.linalg.eigvalsh(G).max(); a = np.zeros(len(T))
for it in range(200000):
    a = np.maximum(a - (G @ a - S + k) / L, 0)
J = E.OFF_TR + 0.5 * a @ G @ a - a @ S + k * a.sum()
print(f"J(0) = {E.OFF_TR:.6e}; J at the true means with optimal weights = {J:.6e}; support = {(a > 1e-6).sum()}")
o = np.argsort(-w_true); print("true weights:", np.round(w_true[o], 4)); print("fitted weights:", np.round(a[o], 4))
g = np.linspace(-40, 40, 321); Q = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
jp = np.concatenate([k - E.S_exact(Q[i:i + 4000], E.Xtr) + E.gauss(Q[i:i + 4000], T, E.s2k) @ a for i in range(0, len(Q), 4000)])
print(f"min J' on the 321 x 321 grid: {jp.min():.3e} at {Q[jp.argmin()]}")
