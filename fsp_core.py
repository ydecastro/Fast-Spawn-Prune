"""BLASSO deconvolution on X = [0,1]^d (Section 4.1 of the paper), with an unbiased bounded
stochastic oracle, and three solvers:
  - fsp(): Algorithm 1 (analyzed death and birth rules, horizon-free schedules of Theorem 3.2);
  - fastpart_grid(): stochastic CPGD from a uniform grid (FastPart, arXiv:2312.05993v2, Theorem 1.2),
    whose guarantee is for the Cesaro average;
  - reference(): exact CPGD from small grids around the centers, with an a posteriori bound on its
    optimality gap.
fsp_work() counts the work of an fsp() run: m_k (p_k + 2) pairs (sample, particle) at iteration k.
Model. phi_t(x) = c exp(-|x-t|^2/sigma^2) in H = L^2(R^d), c = (pi sigma^2/2)^(-d/4), so that
K(s,t) = <phi_s, phi_t> = exp(-|s-t|^2/(2 sigma^2)), K(t,t) = 1, K >= exp(-d/(2 sigma^2)) > 0 on X.
y = f0 = sum_i b_i N(t_i, s0^2 I) (a density). <phi_t, f0> = c (pi sigma^2)^(d/2) sum_i b_i N(t; t_i, (s0^2+sigma^2/2) I).
Oracle: X ~ f0, phi_t(X) is unbiased for <phi_t, f0>. Since 0 <= phi_t(X) <= c, the noise of hat J' is
bounded by c (used in the birth threshold c_a = c sqrt(2a)); the noise of its gradient is bounded by
2 c sqrt(2/e)/sigma.
"""
import math
import numpy as np


class Deconv:
    def __init__(self, d, centers, amps, s0=0.03, sigma=0.1, kappa_rel=0.1):
        self.d, self.T0 = d, np.asarray(centers, float).reshape(-1, d)
        self.a0 = np.asarray(amps, float)
        self.s0, self.sigma = s0, sigma
        self.c = (math.pi * sigma**2 / 2) ** (-d / 4)
        self.vy = s0**2 + sigma**2 / 2
        self.cy = self.c * (math.pi * sigma**2) ** (d / 2) * (2 * math.pi * self.vy) ** (-d / 2)
        D2 = ((self.T0[:, None, :] - self.T0[None, :, :]) ** 2).sum(-1)
        self.f0sq = float(self.a0 @ ((4 * math.pi * s0**2) ** (-d / 2) * np.exp(-D2 / (4 * s0**2))) @ self.a0)
        self.M = self.c
        self.ymax = float(self.yfeat(self.T0).max())
        self.kappa = kappa_rel * self.ymax

    # exact quantities
    def K(self, S, T):
        return np.exp(-((S[:, None, :] - T[None, :, :]) ** 2).sum(-1) / (2 * self.sigma**2))

    def yfeat(self, T):
        D2 = ((T[:, None, :] - self.T0[None, :, :]) ** 2).sum(-1)
        return self.cy * np.exp(-D2 / (2 * self.vy)) @ self.a0

    def yfeat_grad(self, T):
        diff = T[:, None, :] - self.T0[None, :, :]
        E = self.cy * np.exp(-(diff**2).sum(-1) / (2 * self.vy)) * self.a0
        return -(E[:, :, None] * diff).sum(1) / self.vy

    def J(self, w, T):
        if len(w) == 0:
            return 0.5 * self.f0sq
        return 0.5 * self.f0sq - w @ self.yfeat(T) + 0.5 * w @ self.K(T, T) @ w + self.kappa * w.sum()

    def Jprime(self, w, T, S):
        v = -self.yfeat(S) + self.kappa
        if len(w):
            v = v + self.K(S, T) @ w
        return v

    def Jprime_grad(self, w, T, S):
        g = -self.yfeat_grad(S)
        if len(w):
            Kst = self.K(S, T)
            diff = S[:, None, :] - T[None, :, :]
            g = g - ((Kst * w)[:, :, None] * diff).sum(1) / self.sigma**2
        return g

    # stochastic oracle
    def sample(self, m, rng):
        idx = rng.choice(len(self.a0), size=m, p=self.a0 / self.a0.sum())
        return self.T0[idx] + self.s0 * rng.standard_normal((m, self.d))

    def yhat(self, S, X, chunk=20000):
        """mean of phi_t(X_l) and of its gradient in t, for t in S. Large mini-batches are processed by
        chunks (same values up to rounding; runs with m <= chunk are unchanged)."""
        if len(X) > chunk:
            m, v, g = len(X), 0.0, 0.0
            for i in range(0, m, chunk):
                Xi = X[i:i + chunk]; vi, gi = self.yhat(S, Xi, chunk)
                v = v + vi * (len(Xi) / m); g = g + gi * (len(Xi) / m)
            return v, g
        diff = X[None, :, :] - S[:, None, :]
        Ph = self.c * np.exp(-(diff**2).sum(-1) / self.sigma**2)
        return Ph.mean(1), (Ph[:, :, None] * diff).mean(1) * 2 / self.sigma**2

    def certified_gap(self, w, T, n_check=200000, rng=None):
        """J(nu) - J* <= int J' dnu + ||nu*|| max(0, -min J'), with ||nu*|| <= J(0)/kappa."""
        rng = rng or np.random.default_rng(0)
        S = rng.random((n_check, self.d))
        mins = []
        for i in range(0, n_check, 20000):
            mins.append(self.Jprime(w, T, S[i:i + 20000]).min())
        mn = min(mins)
        if self.d > 3:  # in high dimension uniform points rarely fall where J' < 0: add points near the centres
            for i in range(0, 4):
                L = self.T0[rng.integers(len(self.T0), size=20000)] + (0.5 + i) * self.sigma * rng.standard_normal((20000, self.d))
                mn = min(mn, self.Jprime(w, T, np.clip(L, 0, 1)).min())
        a = float(w @ self.Jprime(w, T, T)) if len(w) else 0.0
        return a + (0.5 * self.f0sq / self.kappa) * max(0.0, -mn), mn


def reference(pb, n_grid, fista_iters=20000, refine_iters=20000, beta=None, rng=None, local=False, local_n=3, polish_rounds=0):
    """See reference_grid. With local=True the grid is replaced by local grids of local_n^d points with
    spacing sigma/2 around each centre (used for d >= 4, where a dense grid is too large). With
    polish_rounds > 0: while min J' < 0 on the check points, add an atom of weight 1e-6 at the
    minimiser and run refine_iters exact CPGD steps again (at most polish_rounds times); then the
    weights are recomputed at fixed positions by FISTA (4 fista_iters steps)."""
    return reference_grid(pb, n_grid, fista_iters, refine_iters, beta, rng, local, local_n, polish_rounds)


def reference_grid(pb, n_grid, fista_iters=20000, refine_iters=20000, beta=None, rng=None, local=False, local_n=3, polish_rounds=0):
    """J* by (1) the convex problem on a uniform grid of n_grid^d points, solved by FISTA with
    projection on omega >= 0, then (2) exact CPGD from this solution (weights multiplicative with
    step 0.5/ymax, positions projected on X). Returns w, T, J and the certified gap of the result."""
    g = (np.arange(n_grid) + 0.5) / n_grid
    T = np.stack(np.meshgrid(*([g] * pb.d), indexing="ij"), -1).reshape(-1, pb.d)
    if local:
        h = (np.arange(local_n) - (local_n - 1) / 2) * pb.sigma / 2
        H = np.stack(np.meshgrid(*([h] * pb.d), indexing="ij"), -1).reshape(-1, pb.d)
        T = np.clip((pb.T0[:, None, :] + H[None]).reshape(-1, pb.d), 0, 1)
    Kg = pb.K(T, T); b = pb.yfeat(T) - pb.kappa
    L = np.linalg.eigvalsh(Kg)[-1]
    w = np.zeros(len(T)); z = w.copy(); tk = 1.0
    for _ in range(fista_iters):
        wn = np.maximum(z - (Kg @ z - b) / L, 0.0)
        tn = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        z = wn + (tk - 1) / tn * (wn - w); w, tk = wn, tn
    keep = w > 1e-12 * max(w.max(), 1e-300)
    w, T = w[keep], T[keep]
    alpha = 0.5 / pb.ymax
    beta = beta if beta is not None else 0.05 * pb.sigma**2 / pb.ymax
    def refine(w, T):
        for _ in range(refine_iters):
            jp = pb.Jprime(w, T, T); gr = pb.Jprime_grad(w, T, T)
            w = w * np.exp(-alpha * jp); T = np.clip(T - beta * gr, 0, 1)
            keep = w > 1e-14; w, T = w[keep], T[keep]
        return w, T
    w, T = refine(w, T)
    for _ in range(polish_rounds):
        r2 = np.random.default_rng(len(w))
        S = np.vstack([r2.random((100000, pb.d)), np.clip(pb.T0[r2.integers(len(pb.T0), size=100000)] + pb.sigma * r2.standard_normal((100000, pb.d)), 0, 1)])
        v = np.concatenate([pb.Jprime(w, T, S[i:i + 20000]) for i in range(0, len(S), 20000)])
        if v.min() >= 0:
            break
        w, T = refine(np.append(w, 1e-6), np.vstack([T, S[np.argmin(v)]]))
    if polish_rounds:  # weights at fixed positions: exact convex problem, by FISTA
        Kg = pb.K(T, T); b = pb.yfeat(T) - pb.kappa; L = np.linalg.eigvalsh(Kg)[-1]
        z = w.copy(); tk = 1.0
        for _ in range(fista_iters * 4):
            wn = np.maximum(z - (Kg @ z - b) / L, 0.0)
            tn = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
            z = wn + (tk - 1) / tn * (wn - w); w, tk = wn, tn
        keep = w > 0; w, T = w[keep], T[keep]
    gap, mn = pb.certified_gap(w, T, rng=rng)
    return w, T, pb.J(w, T), gap, mn


def fsp_work(z):
    """Cumulative work of an fsp() run recorded at every iteration (record_every=1): iteration k evaluates
    the first mini-batch (m_k samples) at the p_k particles (if p_k > 0), and the second one at U and,
    if p_k > 0, at V; that is m_k (p_k + 1 + 1{p_k > 0}) pairs (sample, particle). Corrected on
    2026-11-01: the earlier count, 2 m_k p_{k+1}, charged the second mini-batch at every particle."""
    k, p = np.asarray(z["k"]), np.asarray(z["p"])
    assert (np.diff(k) == 1).all() and k[0] == 1, "fsp_work needs record_every=1"
    pprev = np.r_[0, p[:-1]]; m = np.maximum(k - 1, 1)
    return np.cumsum(m * pprev + m + m * (pprev > 0))


def fsp(pb, K, alpha, beta0, a_exp, rng, w0=None, T0=None, record_every=1):
    """Algorithm 1 with m_k = max(k,1), eps_k = min(alpha, 1/sqrt(max(k,1))), beta_k = beta0/max(k,1).
    Returns a dict of arrays (k, J, p, eps) recorded for k = 1..K (J of hat nu_k)."""
    d = pb.d
    w = np.zeros(0) if w0 is None else np.asarray(w0, float).copy()
    T = np.zeros((0, d)) if T0 is None else np.asarray(T0, float).copy()
    c_a = pb.M * math.sqrt(2 * a_exp)
    out_k, out_J, out_p, out_eps, out_calls = [], [], [], [], []
    calls = 0
    for k in range(K):
        mk = max(k, 1)
        eps = min(alpha, 1 / math.sqrt(mk))
        beta = beta0 / mk
        if len(w):
            X = pb.sample(mk, rng); calls += mk
            yh, ygh = pb.yhat(T, X)
            Kt = pb.K(T, T)
            jp = Kt @ w - yh + pb.kappa
            diff = T[:, None, :] - T[None, :, :]
            gr = -((Kt * w)[:, :, None] * diff).sum(1) / pb.sigma**2 - ygh
            w = w * np.exp(-alpha * jp)
            T = np.clip(T - beta * gr, 0, 1)
        Xp = pb.sample(mk, rng); calls += mk
        thr = c_a * math.sqrt(math.log(mk) / mk)
        U = rng.random((1, d))
        jU = pb.K(U, T) @ w if len(w) else np.zeros(1)
        yU, _ = pb.yhat(U, Xp)
        birth = (jU - yU + pb.kappa)[0] <= thr
        if len(w):
            v = rng.integers(len(w))
            yV, _ = pb.yhat(T[v:v + 1], Xp)
            jV = (pb.K(T[v:v + 1], T) @ w - yV + pb.kappa)[0]
            if jV >= 0 and w[v] <= math.sqrt(2) * eps:
                w = np.delete(w, v); T = np.delete(T, v, axis=0)
        if birth:
            w = np.append(w, eps); T = np.vstack([T, U])
        if (k + 1) % record_every == 0 or k == K - 1:
            out_k.append(k + 1); out_J.append(pb.J(w, T)); out_p.append(len(w)); out_eps.append(eps); out_calls.append(calls)
    return dict(k=np.array(out_k), J=np.array(out_J), p=np.array(out_p), eps=np.array(out_eps),
                calls=np.array(out_calls), w=w, T=T)


def fastpart_grid(pb, n_grid, K, m, alpha, eta, rng, record_every=1):
    """Stochastic CPGD from a uniform grid of n_grid^d particles with total mass 1 (FastPart).
    FastPart's guarantee is for the Cesaro average nu_bar_K; by convexity J(nu_bar_K) is at most the
    Cesaro mean of J(nu_k), which is what we record (an upper bound), with the oracle calls."""
    d = pb.d
    g = (np.arange(n_grid) + 0.5) / n_grid
    T = np.stack(np.meshgrid(*([g] * d), indexing="ij"), -1).reshape(-1, d)
    w = np.full(len(T), 1.0 / len(T))
    out_k, out_J, out_Jmean, out_calls = [], [], [], []
    calls, acc = 0, 0.0
    for k in range(K):
        X = pb.sample(m, rng); calls += m
        yh, ygh = pb.yhat(T, X)
        Kt = pb.K(T, T)
        jp = Kt @ w - yh + pb.kappa
        diff = T[:, None, :] - T[None, :, :]
        gr = -((Kt * w)[:, :, None] * diff).sum(1) / pb.sigma**2 - ygh
        w = w * np.exp(-alpha * jp)
        T = np.clip(T - eta * gr, 0, 1)
        Jk = pb.J(w, T); acc += Jk
        if (k + 1) % record_every == 0 or k == K - 1:
            out_k.append(k + 1); out_J.append(Jk); out_Jmean.append(acc / (k + 1)); out_calls.append(calls)
    return dict(k=np.array(out_k), J=np.array(out_J), Jmean=np.array(out_Jmean), calls=np.array(out_calls), p=len(w))
