"""Fully simulated KS replicas in the regime of the official data (dt = 0.025), and structure-matched baselines."""
import numpy as np

L_DOM, N_GRID = 32 * np.pi, 1024
KX = 2 * np.pi / L_DOM * np.fft.rfftfreq(N_GRID, 1.0 / N_GRID)          # physical wavenumbers, rfft layout


def etdrk4_coeffs(Lk, h):
    E, E2 = np.exp(h * Lk), np.exp(h * Lk / 2)
    M = 32; r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M); LR = h * Lk[:, None] + r[None, :]
    Q = h * np.mean((np.exp(LR / 2) - 1) / LR, 1)
    f1 = h * np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, 1)
    f2 = h * np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, 1)
    f3 = h * np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, 1)
    if np.all(np.isreal(Lk)): Q, f1, f2, f3 = (np.real(a) for a in (Q, f1, f2, f3))
    return E, E2, Q, f1, f2, f3


def etdrk4_run(v, Lk, Nl, h, nsteps, every, bound=1e3):
    """Integrate v_t = Lk v + Nl(v) (rfft space). Returns fields every `every` steps; None if it blows up."""
    E, E2, Q, f1, f2, f3 = etdrk4_coeffs(Lk, h); out = []
    for n in range(1, nsteps + 1):
        Nv = Nl(v); a = E2 * v + Q * Nv; Na = Nl(a); b = E2 * v + Q * Na; Nb = Nl(b)
        c = E2 * a + Q * (2 * Nb - Nv); Nc = Nl(c); v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        if n % every == 0:
            u = np.fft.irfft(v, N_GRID)
            if not np.all(np.isfinite(u)) or np.abs(u).max() > bound: return None
            out.append(u)
    return np.array(out)


def ks_sim(seed, n_save, nu=1.0, dt=0.025, h=0.025, t_transient=300.0):
    rng = np.random.default_rng(seed); x = L_DOM * np.arange(N_GRID) / N_GRID
    u = 0.1 * np.cos(6 * np.pi * x / L_DOM + rng.uniform(0, 2 * np.pi)) + 0.01 * rng.standard_normal(N_GRID)
    Lk = KX ** 2 - nu * KX ** 4; g = -0.5j * KX
    Nl = lambda v: g * np.fft.rfft(np.fft.irfft(v, N_GRID) ** 2)
    every = int(round(dt / h)); ntr = int(round(t_transient / h))
    v = np.fft.rfft(u); E, E2, Q, f1, f2, f3 = etdrk4_coeffs(Lk, h)
    for _ in range(ntr):
        Nv = Nl(v); a = E2 * v + Q * Nv; Na = Nl(a); b = E2 * v + Q * Na; Nb = Nl(b)
        c = E2 * a + Q * (2 * Nb - Nv); Nc = Nl(c); v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
    return etdrk4_run(v, Lk, Nl, h, n_save * every, every, bound=1e9)


# ---------------- PDE-FIND (Rudy et al. 2017) ----------------
TERMS = ["u_x", "u_xx", "u_xxx", "u_xxxx", "u*u_x", "u*u_xx", "u*u_xxx", "u_x*u_x", "u^2", "u^3", "u^2*u_x", "u"]
LIN = {"u": 0, "u_x": 1, "u_xx": 2, "u_xxx": 3, "u_xxxx": 4}


def derivs(U):
    V = np.fft.rfft(U, axis=-1); D = {"u": U}
    for p in (1, 2, 3, 4): D["u_" + "x" * p] = np.fft.irfft((1j * KX) ** p * V, N_GRID, axis=-1)
    return D


def library(U):
    D = derivs(U); u = D["u"]
    cols = {"u_x": D["u_x"], "u_xx": D["u_xx"], "u_xxx": D["u_xxx"], "u_xxxx": D["u_xxxx"], "u*u_x": u * D["u_x"],
            "u*u_xx": u * D["u_xx"], "u*u_xxx": u * D["u_xxx"], "u_x*u_x": D["u_x"] ** 2, "u^2": u ** 2, "u^3": u ** 3,
            "u^2*u_x": u ** 2 * D["u_x"], "u": u}
    return np.stack([cols[t].ravel() for t in TERMS], 1)


def stridge(Th, y, lam, tol, iters=10):
    nrm = np.linalg.norm(Th, axis=0); X = Th / nrm; n = X.shape[1]
    w = np.linalg.lstsq(X.T @ X + lam * np.eye(n), X.T @ y, rcond=None)[0]; big = np.abs(w) > tol
    for _ in range(iters):
        if big.sum() == 0: break
        Xb = X[:, big]; wb = np.linalg.lstsq(Xb.T @ Xb + lam * np.eye(big.sum()), Xb.T @ y, rcond=None)[0]
        w = np.zeros(n); w[big] = wb; nb = np.abs(w) > tol
        if np.array_equal(nb, big): break
        big = nb
    return w / nrm


class PDEFind:
    """Library regression on spectral space derivatives and a finite-difference time derivative; forecasts by
       integrating the identified PDE with ETDRK4 (linear constant-coefficient terms treated exactly)."""
    def __init__(self, dt, tol, lam=1e-5, npts=200000, seed=0): self.dt, self.tol, self.lam, self.npts, self.seed = dt, tol, lam, npts, seed
    def fit(self, U):
        T = len(U); rng = np.random.default_rng(self.seed); nt = max(1, min(T - 2, self.npts // U.shape[1]))
        ti = np.sort(rng.choice(np.arange(1, T - 1), nt, replace=False))
        Ut = (U[ti + 1] - U[ti - 1]) / (2 * self.dt); Th = library(U[ti]); y = Ut.ravel()
        self.xi = stridge(Th, y, self.lam, self.tol); return self
    def rollout(self, u0, n, h_sub=2):
        c = dict(zip(TERMS, self.xi)); Lk = sum(c[t] * (1j * KX) ** p for t, p in LIN.items()).astype(complex)
        nl = {t: c[t] for t in TERMS if t not in LIN and c[t] != 0}
        def Nl(v):
            if not nl: return np.zeros_like(v)
            U = np.fft.irfft(v, N_GRID); D = derivs(U); u = D["u"]
            f = {"u*u_x": lambda: u * D["u_x"], "u*u_xx": lambda: u * D["u_xx"], "u*u_xxx": lambda: u * D["u_xxx"],
                 "u_x*u_x": lambda: D["u_x"] ** 2, "u^2": lambda: u ** 2, "u^3": lambda: u ** 3, "u^2*u_x": lambda: u ** 2 * D["u_x"]}
            r = sum(k * f[t]() for t, k in nl.items()); return np.fft.rfft(r)
        P = etdrk4_run(np.fft.rfft(u0), Lk, Nl, self.dt / h_sub, n * h_sub, h_sub)
        self.blew = P is None
        return np.zeros((n, N_GRID)) if P is None else P


class SpecOpInfCT:
    """Continuous-time spectral operator inference: du_k/dt = a_k u_k + b_k F[u^2]_k (diagonal in Fourier space,
       same structure as IFM), fitted by ridge on finite-difference derivatives and integrated with ETDRK4."""
    def __init__(self, dt, lam): self.dt, self.lam = dt, lam
    def fit(self, U):
        V = np.fft.rfft(U, axis=1); W = np.fft.rfft(U ** 2, axis=1); Vt = (V[2:] - V[:-2]) / (2 * self.dt); V, W = V[1:-1], W[1:-1]
        G11, G12, G22 = np.sum(np.abs(V) ** 2, 0), np.sum(np.conj(V) * W, 0), np.sum(np.abs(W) ** 2, 0)
        r1, r2 = np.sum(np.conj(V) * Vt, 0), np.sum(np.conj(W) * Vt, 0)
        s = self.lam * (G11 + G22) / 2 + 1e-300; A11, A22 = G11 + s, G22 + s; det = A11 * A22 - np.abs(G12) ** 2
        self.a = (A22 * r1 - G12 * r2) / det; self.b = (A11 * r2 - np.conj(G12) * r1) / det
        self.a[0] = 0; self.b[0] = 0
        P = np.mean(np.abs(np.fft.rfft(U, axis=1)) ** 2, 0); drop = P < 1e-10 * P.max()      # Galerkin truncation
        self.a[drop] = -1.0 / self.dt; self.b[drop] = 0; return self
    def rollout(self, u0, n, h_sub=2):
        Nl = lambda v: self.b * np.fft.rfft(np.fft.irfft(v, N_GRID) ** 2)
        P = etdrk4_run(np.fft.rfft(u0), self.a, Nl, self.dt / h_sub, n * h_sub, h_sub)
        self.blew = P is None
        return np.zeros((n, N_GRID)) if P is None else P


def select_holdout(D, make, grid, nval=20):
    """Same training-only rule as IFM: fit on all but the last nval snapshots, 20-step error, refit on all;
       reject candidates whose free run blows up or whose spread leaves [0.5, 2] x the data's."""
    best, bestE = None, np.inf; fallback = None
    for g in grid:
        try:
            m = make(g).fit(D[:-nval]); P = m.rollout(D[-nval - 1], nval)
            if getattr(m, "blew", False): continue
            e = np.linalg.norm(P - D[-nval:]) / np.linalg.norm(D[-nval:])
            mf = make(g).fit(D); R = mf.rollout(D[-1], 1000)
            if fallback is None: fallback = (g, mf)
            if getattr(mf, "blew", False): continue
            r = R[-200:].std(1).mean() / D.std(1).mean()
            if not (0.5 < r < 2.0): continue
            if e < bestE: best, bestE = (g, mf), e
        except Exception:
            continue
    return best if best is not None else (fallback if fallback is not None else (grid[-1], make(grid[-1]).fit(D)))


class NyquistSafe:
    """Removes the constant Nyquist (grid-scale) pattern before fitting and adds it back to forecasts."""
    def __init__(self, inner): self.inner = inner
    def _pat(self, U):
        c = np.fft.rfft(U, axis=-1)[..., -1].real.mean(); e = np.zeros(N_GRID // 2 + 1); e[-1] = c
        return np.fft.irfft(e, N_GRID)
    def fit(self, U):
        self.p = self._pat(U); self.inner.fit(U - self.p); return self
    def rollout(self, u0, n):
        P = self.inner.rollout(u0 - self.p, n); self.blew = getattr(self.inner, "blew", False); return P + self.p
