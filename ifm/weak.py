import numpy as np
from scipy.integrate import solve_ivp
from ifm import quad
class WeakSparseQuadODE:
    """x' = c + A x + B q(x), fitted in INTEGRAL (weak) form: x(t+m) - x(t) = int_t^{t+m} Theta(x) dt (trapezoid),
       sequentially-thresholded least squares (sparsity), integrated with RK45. No derivatives of noisy data needed."""
    def __init__(self, thr=0.1, m=5, dt=0.05, lam=1e-6): self.thr, self.m, self.dt, self.lam = thr, m, dt, lam
    def theta(self, Z): return np.hstack([np.ones((len(Z), 1)), Z, quad(Z)])
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12; Z = (X - self.mu) / self.sd; T = self.theta(Z); m, dt = self.m, self.dt
        cum = np.vstack([np.zeros((1, T.shape[1])), np.cumsum((T[1:] + T[:-1]) * dt / 2, 0)])     # trapezoid integral
        I = cum[m:] - cum[:-m]; dZ = Z[m:] - Z[:-m]
        G = I.T @ I + self.lam * np.trace(I.T @ I) / I.shape[1] * np.eye(I.shape[1]); Xi = np.linalg.solve(G, I.T @ dZ)
        for _ in range(10):
            small = np.abs(Xi) < self.thr; Xi[small] = 0
            for j in range(Xi.shape[1]):
                big = ~small[:, j]
                if big.any():
                    Ib = I[:, big]; Xi[big, j] = np.linalg.solve(Ib.T @ Ib + 1e-10 * np.eye(big.sum()), Ib.T @ dZ[:, j])
        self.Xi = Xi; return self
    def rollout(self, x0, n):
        z0 = (x0 - self.mu) / self.sd
        f = lambda t, z: (self.theta(z[None]) @ self.Xi)[0]
        try:
            s = solve_ivp(f, (0, n * self.dt), z0, t_eval=np.arange(1, n + 1) * self.dt, rtol=1e-8, atol=1e-8)
            Z = s.y.T
            if len(Z) < n or not np.all(np.isfinite(Z)): Z = np.vstack([Z, np.repeat(Z[-1:] if len(Z) else z0[None], n - len(Z), 0)])
        except Exception: Z = np.repeat(z0[None], n, 0)
        return Z * self.sd + self.mu
