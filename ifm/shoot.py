import numpy as np
from scipy.optimize import least_squares
from ifm import quad
def theta(Z): Z = np.atleast_2d(Z); return np.hstack([np.ones((len(Z), 1)), Z, quad(Z)])
def rk4(f, z, h):
    k1 = f(z); k2 = f(z + h / 2 * k1); k3 = f(z + h / 2 * k2); k4 = f(z + h * k3); return z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
class ShootQuadODE:
    """Output-error (maximum-likelihood under white measurement noise) identification of z' = Theta(z) Xi by multiple
       shooting: unknowns = Xi and the segment initial states; residuals = data misfit + continuity. Init from a
       closed-form fit (weak form) on Wiener-denoised data."""
    def __init__(self, seg=10, dt=0.05, sub=2, w_cont=10.0, lam=1e-3): self.seg, self.dt, self.sub, self.wc, self.lam = seg, dt, sub, w_cont, lam
    def _sim(self, Xi, z0, n):
        f = lambda z: (theta(z) @ Xi)[0]; out = [z0]; z = z0; h = self.dt / self.sub
        for _ in range(n):
            for _ in range(self.sub): z = rk4(f, z, h)
            if not np.all(np.isfinite(z)) or np.abs(z).max() > 1e3: z = np.clip(np.nan_to_num(z), -1e3, 1e3)
            out.append(z)
        return np.array(out)
    def fit(self, Y, Xi0, Z0):
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-12; Zy = (Y - self.mu) / self.sd; n, d = Zy.shape
        starts = list(range(0, n - 1, self.seg)); nxi = Xi0.size
        def unpack(p): return p[:nxi].reshape(Xi0.shape), p[nxi:].reshape(len(starts), d)
        def res(p):
            Xi, S = unpack(p); r = []
            for j, s0 in enumerate(starts):
                L = min(self.seg, n - 1 - s0); Zs = self._sim(Xi, S[j], L)
                r.append((Zs - Zy[s0:s0 + L + 1]).ravel())
                if j + 1 < len(starts): r.append(self.wc * (Zs[-1] - S[j + 1]))
            r.append(np.sqrt(self.lam) * p[:nxi]); return np.concatenate(r)
        p0 = np.concatenate([Xi0.ravel(), ((Z0[starts] - self.mu) / self.sd).ravel()])
        sol = least_squares(res, p0, method="trf", max_nfev=200, x_scale="jac")
        self.Xi, S = unpack(sol.x); self.zend = self._sim(self.Xi, S[-1], n - 1 - starts[-1])[-1]; self.cost = sol.cost; return self
    def rollout(self, x0_unused, n):
        Z = self._sim(self.Xi, self.zend, n)[1:]; return Z * self.sd + self.mu      # continue from the ESTIMATED final state

def fit_shoot(Y, D, lam_init=1e-6):
    """closed-form weak-form initial guess on denoised data D (expressed in Y's standardised coordinates), then OE refinement"""
    from weak import WeakSparseQuadODE
    mu, sd = Y.mean(0), Y.std(0) + 1e-12; Zd = (D - mu) / sd
    wk = WeakSparseQuadODE(thr=0.0, lam=lam_init); wk.theta = theta
    T = theta(Zd); m, dt = wk.m, wk.dt
    cum = np.vstack([np.zeros((1, T.shape[1])), np.cumsum((T[1:] + T[:-1]) * dt / 2, 0)]); I = cum[m:] - cum[:-m]; dZ = Zd[m:] - Zd[:-m]
    Xi0 = np.linalg.solve(I.T @ I + lam_init * np.trace(I.T @ I) / I.shape[1] * np.eye(I.shape[1]), I.T @ dZ)
    return ShootQuadODE().fit(Y, Xi0, D)

def fit_shoot_select(Y, D, lams=(1e-3, 1e-2, 1e-1), segs=(10, 20)):
    """Stationarity-consistent selection (training data only): among OE-shooting fits, discard models whose long
       free-run collapses or explodes (per-variable std ratio outside [0.5, 2] vs data), keep the lowest fit cost."""
    from weak import WeakSparseQuadODE
    mu, sd = Y.mean(0), Y.std(0) + 1e-12; Zd = (D - mu) / sd; T = theta(Zd); m, dt = 5, 0.05
    cum = np.vstack([np.zeros((1, T.shape[1])), np.cumsum((T[1:] + T[:-1]) * dt / 2, 0)]); I = cum[m:] - cum[:-m]; dZ = Zd[m:] - Zd[:-m]
    Xi0 = np.linalg.solve(I.T @ I + 1e-6 * np.trace(I.T @ I) / I.shape[1] * np.eye(I.shape[1]), I.T @ dZ)
    cands = []
    for seg in segs:
        for lam in lams:
            sh = ShootQuadODE(seg=seg, lam=lam).fit(Y, Xi0, D); Q = sh.rollout(None, 2000)
            r = Q[-1000:].std(0) / (D.std(0) + 1e-12); ok = np.all(np.isfinite(Q)) and np.all((r > 0.5) & (r < 2))
            cands.append((not ok, sh.cost, seg, lam, sh))
    cands.sort(key=lambda c: (c[0], c[1])); best = cands[0]
    best[4].info = f"seg={best[2]} lam={best[3]} stationary_ok={not best[0]} n_ok={sum(not c[0] for c in cands)}/{len(cands)}"
    return best[4]
