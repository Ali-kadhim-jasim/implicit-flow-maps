import numpy as np
from ifm import ImplicitPolyIV, quad
from weak import WeakSparseQuadODE
class ImplicitPolyIV3(ImplicitPolyIV):
    """instruments from lags 3,4 and leads 4,5 (robust if residual noise is slightly coloured)"""
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12; Z = (X - self.mu) / self.sd; t = np.arange(4, len(Z) - 5)
        F = np.hstack([np.ones((len(t), 1)), Z[t], quad(Z[t]), quad(Z[t + 1])]); Y = Z[t + 1]
        H = np.hstack([np.ones((len(t), 1))] + [np.hstack([Z[t + o], quad(Z[t + o])]) for o in (-3, -4, 4, 5)])
        Pf = H @ np.linalg.lstsq(H, F, rcond=None)[0]
        G = Pf.T @ Pf; G += self.lam * np.trace(G) / len(G) * np.eye(len(G)); self.W = np.linalg.solve(G, Pf.T @ Y); return self
def pool_select(Y, D, nval=20, lams=(1e-10, 1e-8, 1e-6, 1e-4, 1e-2)):
    """Noisy, data-rich ODE: candidates = IV (lags 1-2), IV (lags 3-5) on raw data, weak-form sparse on denoised data.
       Keep stationarity-consistent ones (2000-step free run, per-variable std ratio in [0.5,2]); pick min 20-step
       validation error on the held-out end of the TRAINING data (targets = denoised data)."""
    s = len(D) - nval; cands = []
    def add(name, mk, fitdat):
        try:
            V = mk().fit(fitdat[:s]).rollout(D[s - 1], nval); e = np.linalg.norm(V - D[s:]) / np.linalg.norm(D[s:])
            m = mk().fit(fitdat); Q = m.rollout(D[-1], 2000)
            r = Q[-1000:].std(0) / (D.std(0) + 1e-12)
            ok = (not getattr(m, "blew", False)) and np.all(np.isfinite(Q)) and np.all((r > 0.5) & (r < 2))
            cands.append((not ok, e, name, m))
        except np.linalg.LinAlgError: pass
    for lam in lams:
        add(f"IV lam={lam}", lambda: ImplicitPolyIV(lam), Y); add(f"IV3 lam={lam}", lambda: ImplicitPolyIV3(lam), Y)
    for thr in (0.0, 0.05, 0.1, 0.2):
        for m_ in (5, 10): add(f"weak thr={thr} m={m_}", lambda: WeakSparseQuadODE(thr=thr, m=m_), D)
    cands.sort(key=lambda c: (c[0], c[1])); best = cands[0]; best[3].info = f"{best[2]} ok={not best[0]} n_ok={sum(not c[0] for c in cands)}/{len(cands)}"
    return best[3]
