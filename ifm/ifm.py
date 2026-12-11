"""Implicit Flow Map (IFM) learning — one closed-form model family for ODE and translation-invariant PDE data.
   x_{t+1} = A x_t + B q(x_t) + C q(x_{t+1}) + c      (q = quadratic features; for PDEs A,B,C are diagonal in Fourier)
   Fit: ridge least squares (both x_t and x_{t+1} are observed in training).  Predict: solve the implicit equation."""
import numpy as np, sys
from scipy.ndimage import uniform_filter, uniform_filter1d
import os; sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from spec_op import SpecOpImplicit

# ---------------- denoising (noise floor estimated from data only) ----------------
def wiener_spacetime(A, sm=(5, 3)):
    P = (np.abs(np.fft.fft(A, axis=1)) ** 2).mean(0); s = np.sqrt(np.median(P[A.shape[1] // 4:A.shape[1] // 2]) / A.shape[1])
    if s < 1e-6: return A, 0.0
    Y = np.fft.fft2(A); Py = uniform_filter(np.abs(Y) ** 2, size=sm, mode="wrap")
    return np.real(np.fft.ifft2(Y * np.clip(1 - s ** 2 * A.size / np.maximum(Py, 1e-30), 0, 1))), s
def wiener_time(A, sm=9):
    """per-variable temporal Wiener filter for low-dimensional ODE data"""
    T = len(A); Y = np.fft.fft(A, axis=0); P = np.abs(Y) ** 2
    f = np.abs(np.fft.fftfreq(T))
    flat = P[f >= 0.45].mean() / P[(f >= 0.2) & (f < 0.25)].mean()   # white noise -> flat tail (ratio ~0.3-1); clean -> decaying (<0.1)
    if flat < 0.2: return A, 0.0
    floor = np.median(P[f > 0.4], axis=0); s = np.sqrt(floor / T)
    Ps = uniform_filter1d(P, sm, axis=0, mode="wrap")
    return np.real(np.fft.ifft(Y * np.clip(1 - floor / np.maximum(Ps, 1e-30), 0, 1), axis=0)), float(s.mean())

# ---------------- dense implicit quadratic map (ODEs) ----------------
def quad(X):
    X = np.atleast_2d(X); d = X.shape[1]; iu = np.triu_indices(d)
    return (X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]]
class ImplicitPoly:
    def __init__(self, lam=1e-8): self.lam = lam
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12; Z = (X - self.mu) / self.sd
        F = np.hstack([np.ones((len(Z) - 1, 1)), Z[:-1], quad(Z[:-1]), quad(Z[1:])]); Y = Z[1:]
        G = F.T @ F; G += self.lam * np.trace(G) / len(G) * np.eye(len(G)); self.W = np.linalg.solve(G, F.T @ Y); return self
    def step(self, x):
        z = (x - self.mu) / self.sd; d = len(z); W = self.W
        base = W[0] + z @ W[1:1 + d] + quad(z)[0] @ W[1 + d:1 + d + d * (d + 1) // 2]; Cq = W[1 + d + d * (d + 1) // 2:]
        v = base + quad(z)[0] @ Cq; iu = np.triu_indices(d)
        for _ in range(50):                                   # Newton on  r(v) = v - base - q(v) C
            r = v - base - quad(v)[0] @ Cq
            Jq = np.zeros((len(iu[0]), d))
            for j, (a, b) in enumerate(zip(*iu)): Jq[j, a] += v[b]; Jq[j, b] += v[a]
            J = np.eye(d) - (Jq.T @ Cq).T
            dv = np.linalg.solve(J, r); v = v - dv
            if np.max(np.abs(dv)) < 1e-12: break
        return v * self.sd + self.mu
    def rollout(self, x0, n):
        out = np.empty((n, len(x0))); x = x0
        for t in range(n):
            x = self.step(x)
            if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e4: out[t:] = np.nan_to_num(out[t - 1] if t else x0); self.blew = True; break
            out[t] = x
        else: self.blew = False
        return out

class ImplicitPolyIV(ImplicitPoly):
    """2SLS for the implicit quadratic map on RAW noisy data. Instruments: [1, z_{t-1}, q(z_{t-1}), z_{t+2}, q(z_{t+2}),
       z_{t-2}, q(z_{t-2})] are independent of the white measurement noise at t and t+1 -> removes errors-in-variables bias."""
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12; Z = (X - self.mu) / self.sd; t = np.arange(2, len(Z) - 2)
        F = np.hstack([np.ones((len(t), 1)), Z[t], quad(Z[t]), quad(Z[t + 1])]); Y = Z[t + 1]
        H = np.hstack([np.ones((len(t), 1)), Z[t - 1], quad(Z[t - 1]), Z[t + 2], quad(Z[t + 2]), Z[t - 2], quad(Z[t - 2])])
        Pf = H @ np.linalg.lstsq(H, F, rcond=None)[0]
        G = Pf.T @ Pf; G += self.lam * np.trace(G) / len(G) * np.eye(len(G)); self.W = np.linalg.solve(G, Pf.T @ Y); return self

# ---------------- training-only hyper-parameter selection ----------------
def select_and_fit(D, make, lams=(1e-10, 1e-8, 1e-6, 1e-4, 1e-2), nval=20, fitdata=None):
    """D: (denoised) data used for validation targets / initial states; fitdata: data the estimator is fitted on (raw for IV)"""
    fitdata = D if fitdata is None else fitdata; best = None
    for lam in lams:
        try:
            V = make(lam).fit(fitdata[:-nval]).rollout(D[-nval - 1], nval); e = np.linalg.norm(V - D[-nval:]) / np.linalg.norm(D[-nval:])
            mq = make(lam).fit(fitdata); Q = mq.rollout(D[-1], 1000)
            if D.shape[1] > 10: r = Q[-200:].std(1).mean() / (D.std(1).mean() + 1e-12)   # fields: spatial amplitude
            else: r = np.median(Q[-200:].std(0) / (D.std(0) + 1e-12))                     # ODE: per-variable temporal spread
            ok = (not getattr(mq, 'blew', False)) and np.all(np.isfinite(Q)) and np.abs(Q).max() < 3 * np.abs(D).max() and 0.5 < r < 2.0   # no blow-up, no collapse (per variable)
        except np.linalg.LinAlgError: continue
        if ok and (best is None or e < best[0]): best = (e, lam)
    if best is None: best = (np.inf, lams[-1])
    return make(best[1]).fit(fitdata), best[1]

def wiener_spacetime_reflect(A, sm=(5, 3)):
    """same space-time Wiener filter, but time is even-extended (reflection) so the last snapshot is not mixed with the
       first ones by the periodic FFT; space stays periodic (KS domain is periodic)."""
    P = (np.abs(np.fft.fft(A, axis=1)) ** 2).mean(0); s = np.sqrt(np.median(P[A.shape[1] // 4:A.shape[1] // 2]) / A.shape[1])
    if s < 1e-6: return A, 0.0
    T = len(A); B = np.vstack([A, A[::-1]])
    Y = np.fft.fft2(B); Py = uniform_filter(np.abs(Y) ** 2, size=sm, mode="wrap")
    Bf = np.real(np.fft.ifft2(Y * np.clip(1 - s ** 2 * B.size / np.maximum(Py, 1e-30), 0, 1)))
    return Bf[:T], s
