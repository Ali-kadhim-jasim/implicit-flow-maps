import numpy as np
class SpecOp:
    """Translation-equivariant learned spectral operator (no equation, no coefficients given):
       u_hat_{t+1}(k) = a_k u_hat_t(k) + sum_j b_{jk} F[phi_j(u_t)](k),  phi_j in {u^2, u^3,...}; per-k ridge."""
    def __init__(self, nl=("u2",), lam=1e-6): self.nl, self.lam = nl, lam
    def _F(self, U):
        cols = [np.fft.fft(U, axis=-1)]
        for p in self.nl:
            cols.append(np.fft.fft({"u2": U ** 2, "u3": U ** 3}[p], axis=-1))
        return np.stack(cols, -1)                      # (T, N, m) complex
    def fit(self, U):
        X = self._F(U[:-1]); Y = np.fft.fft(U[1:], axis=-1)   # per k: Y[:,k] = X[:,k,:] @ c_k
        T, N, m = X.shape; self.c = np.zeros((N, m), complex)
        for k in range(N):
            A = X[:, k, :]; G = A.conj().T @ A; G += self.lam * (np.trace(G).real / m + 1e-12) * np.eye(m)
            self.c[k] = np.linalg.solve(G, A.conj().T @ Y[:, k])
        return self
    def step(self, u):
        X = self._F(u[None])[0]; return np.real(np.fft.ifft((X * self.c).sum(-1)))
    def rollout(self, u0, n):
        out = np.empty((n, len(u0))); u = u0
        for t in range(n):
            u = self.step(u)
            if not np.all(np.isfinite(u)) or np.abs(u).max() > 1e3: out[t:] = 0; self.blew = True; break
            out[t] = u
        else: self.blew = False
        return out

class SpecOpIV(SpecOp):
    """Same model, estimated by instrumental variables (instrument = features at t-1): consistent under white
       measurement noise (classical errors-in-variables fix from system identification)."""
    def fit(self, U):
        X = self._F(U[1:-1]); Y = np.fft.fft(U[2:], axis=-1); Z = self._F(U[:-2])
        T, N, m = X.shape; self.c = np.zeros((N, m), complex)
        for k in range(N):
            A, B = Z[:, k, :].conj().T @ X[:, k, :], Z[:, k, :].conj().T @ Y[:, k]
            G = A.conj().T @ A; G += self.lam * (np.trace(G).real / m + 1e-12) * np.eye(m)
            self.c[k] = np.linalg.solve(G, A.conj().T @ B)
        return self

class SpecOpCons(SpecOp):
    """Energy-structured model: u_hat_{t+1}(k) = a_k u_hat_t(k) + i k g_k F[u_t^2](k), a_k complex, g_k REAL.
       (continuous-time limit with g_k const is the energy-conserving quadratic form d_x(u^2))."""
    def __init__(self, lam=1e-6, smooth_g=False): super().__init__(("u2",), lam); self.smooth_g = smooth_g
    def fit(self, U):
        X = self._F(U[:-1]); Y = np.fft.fft(U[1:], axis=-1); T, N, _ = X.shape
        kk = 2 * np.pi / (U.shape[1]) * np.fft.fftfreq(N, 1 / N)        # wavenumber up to a length scale
        self.c = np.zeros((N, 2), complex)
        for k in range(N):
            u, w, y = X[:, k, 0], X[:, k, 1], Y[:, k]
            # unknowns: Re a, Im a, g (real). y = (ar + i ai) u + i kk g w
            Ar = np.stack([u.real, -u.imag, -kk[k] * w.imag], 1); Ai = np.stack([u.imag, u.real, kk[k] * w.real], 1)
            A = np.vstack([Ar, Ai]); b = np.concatenate([y.real, y.imag])
            G = A.T @ A; G += self.lam * (np.trace(G) / 3 + 1e-12) * np.eye(3); p = np.linalg.solve(G, A.T @ b)
            self.c[k] = [p[0] + 1j * p[1], 1j * kk[k] * p[2]]
        return self

class SpecOpImplicit:
    """Learned implicit spectral flow map (closed-form fit, implicit solve at inference):
       u_hat_{t+1}(k) = a_k u_hat_t(k) + b_k N_hat(u_t)(k) + c_k N_hat(u_{t+1})(k),  N(u) = u^2 (per-k complex a,b,c)."""
    def __init__(self, lam=1e-6, iters=30, relax=1.0): self.lam, self.iters, self.relax = lam, iters, relax
    def fit(self, U):
        F = np.fft.fft(U, axis=1); W = np.fft.fft(U ** 2, axis=1)
        X = np.stack([F[:-1], W[:-1], W[1:]], -1); Y = F[1:]; T, N, m = X.shape; self.c = np.zeros((N, m), complex)
        for k in range(N):
            A = X[:, k, :]; G = A.conj().T @ A; G += self.lam * (np.trace(G).real / m + 1e-12) * np.eye(m)
            self.c[k] = np.linalg.solve(G, A.conj().T @ Y[:, k])
        return self
    def step(self, u):
        Fu, Wu = np.fft.fft(u), np.fft.fft(u ** 2); base = self.c[:, 0] * Fu + self.c[:, 1] * Wu
        v = np.real(np.fft.ifft(base + self.c[:, 2] * Wu))           # explicit predictor
        for _ in range(self.iters):
            vn = np.real(np.fft.ifft(base + self.c[:, 2] * np.fft.fft(v ** 2)))
            if np.max(np.abs(vn - v)) < 1e-10: v = vn; break
            v = (1 - self.relax) * v + self.relax * vn
        return v
    def rollout(self, u0, n):
        out = np.empty((n, len(u0))); u = u0
        for t in range(n):
            u = self.step(u)
            if not np.all(np.isfinite(u)) or np.abs(u).max() > 1e3: out[t:] = 0; self.blew = True; break
            out[t] = u
        else: self.blew = False
        return out

class SpecOpImplicitIV(SpecOpImplicit):
    """Per-wavenumber 2SLS for the implicit spectral map. Regressors [F_t, W_t, W_{t+1}];
       instruments [F_{t-1}, W_{t-1}, F_{t+2}, W_{t+2}, F_{t-2}, W_{t-2}] (independent of the white noise at t, t+1)."""
    def fit(self, U):
        F = np.fft.fft(U, axis=1); W = np.fft.fft(U ** 2, axis=1); n = len(U); t = np.arange(2, n - 2)
        X = np.stack([F[t], W[t], W[t + 1]], -1); Y = F[t + 1]
        Hh = np.stack([F[t - 1], W[t - 1], F[t + 2], W[t + 2], F[t - 2], W[t - 2]], -1)
        N = U.shape[1]; m = 3; self.c = np.zeros((N, m), complex)
        for k in range(N):
            H, A = Hh[:, k, :], X[:, k, :]
            Pa = H @ np.linalg.lstsq(H, A, rcond=None)[0]
            G = Pa.conj().T @ Pa; G += self.lam * (np.trace(G).real / m + 1e-12) * np.eye(m)
            self.c[k] = np.linalg.solve(G, Pa.conj().T @ Y[:, k])
        return self

class SpecOpImplicitCons(SpecOpImplicit):
    """Energy-structured implicit spectral map: u_{t+1}(k) = a_k u_t(k) + i k~ (beta_k W_t(k) + gamma_k W_{t+1}(k)),
       a_k complex, beta_k, gamma_k REAL (quadratic terms of conservative d_x(u^2) form). Closed-form real LS per k."""
    def fit(self, U):
        F = np.fft.fft(U, axis=1); W = np.fft.fft(U ** 2, axis=1); N = U.shape[1]
        kk = 2 * np.pi / N * np.fft.fftfreq(N, 1 / N); self.c = np.zeros((N, 3), complex)
        u, w0, w1, y = F[:-1], W[:-1], W[1:], F[1:]
        for k in range(N):
            ik = kk[k]
            Ar = np.stack([u[:, k].real, -u[:, k].imag, -ik * w0[:, k].imag, -ik * w1[:, k].imag], 1)
            Ai = np.stack([u[:, k].imag, u[:, k].real, ik * w0[:, k].real, ik * w1[:, k].real], 1)
            A = np.vstack([Ar, Ai]); b = np.concatenate([y[:, k].real, y[:, k].imag])
            G = A.T @ A; G += self.lam * (np.trace(G) / 4 + 1e-12) * np.eye(4); p = np.linalg.solve(G, A.T @ b)
            self.c[k] = [p[0] + 1j * p[1], 1j * ik * p[2], 1j * ik * p[3]]
        return self

class SpecOpImplicitConsBC(SpecOpImplicitCons):
    """Energy-structured implicit map fitted on RAW (spatially low-passed) noisy data with bias compensation of the
       attenuation term: G[a,a] -= T * N * sigma^2 on kept modes (noise variance per Fourier mode is N sigma^2)."""
    def __init__(self, lam=1e-6, sigma=0.0, keep=None, **kw): super().__init__(lam, **kw); self.sigma, self.keep = sigma, keep
    def fit(self, U):
        F = np.fft.fft(U, axis=1); W = np.fft.fft(U ** 2, axis=1); T1, N = len(U) - 1, U.shape[1]
        kk = 2 * np.pi / N * np.fft.fftfreq(N, 1 / N); self.c = np.zeros((N, 3), complex)
        u, w0, w1, y = F[:-1], W[:-1], W[1:], F[1:]; bias = T1 * N * self.sigma ** 2
        for k in range(N):
            if self.keep is not None and not self.keep[k]: continue          # pure-noise modes stay zero
            ik = kk[k]
            Ar = np.stack([u[:, k].real, -u[:, k].imag, -ik * w0[:, k].imag, -ik * w1[:, k].imag], 1)
            Ai = np.stack([u[:, k].imag, u[:, k].real, ik * w0[:, k].real, ik * w1[:, k].real], 1)
            A = np.vstack([Ar, Ai]); b = np.concatenate([y[:, k].real, y[:, k].imag])
            G = A.T @ A; G[0, 0] -= bias; G[1, 1] -= bias
            G += self.lam * (np.trace(A.T @ A) / 4 + 1e-12) * np.eye(4)
            p = np.linalg.solve(G, A.T @ b); self.c[k] = [p[0] + 1j * p[1], 1j * ik * p[2], 1j * ik * p[3]]
        return self
