import numpy as np, sys
from scipy.integrate import solve_ivp
import os; sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.eval_module import long_time_forecast_dynamical, short_time_forecast
from ifm import ImplicitPoly, quad, wiener_time
def lorenz(T, dt=0.05, x0=(1, 1, 1), spin=2000):
    f = lambda t, x: [10 * (x[1] - x[0]), x[0] * (28 - x[2]) - x[1], x[0] * x[1] - 8 / 3 * x[2]]
    s = solve_ivp(f, (0, (T + spin) * dt), x0, t_eval=np.arange(T + spin) * dt, rtol=1e-10, atol=1e-10)
    return s.y.T[spin:]
class ImplicitPolyIV(ImplicitPoly):
    """2SLS: instruments = [1, z_{t-1}, q(z_{t-1}), z_{t+2}, q(z_{t+2}), z_{t-2}, q(z_{t-2})] -> consistent under white noise"""
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12; Z = (X - self.mu) / self.sd; n = len(Z)
        t = np.arange(2, n - 2)
        F = np.hstack([np.ones((len(t), 1)), Z[t], quad(Z[t]), quad(Z[t + 1])]); Y = Z[t + 1]
        H = np.hstack([np.ones((len(t), 1)), Z[t - 1], quad(Z[t - 1]), Z[t + 2], quad(Z[t + 2]), Z[t - 2], quad(Z[t - 2])])
        Pf = H @ np.linalg.lstsq(H, F, rcond=None)[0]                        # first stage: project regressors on instruments
        G = Pf.T @ Pf; G += self.lam * np.trace(G) / len(G) * np.eye(len(G)); self.W = np.linalg.solve(G, Pf.T @ Y); return self
if __name__ == "__main__":
    X = lorenz(11000 + 1000, x0=(1.0, 2.0, 20.0)); tr, te = X[:10000], X[10000:11000]
    sdx = tr.std(0).mean(); rng = np.random.default_rng(0)
    for sig in [0.85, 1.65]:
        Y = tr + sig * rng.normal(size=tr.shape)
        for name, mk, data in [("LS raw", ImplicitPoly, Y), ("LS wiener", ImplicitPoly, wiener_time(Y)[0]),
                               ("IV raw", ImplicitPolyIV, Y), ("IV wiener", ImplicitPolyIV, wiener_time(Y)[0])]:
            row = []
            for lam in [1e-10, 1e-6]:
                m = mk(lam).fit(data); Q = m.rollout(wiener_time(Y)[0][-1], 1000)
                row.append(f"lam {lam}: long {long_time_forecast_dynamical(te, Q, 500, 41):7.2f} r={np.median(Q[-200:].std(0)/tr.std(0)):.2f}")
            print(f"sigma {sig} {name:10s}", " | ".join(row), flush=True)
    m = ImplicitPoly(1e-10).fit(tr); Q = m.rollout(tr[-1], 1000); print("clean LS reference long:", round(long_time_forecast_dynamical(te, Q, 500, 41), 2))
