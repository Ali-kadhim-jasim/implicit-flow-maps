"""Non-quadratic test: Thomas' cyclically symmetric attractor (sine nonlinearity), scored like Lorenz pair 1 (rich) and
   pair 6 (100 samples), by the frozen ODE routing of IFM (dense implicit quadratic map)."""
import sys, json, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ifm")); sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from scipy.integrate import solve_ivp
from ctf4science.eval_module import evaluate_custom
from solver import solve
from dev_lorenz import lorenz
B = 0.208186
f = lambda t, x: [np.sin(x[1]) - B * x[0], np.sin(x[2]) - B * x[1], np.sin(x[0]) - B * x[2]]
def traj(seed, n, dt, spin=3000):
    x0 = np.random.default_rng(seed).uniform(-1, 1, 3)
    s = solve_ivp(f, (0, (n + spin) * dt), x0, t_eval=np.arange(n + spin) * dt, rtol=1e-10, atol=1e-10); return s.y.T[spin:]
def lmax(T=20000.0):
    x = traj(9, 1, 1.0)[0]; d0 = 1e-8; y = x + [d0, 0, 0]; s = 0; n = int(T / 10)
    for _ in range(n):
        x = solve_ivp(f, (0, 10), x, rtol=1e-10, atol=1e-12).y[:, -1]; y = solve_ivp(f, (0, 10), y, rtol=1e-10, atol=1e-12).y[:, -1]
        d = np.linalg.norm(y - x); s += np.log(d / d0); y = x + (y - x) * d0 / d
    return s / (n * 10)
out = {"lambda": lmax()}; print(out, flush=True)
for dt in (0.1, 0.5):
    for seed in (1, 2, 3):
        X = traj(seed, 11100, dt)
        for name, tr, te in (("rich", X[:10000], X[10000:11000]), ("scarce", X[10000:10100], X[10100:11100])):
            P, info = solve(False, tr, None, len(te), False); r = evaluate_custom("ODE_Lorenz", 1, te, P)
            r = {k: float(np.clip(v, -100, 100)) for k, v in r.items()}; out[f"{dt}|{seed}|{name}"] = r
            print(dt, seed, name, info, {k: round(v, 2) for k, v in r.items()}, flush=True)
json.dump(out, open("thomas.json", "w"), indent=1)
