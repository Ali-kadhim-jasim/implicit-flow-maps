"""Independent replicas of the 9 CTF pairs (never-seen data), solved by the SAME solver, scored by the OFFICIAL evaluate_custom."""
import numpy as np, json, sys, time
import os; sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.data_module import load_dataset
from ctf4science.eval_module import evaluate_custom
from solver import solve
from dev_lorenz import lorenz
from scipy.integrate import solve_ivp
def lorenz_r(T, r, x0, dt=0.05, spin=2000):
    f = lambda t, x: [10 * (x[1] - x[0]), x[0] * (r - x[2]) - x[1], x[0] * x[1] - 8 / 3 * x[2]]
    s = solve_ivp(f, (0, (T + spin) * dt), x0, t_eval=np.arange(T + spin) * dt, rtol=1e-10, atol=1e-10); return s.y.T[spin:]
def run(ds, spatial, pairs, tag, out):
    E = []
    for pid, (tr, init, truth, recon) in enumerate(pairs, 1):
        t = time.time(); pred, info = solve(spatial, tr, init, len(truth), recon)
        res = evaluate_custom(ds, pid, truth, pred); E += [res[k] for k in ["short_time", "long_time", "reconstruction"] if k in res]
        print(tag, pid, info, {k: round(v, 2) for k, v in res.items()}, f"({time.time()-t:.0f}s)", flush=True)
    print(tag, "E1..E12", [round(e, 2) for e in E], "AVG", round(float(np.mean(E)), 2), flush=True)
    out[tag] = E; json.dump(out, open("replicas.json", "w"), indent=1)
def ks_pairs(seed, src_pid, par_pid, off):
    rng = np.random.default_rng(seed); S = load_dataset("PDE_KS", 1)[0][0] if src_pid == 1 else load_dataset("PDE_KS", 8)[0][src_pid]; Pp = load_dataset("PDE_KS", 8)[0][par_pid]
    a, b = S[:9000], S[9000:10000]; n1, n2 = a + 1.0 * rng.normal(size=a.shape), a + 2.0 * rng.normal(size=a.shape)
    c = S[off:off + 100]; c_te = S[off + 100:off + 1100]; cn = c + 1.0 * rng.normal(size=c.shape)
    return [(a, None, b, False), (n1, None, a, True), (n1, None, b, False), (n2, None, a, True), (n2, None, b, False),
            (c, None, c_te, False), (cn, None, c_te, False),
            (Pp[:8900], Pp[8900:9000], Pp[9000:10000], False), (Pp[:4900], Pp[4900:5000], Pp[5000:6000], False)]
def lorenz_pairs(seed):
    rng = np.random.default_rng(seed); x0 = tuple(rng.normal(size=3) * 5 + [0, 0, 25])
    X = lorenz_r(11200, 28, x0); a, b = X[:10000], X[10000:11000]
    n1, n2 = a + 0.85 * rng.normal(size=a.shape), a + 1.65 * rng.normal(size=a.shape)
    c, c_te = X[10000:10100], X[10100:11100]; cn = c + 1.41 * rng.normal(size=c.shape)
    P1, P2 = lorenz_r(1100, 26.0, x0), lorenz_r(1100, 32.0, x0)
    return [(a, None, b, False), (n1, None, a, True), (n1, None, b, False), (n2, None, a, True), (n2, None, b, False),
            (c, None, c_te, False), (cn, None, c_te, False), (P1[:100], P1[:100], P1[100:1100], False), (P2[:100], P2[:100], P2[100:1100], False)]
if __name__ == "__main__":
    which = sys.argv[1]; out = {}
    try: out = json.load(open("replicas.json"))
    except Exception: pass
    if which == "ks":
        for seed, src, par, off in [(101, 1, 1, 3000), (202, 1, 2, 6000), (303, 0, 2, 4000)]:
            if f"KS-rep{seed}" in out: continue
            run("PDE_KS", True, ks_pairs(seed, src, par, off), f"KS-rep{seed}", out)
    else:
        for seed in [11, 22, 33]: run("ODE_Lorenz", False, lorenz_pairs(seed), f"LZ-rep{seed}", out)
