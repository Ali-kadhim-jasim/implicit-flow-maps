"""IFM vs explicit map vs structure-matched baselines (PDE-FIND, continuous-time spectral OpInf) on the official KS data
   and on fully simulated KS replicas at dt = 0.025. Official CTF metrics plus valid prediction time and PDF distance."""
import sys, json, time, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ifm")); sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.data_module import load_dataset, get_config, _load_test_data
from ctf4science.eval_module import evaluate_custom
from solver import solve
from ifm import wiener_spacetime_reflect, select_and_fit
from spec_op import SpecOp
from simks import ks_sim, PDEFind, SpecOpInfCT, select_holdout, NyquistSafe

LYAP = 0.0  # filled from lyap.json if present
try: LYAP = json.load(open("lyap.json"))["ks_nu1"]
except Exception: pass
DT = 0.025

def vpt(truth, pred, thr=0.5):
    clim = np.sqrt(np.mean(np.sum(truth ** 2, 1)))
    e = np.linalg.norm(pred - truth, axis=1) / clim
    bad = np.nonzero(~(e < thr))[0]; n = bad[0] if len(bad) else len(e)
    return n * DT * LYAP if LYAP else n * DT

def hellinger(truth, pred, k=200, bins=60):
    a = truth[-k:].ravel(); b = pred[-k:].ravel(); lo, hi = np.percentile(a, [0.1, 99.9]); edges = np.linspace(lo - 1, hi + 1, bins + 1)
    p = np.histogram(np.clip(a, edges[0], edges[-1]), edges)[0].astype(float); q = np.histogram(np.clip(b, edges[0], edges[-1]), edges)[0].astype(float)
    p /= p.sum(); q /= max(q.sum(), 1e-300); return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))

def methods_for(tr, init, n):
    D, s = wiener_spacetime_reflect(tr); src = init if init is not None else D
    out = {}
    t = time.time(); P, info = solve(True, tr, init, n, False); out["IFM"] = (P, time.time() - t)
    t = time.time(); m, _ = select_and_fit(src, lambda l: SpecOp(("u2",), l)); out["Explicit"] = (m.rollout(src[-1], n), time.time() - t)
    t = time.time(); g, m = select_holdout(src, lambda tol: NyquistSafe(PDEFind(DT, tol)), [0.01, 0.05, 0.2, 0.5]); out["PDE-FIND"] = (m.rollout(src[-1], n), time.time() - t)
    t = time.time(); g, m = select_holdout(src, lambda lam: NyquistSafe(SpecOpInfCT(DT, lam)), [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]); out["OpInf-CT"] = (m.rollout(src[-1], n), time.time() - t)
    return out

def run(tag, pairs, ds="PDE_KS"):
    res = {}
    for pid, (tr, init, truth, recon) in enumerate(pairs, 1):
        if recon:
            P, _ = solve(True, tr, None, len(truth), True); r = evaluate_custom(ds, pid, truth, P)
            for mth in ("IFM", "Explicit", "PDE-FIND", "OpInf-CT"): res.setdefault(mth, {})[pid] = {"reconstruction": r["reconstruction"]}
            print(tag, pid, "recon", round(r["reconstruction"], 2), flush=True); continue
        for mth, (P, sec) in methods_for(tr, init, len(truth)).items():
            r = evaluate_custom(ds, pid, truth, P); r = {k: float(np.clip(v, -100, 100)) for k, v in r.items()}
            r["vpt"] = vpt(truth, P); r["hellinger"] = hellinger(truth, P); r["sec"] = sec
            res.setdefault(mth, {})[pid] = r
            print(tag, pid, mth, {k: round(v, 3) for k, v in r.items()}, flush=True)
        json.dump(res, open(f"cmp_{tag}.json", "w"), indent=1)
    for mth, d in res.items():
        E = [d[p][k] for p in range(1, 10) for k in ("short_time", "long_time", "reconstruction") if k in d[p]]
        print(tag, mth, "E1..E12", [round(e, 2) for e in E], "AVG", round(float(np.mean(E)), 2), flush=True)
    json.dump(res, open(f"cmp_{tag}.json", "w"), indent=1)

def official_pairs():
    cfg = get_config("PDE_KS"); P = []
    for pair in cfg["pairs"]:
        pid = pair["id"]; train, init = load_dataset("PDE_KS", pid); truth = _load_test_data("PDE_KS", pid)
        P.append((np.asarray(train[0], float), None if init is None else np.asarray(init, float), np.asarray(truth, float), pair["metrics"] == ["reconstruction"]))
    return P

def sim_pairs(seed):
    rng = np.random.default_rng(seed)
    A = ks_sim(seed * 10 + 1, 11000); B = ks_sim(seed * 10 + 2, 11000); C = ks_sim(seed * 10 + 3, 11000)
    Dd = ks_sim(seed * 10 + 4, 1100); Ee = ks_sim(seed * 10 + 5, 1100)
    F = ks_sim(seed * 10 + 6, 1100, nu=0.95); G = ks_sim(seed * 10 + 7, 1100, nu=1.15)
    sd = A[:10000].std(); s_med, s_high = (1.0 / 1.17) * sd, (2.0 / 1.17) * sd
    b, c = B[:10000], C[:10000]; bn = b + s_med * rng.standard_normal(b.shape); cn = c + s_high * rng.standard_normal(c.shape)
    en = Ee[:100] + s_med * rng.standard_normal((100, 1024))
    return [(A[:10000], None, A[10000:], False), (bn, None, b, True), (bn, None, B[10000:], False), (cn, None, c, True),
            (cn, None, C[10000:], False), (Dd[:100], None, Dd[100:], False), (en, None, Ee[100:], False),
            (F[:100], F[:100], F[100:], False), (G[:100], G[:100], G[100:], False)]

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "official": run("official", official_pairs())
    else:
        for seed in map(int, sys.argv[2:]): run(f"sim{seed}", sim_pairs(seed))
