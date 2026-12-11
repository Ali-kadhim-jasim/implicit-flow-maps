"""Ablations on the OFFICIAL data: switch off ONE component at a time (no selection is made from these numbers)."""
import numpy as np, json, sys
import os; sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.data_module import load_dataset, get_config
from ctf4science.eval_module import evaluate
from ifm import wiener_spacetime_reflect, wiener_spacetime, wiener_time, select_and_fit, ImplicitPoly, ImplicitPolyIV, quad
from spec_op import SpecOp, SpecOpImplicit, SpecOpImplicitCons
class ExplicitPoly(ImplicitPoly):
    """explicit quadratic one-step map (no q(x_{t+1}) term) = NG-RC/OpInf-style discrete map"""
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12; Z = (X - self.mu) / self.sd
        F = np.hstack([np.ones((len(Z) - 1, 1)), Z[:-1], quad(Z[:-1])]); Y = Z[1:]
        G = F.T @ F; G += self.lam * np.trace(G) / len(G) * np.eye(len(G)); self.W0 = np.linalg.solve(G, F.T @ Y); return self
    def step(self, x):
        z = (x - self.mu) / self.sd; return (np.concatenate([[1.0], z, quad(z)[0]]) @ self.W0) * self.sd + self.mu
def solve(spatial, tr, init, n, recon, ab):
    if spatial: den = (lambda A: (A, 0.0)) if ab == "no_denoise" else (wiener_spacetime if ab == "periodic_wiener" else wiener_spacetime_reflect)
    else: den = (lambda A: (A, 0.0)) if ab == "no_denoise" else wiener_time
    D, s = den(tr)
    if recon: return D
    if ab == "no_denoise": s = wiener_spacetime_reflect(tr)[1] if spatial else wiener_time(tr)[1]   # keep noise flag for routing
    src = init if init is not None else D
    if spatial:
        if ab == "explicit": m, _ = select_and_fit(src, lambda l: SpecOp(("u2",), l))
        elif init is None and s > 0 and ab != "no_energy": m, _ = select_and_fit(src, lambda l: SpecOpImplicitCons(l, relax=0.5))
        else: m, _ = select_and_fit(src, lambda l: SpecOpImplicit(l, relax=0.5))
    else:
        if ab == "explicit": m, _ = select_and_fit(src, lambda l: ExplicitPoly(l))
        elif init is None and s > 0 and len(tr) <= 1000:
            if ab == "no_OE": m, _ = select_and_fit(src, lambda l: ImplicitPoly(l))
            elif ab == "no_stationarity": from shoot import fit_shoot; m = fit_shoot(tr, D)
            else: from shoot import fit_shoot_select; m = fit_shoot_select(tr, D)
        elif init is None and s > 0:
            if ab == "no_pool": m, _ = select_and_fit(src, lambda l: ImplicitPoly(l))
            elif ab == "IV_only": m, _ = select_and_fit(D, lambda l: ImplicitPolyIV(l), fitdata=tr)
            else: from pool import pool_select; m = pool_select(tr, D)
        else: m, _ = select_and_fit(src, lambda l: ImplicitPoly(l))
    return m.rollout(src[-1], n)
if __name__ == "__main__":
    ds, ab = sys.argv[1], sys.argv[2]; pids = [int(p) for p in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    cfg = get_config(ds); spatial = cfg["type"] == "spatio-temporal"; out = {}
    for pair in cfg["pairs"]:
        pid = pair["id"]
        if pids and pid not in pids: continue
        train, init = load_dataset(ds, pid)
        pred = solve(spatial, train[0], init, cfg["metadata"]["matrix_shapes"][pair["test"]][0], pair["metrics"] == ["reconstruction"], ab)
        res = evaluate(ds, pid, pred); out[pid] = res; print(ds, ab, pid, {k: round(v, 2) for k, v in res.items()}, flush=True)
    try: allr = json.load(open(f"ablations_{ds}.json"))
    except Exception: allr = {}
    allr.setdefault(ds, {}).setdefault(ab, {}).update({str(k): v for k, v in out.items()}); json.dump(allr, open(f"ablations_{ds}.json", "w"), indent=1)
