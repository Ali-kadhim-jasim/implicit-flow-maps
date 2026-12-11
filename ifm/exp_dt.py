"""Controlled experiment A: sampling interval. Explicit vs implicit spectral quadratic map, same selection rule."""
import sys, json, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.eval_module import short_time_forecast, long_time_forecast_spatio_temporal
from ifm import select_and_fit
from spec_op import SpecOp, SpecOpImplicit

DTS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]; BASE = 0.25; NTR, NTE = 2000, 1000
out = {}
for seed in (1, 2, 3):
    U = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"ks_seed{seed}.npy")).astype(float)
    for dt in DTS:
        S = U[::int(round(dt / BASE))][:NTR + NTE]; tr, te = S[:NTR], S[NTR:]
        for name, make in (("explicit", lambda l: SpecOp(("u2",), l)), ("implicit", lambda l: SpecOpImplicit(l, relax=0.5))):
            m, lam = select_and_fit(tr, make)
            P = m.rollout(tr[-1], NTE); blew = bool(getattr(m, "blew", False))
            r = {"st": short_time_forecast(te, P, 20), "lt": long_time_forecast_spatio_temporal(te, P, 200, 100),
                 "amp": float(P[-200:].std(1).mean() / te.std(1).mean()), "blew": blew, "lam": lam}
            r["st"], r["lt"] = max(-100.0, min(100.0, r["st"])), max(-100.0, min(100.0, r["lt"]))
            out[f"{seed}|{dt}|{name}"] = r
            print(seed, dt, name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp_dt.json"), "w"), indent=1)
