"""Control: explicit spectral map with the same number of coefficients per wavenumber as IFM (u, u^2, u^3)."""
import sys, json, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ifm")); sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.eval_module import short_time_forecast, long_time_forecast_spatio_temporal
from ifm import select_and_fit
from spec_op import SpecOp
out = {}
for seed in (1, 2, 3):
    U = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ifm", f"ks_seed{seed}.npy")).astype(float)
    for dt in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        S = U[::int(round(dt / 0.25))][:3000]; tr, te = S[:2000], S[2000:]
        m, lam = select_and_fit(tr, lambda l: SpecOp(("u2", "u3"), l))
        P = m.rollout(tr[-1], 1000); blew = bool(getattr(m, "blew", False))
        r = {"st": max(-100., min(100., short_time_forecast(te, P, 20))), "lt": max(-100., min(100., long_time_forecast_spatio_temporal(te, P, 200, 100))), "blew": blew}
        out[f"{seed}|{dt}"] = r; print(seed, dt, r, flush=True)
        json.dump(out, open("exp_ctrl.json", "w"), indent=1)
