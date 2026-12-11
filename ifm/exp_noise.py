"""Controlled experiment B: measurement noise at a coarse interval (dt = 0.75).
   raw: implicit map fitted and selected on the noisy record; wiener: + time-reflected space-time Wiener filter;
   full: the frozen IFM solver (Wiener + energy-structured quadratic terms)."""
import sys, json, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.eval_module import short_time_forecast, long_time_forecast_spatio_temporal
from ifm import select_and_fit, wiener_spacetime_reflect
from spec_op import SpecOpImplicit
from solver import solve

RHOS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]; STRIDE, NTR, NTE = 3, 2000, 1000
out = {}
for seed in (1, 2, 3):
    U = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"ks_seed{seed}.npy")).astype(float)
    S = U[::STRIDE][:NTR + NTE]; clean, te = S[:NTR], S[NTR:]
    Sk = (np.abs(np.fft.fft(clean, axis=1)) ** 2).mean(0); sd = clean.std()
    for rho in RHOS:
        rng = np.random.default_rng(1000 * seed + int(100 * rho)); sig = rho * sd
        noisy = clean + sig * rng.standard_normal(clean.shape)
        Nk = sig ** 2 * clean.shape[1]; band = Sk > 0.01 * Sk.max()
        att = float(np.sum(Sk[band] * Sk[band] / (Sk[band] + Nk)) / np.sum(Sk[band]))   # energy-weighted S/(S+N)
        D = wiener_spacetime_reflect(noisy)[0]
        variants = {}
        m, _ = select_and_fit(noisy, lambda l: SpecOpImplicit(l, relax=0.5)); variants["raw"] = (m.rollout(noisy[-1], NTE), m)
        m, _ = select_and_fit(D, lambda l: SpecOpImplicit(l, relax=0.5)); variants["wiener"] = (m.rollout(D[-1], NTE), m)
        P, _info = solve(True, noisy, None, NTE, False); variants["full"] = (P, None)
        for name, (P, m) in variants.items():
            r = {"st": max(-100.0, short_time_forecast(te, P, 20)), "lt": max(-100.0, long_time_forecast_spatio_temporal(te, P, 200, 100)),
                 "amp": float(P[-200:].std(1).mean() / te.std(1).mean()), "att": att,
                 "recon": float(100 * (1 - np.linalg.norm(D - clean) / np.linalg.norm(clean)))}
            out[f"{seed}|{rho}|{name}"] = r
            print(seed, rho, name, {k: round(v, 3) for k, v in r.items()}, flush=True)
            json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp_noise.json"), "w"), indent=1)
