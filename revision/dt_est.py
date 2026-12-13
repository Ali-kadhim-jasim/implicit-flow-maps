"""Estimate the effective sampling interval of the official KS data by matching lag-1 Fourier correlations
with a finely sampled ETDRK4 simulation of u_t + u u_x + u_xx + u_xxxx = 0 on [0, 32 pi)."""
import sys, json, numpy as np, scipy.io as sio
import os; sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.data_module import load_dataset

def sim_modes(seed, N=1024, L=32*np.pi, h=0.05, t_tr=300.0, t_tot=3000.0, K=101):
    rng = np.random.default_rng(seed); x = L*np.arange(N)/N
    u = 0.1*np.cos(6*np.pi*x/L + rng.uniform(0, 6.28)) + 0.01*rng.standard_normal(N); v = np.fft.rfft(u)
    k = 2*np.pi/L*np.arange(N//2+1); Lk = k**2 - k**4; E, E2 = np.exp(h*Lk), np.exp(h*Lk/2)
    M = 32; r = np.exp(1j*np.pi*(np.arange(1, M+1)-0.5)/M); LR = h*Lk[:, None] + r[None, :]
    Q = h*np.real(np.mean((np.exp(LR/2)-1)/LR, 1)); f1 = h*np.real(np.mean((-4-LR+np.exp(LR)*(4-3*LR+LR**2))/LR**3, 1))
    f2 = h*np.real(np.mean((2+LR+np.exp(LR)*(-2+LR))/LR**3, 1)); f3 = h*np.real(np.mean((-4-3*LR-LR**2+np.exp(LR)*(4-LR))/LR**3, 1))
    g = -0.5j*k; Nl = lambda v: g*np.fft.rfft(np.fft.irfft(v, N)**2)
    out = []; ntr = int(t_tr/h)
    for n in range(ntr + int(t_tot/h)):
        Nv = Nl(v); a = E2*v + Q*Nv; Na = Nl(a); b = E2*v + Q*Na; Nb = Nl(b); c = E2*a + Q*(2*Nb-Nv); Nc = Nl(c)
        v = E*v + Nv*f1 + 2*(Na+Nb)*f2 + Nc*f3
        if n >= ntr: out.append(v[:K].astype(np.complex64))
    return np.array(out)   # every h = 0.05

def lagcorr(F, lag):   # F: (T, K) complex Fourier modes; real part of normalised lag covariance per mode
    A, B = F[lag:], F[:-lag]
    return np.real(np.mean(A*np.conj(B), 0)) / np.mean(np.abs(F)**2, 0)

if __name__ == '__main__':
    S = np.concatenate([sim_modes(s) for s in (11, 12)])   # 2 x 60000 samples
    tr, _ = load_dataset("PDE_KS", 1); X = np.asarray(tr[0], float)            # clean X1train (10000 x 1024)
    Fo = np.fft.rfft(X, axis=1)[:, :101]
    ks = np.arange(1, 101)
    pow_off = np.mean(np.abs(Fo)**2, 0)[ks]; pow_sim = np.mean(np.abs(S)**2, 0)[ks] / (1024/1024)
    lags = np.arange(1, 41)                                   # tau = 0.05 ... 2.0
    Rsim = np.array([lagcorr(S, l)[ks] for l in lags])        # (40, 100)
    w = pow_off / pow_off.sum()                                # energy weights
    def fit_tau(R):
        err = np.array([np.sum(w*(R - Rsim[i])**2) for i in range(len(lags))])
        i = int(np.argmin(err)); i0, i1 = max(i-1, 0), min(i+1, len(lags)-1)
        # parabolic refinement
        if 0 < i < len(lags)-1:
            y0, y1, y2 = err[i0], err[i], err[i1]; d = 0.5*(y0-y2)/(y0-2*y1+y2)
        else: d = 0.0
        return 0.05*(lags[i] + d), err
    Roff = lagcorr(Fo, 1)[ks]
    tau, err = fit_tau(Roff)
    blocks = [fit_tau(lagcorr(Fo[j*1000:(j+1)*1000], 1)[ks])[0] for j in range(10)]
    # peak wavenumber and amplitude check
    res = {"tau_hat": tau, "tau_blocks": blocks, "tau_block_mean": float(np.mean(blocks)), "tau_block_sd": float(np.std(blocks, ddof=1)),
           "peak_k_off": int(ks[np.argmax(pow_off)]), "peak_k_sim": int(ks[np.argmax(pow_sim)]),
           "std_off": float(X.std()), "Roff": Roff.tolist(), "Rsim": Rsim.tolist(), "err": err.tolist(),
           "pow_off": pow_off.tolist(), "pow_sim": pow_sim.tolist()}
    x_sim = np.fft.irfft(np.concatenate([S[:2000], np.zeros((2000, 513-101), np.complex64)], 1), 1024, axis=1)
    res["std_sim"] = float(x_sim.std())
    json.dump(res, open("dt_est.json", "w"))
    print("tau", round(tau, 3), "blocks", np.round(blocks, 3), "mean", round(np.mean(blocks), 3), "sd", round(np.std(blocks, ddof=1), 3))
    print("peak k off/sim", res["peak_k_off"], res["peak_k_sim"], "std off/sim", round(res["std_off"], 3), round(res["std_sim"], 3))
    