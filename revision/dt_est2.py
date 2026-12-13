import sys, json, numpy as np
import os; sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.data_module import load_dataset
from dt_est import sim_modes, lagcorr   # noqa (re-runs nothing: guarded below)
S = np.concatenate([sim_modes(s, t_tot=1500.0) for s in (11, 12)])   # h = 0.05
tr, _ = load_dataset("PDE_KS", 1); X = np.asarray(tr[0], float)
Fo = np.fft.rfft(X, axis=1)[:, :101]; ks = np.arange(1, 61)
simlags = np.arange(1, 61)                                 # 0.05 ... 3.0
Rsim = np.array([lagcorr(S, l)[ks] for l in simlags])
w = np.mean(np.abs(Fo)**2, 0)[ks]; w = w / w.sum()
M = [10, 20, 40, 60, 80]
def Rs_at(t):  # interpolate sim correlation at time lag t
    x = simlags * 0.05; return np.array([np.interp(t, x, Rsim[:, j]) for j in range(len(ks))])
taus = np.linspace(0.005, 0.06, 221)
def fit(F):
    Ro = {m: lagcorr(F, m)[ks] for m in M}
    err = [sum(np.sum(w * (Ro[m] - Rs_at(m * t))**2) for m in M) for t in taus]
    return float(taus[int(np.argmin(err))])
t_all = fit(Fo); blocks = [fit(Fo[j*2000:(j+1)*2000]) for j in range(5)]
print("tau (all) %.4f ; blocks" % t_all, np.round(blocks, 4), "mean %.4f sd %.4f" % (np.mean(blocks), np.std(blocks, ddof=1)))
Ro = {m: lagcorr(Fo, m)[ks].tolist() for m in M}
json.dump({"tau": t_all, "blocks": blocks, "Ro": Ro, "Rsim": Rsim.tolist(), "ks": ks.tolist(), "M": M, "w": w.tolist()}, open("dt_est2.json", "w"))
