import sys, json, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ifm")); sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.data_module import load_dataset, get_config, _load_test_data
from solver import solve
LAM, DT = json.load(open("lyap.json"))["lorenz"], 0.05
def vpt(T, P, thr=0.5):
    clim = np.sqrt(np.mean(np.sum((T - T.mean(0)) ** 2, 1))); e = np.linalg.norm(P - T, axis=1) / clim
    bad = np.nonzero(~(e < thr))[0]; return (bad[0] if len(bad) else len(e)) * DT * LAM
def hell(T, P, k=500, bins=41):
    h = []
    for j in range(T.shape[1]):
        a, b = T[-k:, j], P[-k:, j]; ed = np.linspace(a.min() - 1, a.max() + 1, bins + 1)
        p = np.histogram(np.clip(a, ed[0], ed[-1]), ed)[0] / len(a); q = np.histogram(np.clip(b, ed[0], ed[-1]), ed)[0] / len(b)
        h.append(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))
    return float(np.mean(h))
out = {}
for pair in get_config("ODE_Lorenz")["pairs"]:
    pid = pair["id"]
    if pair["metrics"] == ["reconstruction"]: continue
    tr, init = load_dataset("ODE_Lorenz", pid); T = np.asarray(_load_test_data("ODE_Lorenz", pid), float)
    P, info = solve(False, np.asarray(tr[0], float), None if init is None else np.asarray(init, float), len(T), False)
    out[pid] = {"vpt": vpt(T, P), "hellinger": hell(T, P)}; print(pid, out[pid], flush=True)
json.dump(out, open("lz_metrics.json", "w"), indent=1)
