"""Convergence statistics of the implicit solves in the final forecasts, and total wall time per task (selection included)."""
import sys, json, time, numpy as np
sys.path.insert(0, "/home/claude/ctf/ifm"); sys.path.insert(0, "/home/claude/ctf/ctf4science")
import spec_op, ifm
from ctf4science.data_module import load_dataset, get_config
from solver import solve
LOG = {"it": [], "res": [], "cap": 0, "n": 0}
def step_logged(self, u):
    Fu, Wu = np.fft.fft(u), np.fft.fft(u ** 2); base = self.c[:, 0] * Fu + self.c[:, 1] * Wu
    v = np.real(np.fft.ifft(base + self.c[:, 2] * Wu)); it = self.iters
    for i in range(self.iters):
        vn = np.real(np.fft.ifft(base + self.c[:, 2] * np.fft.fft(v ** 2)))
        if np.max(np.abs(vn - v)) < 1e-10: v = vn; it = i + 1; break
        v = (1 - self.relax) * v + self.relax * vn
    r = np.max(np.abs(np.real(np.fft.ifft(base + self.c[:, 2] * np.fft.fft(v ** 2))) - v)) / (np.max(np.abs(v)) + 1e-300)
    LOG["it"].append(it); LOG["res"].append(float(r)); LOG["n"] += 1; LOG["cap"] += int(it == self.iters)
    return v
spec_op.SpecOpImplicit.step = step_logged
NLOG = {"it": [], "res": [], "cap": 0, "n": 0}
def nstep(self, x):
    z = (x - self.mu) / self.sd; d = len(z); W = self.W
    base = W[0] + z @ W[1:1 + d] + ifm.quad(z)[0] @ W[1 + d:1 + d + d * (d + 1) // 2]; Cq = W[1 + d + d * (d + 1) // 2:]
    v = base + ifm.quad(z)[0] @ Cq; iu = np.triu_indices(d); it = 50
    for i in range(50):
        r = v - base - ifm.quad(v)[0] @ Cq; Jq = np.zeros((len(iu[0]), d))
        for j, (a, b) in enumerate(zip(*iu)): Jq[j, a] += v[b]; Jq[j, b] += v[a]
        J = np.eye(d) - (Jq.T @ Cq).T; dv = np.linalg.solve(J, r); v = v - dv
        if np.max(np.abs(dv)) < 1e-12: it = i + 1; break
    rr = np.max(np.abs(v - base - ifm.quad(v)[0] @ Cq)) / (np.max(np.abs(v)) + 1e-300)
    NLOG["it"].append(it); NLOG["res"].append(float(rr)); NLOG["n"] += 1; NLOG["cap"] += int(it == 50)
    return v * self.sd + self.mu
ifm.ImplicitPoly.step = nstep
out = {}
for ds, spatial in (("PDE_KS", True), ("ODE_Lorenz", False)):
    for pair in get_config(ds)["pairs"]:
        pid = pair["id"]
        if pair["metrics"] == ["reconstruction"]: continue
        tr, init = load_dataset(ds, pid); n = 1000
        L = LOG if spatial else NLOG; k0 = L["n"]; c0 = L["cap"]; t = time.time()
        P, info = solve(spatial, np.asarray(tr[0], float), None if init is None else np.asarray(init, float), n, False)
        out[f"{ds}|{pid}"] = {"sec": time.time() - t, "info": str(info)}
        print(ds, pid, round(time.time() - t, 1), "s", info, flush=True)
def summ(L):
    it = np.array(L["it"]); r = np.array(L["res"])
    return {"steps": L["n"], "median_it": float(np.median(it)) if len(it) else None, "p99_it": float(np.percentile(it, 99)) if len(it) else None,
            "cap_frac": L["cap"] / max(L["n"], 1), "median_res": float(np.median(r)) if len(r) else None, "max_res": float(r.max()) if len(r) else None}
out["fixed_point"] = summ(LOG); out["newton"] = summ(NLOG); print(out["fixed_point"], out["newton"])
json.dump(out, open("solve_stats.json", "w"), indent=1)
