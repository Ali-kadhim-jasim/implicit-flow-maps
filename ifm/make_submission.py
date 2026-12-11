"""Frozen method (snapshot_v3 solver) -> Kaggle CTF4Science Lorenz submission. One submission only."""
import numpy as np, pandas as pd, yaml, scipy.io as sio, sys, time, hashlib
import os
from solver import solve
root = sys.argv[1] if len(sys.argv) > 1 else "Lorenz_Official/"   # folder with the Kaggle Lorenz_Official data
cfg = yaml.safe_load(open(root + "Lorenz_Official.yaml"))
def L(f):
    m = sio.loadmat(root + "train/" + f); return m[[k for k in m if not k.startswith("__")][0]].astype(float)
rows = []
for pair in cfg["pairs"]:
    pid = pair["id"]; tr = L(pair["train"][0]); init = L(pair["initialization"]) if "initialization" in pair else None
    T = cfg["metadata"]["matrix_shapes"][pair["test"]][0]; t0 = time.time()
    pred, info = solve(False, tr, init, T, pair["metrics"] == ["reconstruction"])
    assert pred.shape == (T, 3) and np.all(np.isfinite(pred)), (pid, pred.shape)
    print(f"pair {pid}: T={T} {info} ({time.time()-t0:.0f}s) pred mean {pred.mean(0).round(2)} std {pred.std(0).round(2)}", flush=True)
    rows.append(pd.DataFrame({"id": [f"{pid}_{t}" for t in range(T)], "pair_id": pid, "timestep": np.arange(T),
                              "x": pred[:, 0], "y": pred[:, 1], "z": pred[:, 2]}))
sub = pd.concat(rows, ignore_index=True); out = "submission.csv"
sub.to_csv(out, index=False); print("rows", len(sub), "per pair", sub.groupby("pair_id").size().to_dict())
print("sha256", hashlib.sha256(open(out, "rb").read()).hexdigest()[:16])
