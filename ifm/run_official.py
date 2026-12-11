import numpy as np, json, sys
import os; sys.path.insert(0, os.environ.get("CTF4SCIENCE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctf4science")))
from ctf4science.data_module import load_dataset, get_config
from ctf4science.eval_module import evaluate
from solver import solve
ALL = {}
for ds in (sys.argv[1:] or ["PDE_KS", "ODE_Lorenz"]):
    cfg = get_config(ds); spatial = cfg["type"] == "spatio-temporal"; E = []
    for pair in cfg["pairs"]:
        pid = pair["id"]; train, init = load_dataset(ds, pid)
        pred, info = solve(spatial, train[0], init, cfg["metadata"]["matrix_shapes"][pair["test"]][0], pair["metrics"] == ["reconstruction"])
        res = evaluate(ds, pid, pred); E += [res[k] for k in ["short_time", "long_time", "reconstruction"] if k in res]
        print(ds, pid, info, {k: round(v, 2) for k, v in res.items()}, flush=True)
    print(ds, "E1..E12", [round(e, 2) for e in E], "AVG", round(float(np.mean(E)), 2), flush=True); ALL[ds] = E
json.dump(ALL, open("official_" + "_".join(sys.argv[1:] or ["all"]) + ".json", "w"))
