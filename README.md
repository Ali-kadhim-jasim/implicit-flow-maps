# Implicit quadratic flow maps (IFM) for chaotic systems

Code and results for the paper *Implicit quadratic flow maps for forecasting chaotic systems from noisy and scarce data* (Ali Kadhim Jasim, submitted to Chaos, Solitons & Fractals).

IFM learns a one-step map

    x(t+1) = A x(t) + B q(x(t)) + C q(x(t+1)) + c

in closed form (ridge regression), and solves it implicitly at prediction time. For translation-invariant fields the operators are diagonal in Fourier space. A noise layer (time-reflected space–time Wiener filter, instrumental variables, weak form, output-error multiple shooting) and a stationarity-consistent selection rule that uses training data only complete the method.

## Results (CTF4Science composite, mean of E1–E12)

| Data | KS | Lorenz |
| --- | --- | --- |
| Public test files | 82.53 | 73.19 |
| Hidden Lorenz test (Kaggle, one submission) | — | 66.49 |
| Independent replicas (mean of 3) | 71.81 | 80.97 |
| Best published method (Wyder et al. 2025) | 18.88 | 64.54 |

All numbers are in `results/`.

## Layout

| File | What it does |
| --- | --- |
| `ifm/ifm.py` | denoising, dense IFM (ODEs), instrumental variables, training-only selection |
| `ifm/spec_op.py` | spectral IFM for fields, energy-structured variant |
| `ifm/shoot.py` | output-error multiple shooting for scarce noisy ODE data |
| `ifm/pool.py`, `ifm/weak.py` | candidate pool and weak-form sparse ODE for data-rich noisy ODE data |
| `ifm/solver.py` | the single entry point that routes each task (used by every script) |
| `ifm/run_official.py` | scores the frozen method on the public CTF4Science test files |
| `ifm/replicas.py` | builds and scores three independent replicas of every task |
| `ifm/ablate.py` | removes one component at a time |
| `ifm/make_submission.py` | writes the Kaggle Lorenz submission file |
| `ifm/kssim.py`, `ifm/exp_dt.py`, `ifm/exp_noise.py` | controlled KS experiments (sampling interval, noise level) |
| `band_sensitivity.sh` | re-runs the replicas with a wider and a narrower selection band |

The method files are the frozen version used for every result in the paper. The only change from the frozen copy is the line that locates the `ctf4science` package, so that the code runs outside the author's machine.

## Setup

```bash
git clone https://github.com/CTF-for-Science/ctf4science.git   # evaluator and data loader
pip install numpy scipy pandas pyyaml
export CTF4SCIENCE_DIR=$PWD/ctf4science
```

Put the public CTF4Science datasets (`PDE_KS`, `ODE_Lorenz`) in `ctf4science/data/` as the ctf4science README describes. The results were produced with ctf4science commit `426c4020`, Python 3.13, NumPy 2.5 and SciPy 1.18, on one CPU core.

## Reproduce

```bash
cd ifm
python run_official.py PDE_KS          # KS, public test files
python run_official.py ODE_Lorenz      # Lorenz, public test files
python replicas.py ks; python replicas.py lz
python ablate.py PDE_KS explicit       # one ablation; see ablate.py for the names
for s in 1 2 3; do python kssim.py $s; done
python exp_dt.py; python exp_noise.py
python make_submission.py path/to/Lorenz_Official/
```

## Licence

MIT, see `LICENSE`.
