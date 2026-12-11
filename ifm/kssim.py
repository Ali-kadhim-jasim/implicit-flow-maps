"""KS simulator (ETDRK4, Kassam & Trefethen 2005): u_t + u u_x + u_xx + u_xxxx = 0 on [0, L), periodic."""
import numpy as np

def ks_trajectory(seed, N=1024, L=32 * np.pi, h=0.05, t_transient=300.0, t_total=6000.0, save_every=0.25):
    rng = np.random.default_rng(seed)
    x = L * np.arange(N) / N
    u = 0.1 * np.cos(2 * np.pi * x / L * 3 + rng.uniform(0, 2 * np.pi)) + 0.01 * rng.standard_normal(N)
    v = np.fft.rfft(u)
    k = 2 * np.pi / L * np.arange(N // 2 + 1)
    Lk = k ** 2 - k ** 4
    E, E2 = np.exp(h * Lk), np.exp(h * Lk / 2)
    M = 32; r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = h * Lk[:, None] + r[None, :]
    Q = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = h * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1))
    f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, axis=1))
    f3 = h * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1))
    g = -0.5j * k
    def Nl(v): return g * np.fft.rfft(np.fft.irfft(v, N) ** 2)
    n_tr = int(round(t_transient / h)); n_tot = int(round(t_total / h)); stride = int(round(save_every / h))
    out = []
    for n in range(n_tr + n_tot):
        Nv = Nl(v); a = E2 * v + Q * Nv; Na = Nl(a); b = E2 * v + Q * Na; Nb = Nl(b)
        c = E2 * a + Q * (2 * Nb - Nv); Nc = Nl(c)
        v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        if n >= n_tr and (n - n_tr) % stride == 0: out.append(np.fft.irfft(v, N))
    return np.array(out)   # sampled every save_every

if __name__ == "__main__":
    import sys, time
    seed = int(sys.argv[1]); t = time.time()
    U = ks_trajectory(seed)
    import os; np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"ks_seed{seed}.npy"), U.astype(np.float32))
    print(seed, U.shape, float(U.std()), round(time.time() - t, 1), "s", flush=True)
