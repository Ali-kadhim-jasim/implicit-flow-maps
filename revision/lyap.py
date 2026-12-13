import numpy as np, json
from simks import KX, N_GRID, etdrk4_coeffs
from scipy.integrate import solve_ivp
def ks_lmax(nu=1.0, h=0.025, T=3000.0, renorm=1.0, d0=1e-8, seed=3):
    rng = np.random.default_rng(seed); Lk = KX**2 - nu*KX**4; g = -0.5j*KX
    Nl = lambda v: g*np.fft.rfft(np.fft.irfft(v, N_GRID)**2); E, E2, Q, f1, f2, f3 = etdrk4_coeffs(Lk, h)
    def step(v):
        Nv = Nl(v); a = E2*v + Q*Nv; Na = Nl(a); b = E2*v + Q*Na; Nb = Nl(b); c = E2*a + Q*(2*Nb-Nv); Nc = Nl(c)
        return E*v + Nv*f1 + 2*(Na+Nb)*f2 + Nc*f3
    u = 0.1*np.cos(6*np.pi*np.arange(N_GRID)/N_GRID) + 0.01*rng.standard_normal(N_GRID); v = np.fft.rfft(u)
    for _ in range(int(300/h)): v = step(v)
    p = rng.standard_normal(N_GRID); w = v + np.fft.rfft(p/np.linalg.norm(p)*d0); s = 0.0; nr = int(renorm/h); K = int(T/renorm)
    for _ in range(K):
        for _ in range(nr): v, w = step(v), step(w)
        dv = np.fft.irfft(w - v, N_GRID); d = np.linalg.norm(dv); s += np.log(d/d0); w = v + np.fft.rfft(dv*(d0/d))
    return s/(K*renorm)
def lorenz_lmax(T=2000.0, dt=0.01):
    f = lambda t, X: [10*(X[1]-X[0]), X[0]*(28-X[2])-X[1], X[0]*X[1]-8/3*X[2], 10*(X[4]-X[3]), X[3]*(28-X[5])-X[4]+0, X[3]*X[4]-8/3*X[5]]
    x = np.array([1., 1., 20.]); x = solve_ivp(lambda t, X: f(t, list(X)+[0,0,0])[:3], (0, 50), x, rtol=1e-9, atol=1e-9).y[:, -1]
    d0 = 1e-8; y = x + np.array([d0, 0, 0]); s = 0; n = int(T)
    F = lambda t, X: [10*(X[1]-X[0]), X[0]*(28-X[2])-X[1], X[0]*X[1]-8/3*X[2]]
    for _ in range(n):
        x = solve_ivp(F, (0, 1), x, rtol=1e-10, atol=1e-12).y[:, -1]; y = solve_ivp(F, (0, 1), y, rtol=1e-10, atol=1e-12).y[:, -1]
        d = np.linalg.norm(y-x); s += np.log(d/d0); y = x + (y-x)*d0/d
    return s/n
if __name__ == "__main__":
    r = {"ks_nu1": ks_lmax(1.0), "lorenz": lorenz_lmax()}
    print(r); json.dump(r, open("lyap.json", "w"))
