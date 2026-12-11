"""Single entry point used by BOTH the official run and the independent replicas (identical logic)."""
import numpy as np
from ifm import wiener_spacetime_reflect, wiener_time, select_and_fit, ImplicitPoly, ImplicitPolyIV
from spec_op import SpecOpImplicit, SpecOpImplicitCons
def solve(spatial, tr, init, n_test, reconstruction):
    den = wiener_spacetime_reflect if spatial else wiener_time
    D, s = den(tr)
    if reconstruction: return D, f"denoise s={s:.2f}"
    src = init if init is not None else D
    if spatial:
        if init is None and s > 0: m, lam = select_and_fit(src, lambda l: SpecOpImplicitCons(l, relax=0.5))
        else: m, lam = select_and_fit(src, lambda l: SpecOpImplicit(l, relax=0.5))
    else:
        if init is None and s > 0 and len(tr) <= 1000:
            from shoot import fit_shoot_select
            m = fit_shoot_select(tr, D); lam = "OE " + m.info
        elif init is None and s > 0:
            from pool import pool_select
            m = pool_select(tr, D); lam = "POOL " + m.info
        else: m, lam = select_and_fit(src, lambda l: ImplicitPoly(l))
    return m.rollout(src[-1], n_test), f"s={s:.2f} sel={lam}"
