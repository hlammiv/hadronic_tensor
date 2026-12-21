"""How well do model-free routes to the windowed vacuum W00 work with the hardware time range?
Ideal circuit at N_s = 50 (exact grids): reference = windowed transform (eq:ft-reg, sigma_t = 1) of
the ideal C00 on t = 0 .. 6 (window 1.5e-8 at t = 6).  Routes, all with data only where the hardware
has them:
  ward-divide : W00 = (qhat / q0)^2 W11,  W11 = direct transform of C11 on t = 0 .. 3
  integrate   : C00(t) = C00(0) - qhat^2 int_0^t (t - u) C11(u) du, C11 a cubic spline through
                t = 0 .. 3 (step 0.5), then the windowed transform on t = 0 .. 3
  direct-J0   : windowed transform of C00 at the J0J0 run's times t = 0, 0.5, 1, 2 only
                (trapezoid on that non-uniform grid, nothing beyond t = 2)
  pole        : joint damped-cosine form fitted to C11 (t = 0 .. 3) and C00 (t = 0, .5, 1, 2)
Printed: max |route - ref| / max ref over q0 in [1, 4.5], and the peak shift, per momentum.
usage: PYTHONPATH=. python scripts/vac_w00_methods_check.py
"""
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline

sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_vac_joint_tensor as K  # noqa: E402
from htq_hw.analyze import FAMILY_COEFF, IdealGrid, rebuild_C  # noqa: E402
from htq_hw import circuits as Cc  # noqa: E402

NS = 50
DX, SIG = 0.5, 1.0
Q0 = np.linspace(1.0, 4.5, 141)
g0 = IdealGrid("htq_hw/cards/kgv_vac_ns50_x24/ideal_j0.npz")
t0 = np.array([t for t in g0.times if t <= 6.0 + 1e-9])
C00 = np.array([rebuild_C(-0.5 * g0.s_ideal("X", t, "J0"), g0.b_plain(t), g0.id_a, g0.id_b(), g0.A0) for t in t0])
c0 = Cc.load_card("kgv_vac_ns50_x24")["center"]
d0 = np.array([((x - c0 + NS // 2) % NS) - NS // 2 for x in range(NS)])
card = Cc.load_card("kgv_j1_ns50_x25")
eta, c1 = card["couplings"]["eta"], card["center"]
g = {f: IdealGrid(f"htq_hw/cards/kgv_j1_ns50_x25/ideal_{f}.npz") for f in ("j1p1", "j1p2")}
t1 = np.arange(0, 3.01, 0.5)
C11 = np.array([sum(FAMILY_COEFF[f] * eta * eta / 4 * (g[f].vec("XT1", t) - g[f].vec("XT2", t)) for f in g) for t in t1])
d1 = np.array([((b - c1 + NS // 2) % NS) - NS // 2 for b in range(NS)])
win1 = np.abs(d1) <= 3


def wt(ts, ys):
    """2 Dx sum over +-t of window * cos(q0 t) * y, trapezoid weights on the given t >= 0 grid."""
    ts, ys = np.asarray(ts), np.asarray(ys)
    w = np.zeros_like(ts)
    w[1:] += np.diff(ts) / 2
    w[:-1] += np.diff(ts) / 2
    w *= 2                                       # trapezoid on [-T, T] = 2 x on [0, T] (Re C even in t)
    return 2 * DX * (np.cos(np.outer(Q0, ts)) * (w * np.exp(-ts ** 2 / (2 * SIG ** 2)) * ys)).sum(1)


print(f"N_s = {NS}, ideal circuit; error = max|route - ref| / max(ref) on q0 in [{Q0[0]}, {Q0[-1]}]; "
      "dpk = peak shift")
print(f"{'q1':>6} | {'ward-divide':>16} | {'integrate':>16} | {'direct-J0':>16} | {'pole (joint)':>16}")
for m in (2, 5, 10, 15, 20, 25):
    q = 2 * np.pi * m / NS
    qh = 2 * np.sin(q / 2)
    y00 = C00 @ np.cos(q * d0)
    y11 = C11 @ (np.cos(q * d1) * win1)
    ref = wt(t0, y00)
    r_div = qh ** 2 / Q0 ** 2 * wt(t1, y11)
    sp = CubicSpline(t1, y11)
    tf = np.linspace(0, 3, 601)
    inner = np.array([np.trapezoid((t - tf[tf <= t]) * sp(tf[tf <= t]), tf[tf <= t]) if t > 0 else 0.0 for t in t1])
    r_int = wt(t1, y00[0] - qh ** 2 * inner)
    tj = np.array([0.0, 0.5, 1.0, 2.0])
    r_j0 = wt(tj, np.interp(tj, t0, y00))
    p, _ = K.jfit(y11[1:], np.full(6, 0.01), t1[1:], np.interp(tj, t0, y00), np.full(4, 0.01), qh)
    at = np.abs(K.T.TALL)
    r_pole = K.T.transform(K.model(p, at, (qh / p[1]) ** 2))
    row = []
    for r in (r_div, r_int, r_j0, r_pole):
        row.append(f"{np.max(np.abs(r - ref)) / ref.max() * 100:5.1f}% dpk {Q0[np.argmax(r)] - Q0[np.argmax(ref)]:+.2f}")
    print(f"{2 * q:6.3f} | " + " | ".join(row))
