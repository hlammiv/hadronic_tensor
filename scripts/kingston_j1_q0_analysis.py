"""Zero-momentum vacuum J1J1 from a kingston-j1vac* run (or rehearsal) and its vector-mass fit.

Calibration: own-insertion mirrors (cards with j1_own_mirror), one kappa per XY setting
from the insertion bond of the j1p1 mirror, applied to every bond.  The q = 0 sum runs
over |b - c| <= WIN bonds (env WIN, default 3: the exact correlator carries < 0.5% of
|C| beyond 3 bonds for t <= 3 at N_s = 6, 20, 50).  Then G(t) is fitted to
A exp(-gamma t) cos(omega t + phi), with omega compared with the exact grid's fit.

usage: PYTHONPATH=. python scripts/kingston_j1_q0_analysis.py CARD NS BITS.npz [BITS2.npz ...]"""
import sys, glob, numpy as np
from htq_hw.analyze import load_job_bits, IdealGrid, FAMILY_COEFF, pub_name
from htq_hw import circuits as Cc
from htq_hw.model import Lattice
cname, ns = sys.argv[1], int(sys.argv[2])
card = Cc.load_card(cname); eta = card.get("eta", 1.3); c = card["center"]
lat = Lattice(ns)
import os
W = int(os.environ.get("WIN", 3))          # light-cone window |b - c| <= W for the q = 0 sum
win = np.array([min(abs(b - c), ns - abs(b - c)) <= W for b in range(ns)])
jobs = [load_job_bits(p, lat, eta=eta, card=cname) for p in sys.argv[3:]]
g = {f: IdealGrid(f"htq_hw/cards/{cname}/ideal_{f}.npz") for f in ("j1p1", "j1p2")}
ts = sorted({float(n.split("_t")[1].split("_")[0]) for j in jobs for n in j.bits if "_t" in n and "j1p1_t" in n})
rows = []
print(" t     G0 raw         G0 cal          G0 exact   kappa(XYA,XYB)   rms|C-Ci| cal")
for t in ts:
    if t == 0: continue
    C = np.zeros(ns); V = np.zeros(ns); Craw = np.zeros(ns); kaps = []
    for S_ in ("XYA", "XYB"):
        for job in jobs:
            mn = pub_name("j1p1", t, True, S_, "X", 0.5)
            if not job.has(mn): continue
            m = job.est(mn, S_)
            term_c = int(m["term"][c]); anchor = g["j1p1"].sx_ideal0("J1", term_c)[c]
            k = m["xT"][c] / anchor; ke = m["xT_err"][c] / abs(anchor)
            kaps.append(k)
            for f in ("j1p1", "j1p2"):
                p = job.est(pub_name(f, t, False, S_, "X", 0.5), S_)
                sign = np.where(p["term"] == 1, 1.0, -1.0)
                coeff = FAMILY_COEFF[f] * eta * eta / 4 * sign
                Craw += coeff * p["xT"]; C += coeff * p["xT"] / k
                V += coeff**2 * (p["xT_err"]**2 + (p["xT"] * ke / k)**2) / k**2
    Ci = sum(FAMILY_COEFF[f] * eta * eta / 4 * (g[f].vec("XT1", t) - g[f].vec("XT2", t)) for f in g)
    rows.append((t, C[win].sum(), np.sqrt(V[win].sum()), Ci[win].sum()))
    print(f"{t:4.1f}  {Craw[win].sum():+.4f}      {C[win].sum():+.4f}({np.sqrt(V[win].sum()):.4f})   {Ci[win].sum():+.4f} (all {Ci.sum():+.4f})   "
          f"{', '.join(f'{k:.2f}' for k in kaps)}     {np.sqrt(np.mean((C-Ci)**2)):.4f}")

from scipy.optimize import curve_fit
t, y, e, ex = (np.array(c) for c in zip(*rows))
f = lambda t, A, w, ph, g: A * np.exp(-g * t) * np.cos(w * t + ph)
fits = {}
for lab, yy, ee in (("exact", ex, None), ("measured", y, e)):
    best = None
    for w0 in (2.3, 2.7, 3.1):
        try:
            p, c = curve_fit(f, t, yy, p0=[.3, w0, 0, .1], sigma=ee, absolute_sigma=ee is not None, maxfev=20000)
        except RuntimeError:
            continue
        r = np.sum(((f(t, *p) - yy) / (ee if ee is not None else 1)) ** 2)
        if best is None or r < best[2]:
            best = (p, c, r)
    fits[lab] = best
p, c, r = fits["measured"]; dof = len(t) - 4
print(f"damped-cosine fit (window {W}): omega {abs(p[1]):.3f} +- {np.sqrt(c[1, 1] * max(1, r / dof)):.3f} "
      f"(exact {abs(fits['exact'][0][1]):.3f}), A {abs(p[0]):.3f} (exact {abs(fits['exact'][0][0]):.3f}), "
      f"gamma {p[3]:.3f} +- {np.sqrt(c[3, 3]):.3f}, chi2/dof {r / dof:.2f}")
