"""Round-2 fix pass: threshold expansion of p tan(delta) at the production
couplings (REVIEW_ROUND2 RW-1, RW-2, RW-3; verifier items on a = 1.005(13)).

In one dimension the even-channel combination that is analytic in p^2 at
threshold is p tan(delta) (convention delta(0) = pi/2 modulo pi): it is the
counterpart of p cot(delta) in three dimensions.  Its reciprocal
cot(delta)/p has a pole where delta = 0, so the series
cot(delta) = a p + c p^3 cannot converge beyond the zero of delta, while
p tan(delta) is finite and smooth there.

Reads the 16 re-inverted elastic levels of scripts/round2_ere.py
(data/round2_ere.npz, key prod_ref: ns, E2, p, n, delta) and the refined
one-meson dispersion points stored in the same file.  Does

  1. polynomial fits of G = p tan(delta) in q = p^2 for degree 1-4 on the
     windows p < 0.8, 1.2, 1.6, 2.0, 2.7: a = 1/G(0), rms residual;
  2. the adopted scattering length: cubic on p < 1.6 (all levels below
     the zero of delta); uncertainty = largest deviation over degree 2-4
     and windows p < 0.8, 1.2, 1.6, enlarged to cover the linear fit on
     p < 0.8;
  3. the reciprocal two-term series cot(delta) = a p + c p^3 on the 3, 4,
     5 lowest levels, for comparison;
  4. the fit through the zero of delta (cubic, p < 2.0) and its residual;
  5. continuation of the fits to the M*_+ pole, p^2 = -kappa^2, against
     the required kappa tanh(kappa N_x / 2) -> kappa.

  PYTHONPATH=. python scripts/round2_ptan.py
Writes data/round2_ptan.json.  Reads only.
"""
import json

import numpy as np
from scipy.optimize import brentq

d = np.load("data/round2_ere.npz")
rows = d["prod_ref"]                      # ns, E2, p, n, delta
o = np.argsort(rows[:, 2])
rows = rows[o]
P, D = rows[:, 2], rows[:, 4]
G = P * np.tan(D)
Q = P ** 2

# refined dispersion: cosine series in k/2 through the unfolded one-meson
# energies (same construction as scripts/round2_ere.py)
NCOS = 12
kk, ee = d["prod_disp_k"], d["prod_disp_E"]
A = np.cos(np.outer(kk / 2, np.arange(NCOS)))
cc, *_ = np.linalg.lstsq(A, ee, rcond=None)
disp_res = float(np.max(np.abs(A @ cc - ee)))


def E_im(kappa):
    """E at imaginary momentum k = i kappa (cos -> cosh)."""
    return float(np.cosh(kappa / 2 * np.arange(NCOS)) @ cc)


mst = json.load(open("data/round2_mstar.json"))
MSTAR_PLUS = float(mst["fv"]["plus"]["E_inf"])
kappa = brentq(lambda k: 2 * E_im(k) - MSTAR_PLUS, 0.5, 3.0)

out = dict(
    source="data/round2_ere.npz (prod_ref), data/round2_mstar.json (M*_+)",
    n_levels=int(len(P)), p=[float(x) for x in P],
    delta=[float(x) for x in D], G=[float(x) for x in G],
    dispersion_max_residual=disp_res, Mstar_plus=MSTAR_PLUS,
    kappa=float(kappa))

print(f"{len(P)} levels, p = {P.min():.4f} .. {P.max():.4f}; "
      f"kappa(M*_+) = {kappa:.5f}")
print(" p_max deg  n   a          rms(G)     G(-kappa^2)")
fits = {}
for pmax in (0.8, 1.2, 1.6, 2.0, 2.7):
    m = P < pmax
    n = int(m.sum())
    for deg in (1, 2, 3, 4):
        if n < deg + 2:
            continue
        cf = np.polyfit(Q[m], G[m], deg)
        res = np.polyval(cf, Q[m]) - G[m]
        rms = float(np.sqrt(np.mean(res ** 2)))
        a = float(1 / np.polyval(cf, 0.0))
        gp = float(np.polyval(cf, -kappa ** 2))
        dgp = float(np.polyval(np.polyder(cf), -kappa ** 2))
        fits[f"pmax{pmax}_deg{deg}"] = dict(
            p_max=pmax, deg=deg, n=n, a=a, rms=rms, G_at_pole=gp,
            dG_dq_at_pole=dgp, coef=[float(x) for x in cf])
        print(f"  {pmax:.1f}  {deg}   {n:2d}  {a:.5f}   {rms:.2e}   {gp:.4f}")
out["fits"] = fits

# ---- adopted scattering length
central = fits["pmax1.6_deg3"]["a"]
core = [fits[f"pmax{w}_deg{g}"]["a"] for w in (0.8, 1.2, 1.6)
        for g in (2, 3, 4) if f"pmax{w}_deg{g}" in fits]
lin08 = fits["pmax0.8_deg1"]["a"]
dev_core = max(abs(x - central) for x in core)
dev_all = max(dev_core, abs(lin08 - central))
out["adopted"] = dict(
    a=central, definition="cubic in p^2 of p tan(delta), levels with "
    "p < 1.6 (the ten levels below the zero of delta)",
    range_deg2to4_windows_0p8_1p2_1p6=[min(core), max(core)],
    linear_p_lt_0p8=lin08, max_dev_core=dev_core, max_dev_incl_linear=dev_all,
    n_below_zero=int((D > 0).sum()), p_max_below_zero=float(P[D > 0].max()))
print(f"adopted a = {central:.5f}; degree 2-4, windows 0.8/1.2/1.6: "
      f"{min(core):.5f} .. {max(core):.5f}; linear p<0.8: {lin08:.5f}; "
      f"max deviation {dev_all:.5f}")
wide = [fits[f"pmax2.0_deg{g}"]["a"] for g in (2, 3, 4)]
out["across_zero_windows"] = dict(a_deg2to4_pmax2p0=wide)
print(f"windows across the zero (p < 2.0), degree 2-4: {np.round(wide, 5)}")

# ---- reciprocal series, for the record
rec = {}
y = 1 / np.tan(D)
for n in (3, 4, 5, 6):
    X = np.vstack([P[:n], P[:n] ** 3]).T
    cf, *_ = np.linalg.lstsq(X, y[:n], rcond=None)
    rms = float(np.sqrt(np.mean((X @ cf - y[:n]) ** 2)))
    rec[str(n)] = dict(n=n, p_max=float(P[n - 1]), a=float(cf[0]),
                       c=float(cf[1]), rms_cot=rms)
    print(f"cot series, {n} lowest (p <= {P[n-1]:.3f}): a = {cf[0]:.4f}, "
          f"rms {rms:.1e}")
out["cot_two_term_series"] = rec

# ---- through the zero of delta
f = fits["pmax2.0_deg3"]
cf = np.array(f["coef"])
roots = np.roots(cf)
q0 = [float(r.real) for r in roots if abs(r.imag) < 1e-9 and 0 < r.real < 4]
out["zero_of_G"] = dict(
    fit="pmax2.0_deg3", n=f["n"], rms=f["rms"],
    n_levels_above_zero=int(((P < 2.0) & (D < 0)).sum()),
    p0=[float(np.sqrt(q)) for q in q0])
print(f"cubic on p < 2.0: {f['n']} levels "
      f"({out['zero_of_G']['n_levels_above_zero']} above the zero), "
      f"rms {f['rms']:.1e}, zero of G at p = "
      f"{[round(float(np.sqrt(q)), 4) for q in q0]}")
# does delta reach -pi/2 (a pole of G) on the levels?
out["delta_range"] = [float(D.min()), float(D.max())]

# ---- continuation to the M*_+ pole
good = {k: v for k, v in fits.items() if v["rms"] < 1e-4 and v["deg"] >= 2
        and v["p_max"] <= 2.0}
gp = [v["G_at_pole"] for v in good.values()]
out["pole_continuation"] = dict(
    required=float(kappa), note="fits with degree >= 2, p_max <= 2.0 and "
    "rms < 1e-4", fits={k: v["G_at_pole"] for k, v in good.items()},
    range=[min(gp), max(gp)],
    cubics={k: v["G_at_pole"] for k, v in good.items() if v["deg"] == 3},
    quartics={k: v["G_at_pole"] for k, v in good.items() if v["deg"] == 4},
    all_range=[min(v["G_at_pole"] for v in fits.values()),
               max(v["G_at_pole"] for v in fits.values())])
print(f"continuation to p^2 = -kappa^2 (required {kappa:.4f}): fits with "
      f"rms < 1e-4: {min(gp):.3f} .. {max(gp):.3f}")
for k, v in good.items():
    print(f"    {k}: {v['G_at_pole']:.4f} (rms {v['rms']:.1e})")

json.dump(out, open("data/round2_ptan.json", "w"), indent=1)
print("wrote data/round2_ptan.json")
