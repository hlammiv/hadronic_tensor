"""Round-2 review items RW-5 / RW-6: refit the CGK-A P = 0 phase shift with
standard amplitude parametrizations, replacing the Breit-Wigner on a
linear-in-E background for delta.

Couplings (m0, g2, eta) = (0.1, 0.4, 1.0), the eps = 0.2, m = 0.1 point of
Chai et al.  Levels: the 16 parity-even P = 0 two-meson levels at N_x = 7-12
(N_s = 14-24) cached in data/factorization_cgkA.npz, exactly the set
scripts/factorization.py fits.

1D conventions.  Even channel, S = exp(2 i delta), quantization condition
p N_x + 2 delta = 2 pi n.  Two-body phase space in one dimension is ~ 1/p,
so the object that is smooth (meromorphic in s) through threshold is
    Ktilde(s) = p tan(delta),         i.e.  cot(delta) = p / Ktilde(s),
and the 1D effective-range expansion is cot(delta)/p = a + b p^2 + ...
(delta(0) = pi/2 is built in).  S = (cot delta + i)/(cot delta - i), so
resonance poles solve cot delta(p) = i at Im p < 0 and bound states at
p = i kappa.

Parametrizations (cot delta = N/D):
  K1s / K2s / K3s   p tan d = g/(m^2 - s) + c0 [+ c1 x [+ c2 x^2]],
                    x = s - 4M^2                 (K-matrix pole + background)
  K1sr/ K2sr/ K3sr  same with the relativistic 1+1D phase space 1/(p E):
                    p E tan d = g/(m^2 - s) + ...
  K1p / K2p / K3p   p tan d = g/(q0 - q) + c0 [+ c1 q [+ c2 q^2]], q = p^2
                    (effective-range polynomial for p tan d, plus a pole)
  ERE2/ ERE3/ ERE4  cot d / p = a + b q + c q^2 [+ d q^3 [+ e q^4]]
                    (effective-range expansion; resonance = its zero)
  EREpole           cot d / p = a + b q + R/(q - q0)
  BWlin             delta = a + b (E - 2M) + pi/2 + arctan[2 (E - E_R)/Gamma]
                    (the form in the manuscript; kept for reference only)

Dispersion.  scripts/factorization.py converts E -> p with a clamped cubic
spline through the six N_s = 20 band momenta.  Against the single-meson
levels of the other volumes that spline is off by up to 1e-3 in E for
k < 1.8, which moves delta by up to 0.019 rad at N_x = 9-12.  Here the
dispersion is E(k)^2 = sum_j c_j cos(j k / 2), j <= 6, fitted to the 20
band-1 levels (16 distinct momenta) of N_s = 14, 16, 18, 20 (the fine-zone
cosine series of scripts/coupling_scan.py); it is analytic, so the pole
search can use it at complex p.  Results with the cached (spline) p, delta are reported as
"dispersion A" for comparison.

  PYTHONPATH=. .venv/bin/python scripts/round2_resonance.py

Writes data/round2_resonance.json, data/round2_resonance.npz and
data/round2_resonance.pdf (the two-panel figure; bottom panel reproduced
from the same caches as scripts/factorization.py).  Reads only; no
pre-existing file is modified.
"""

import json
import os
import sys
import warnings

import numpy as np
from scipy.optimize import brentq, curve_fit, least_squares, root

warnings.filterwarnings("ignore")

RMS_ACCEPT = 0.003          # rad; the accepted forms reach 0.0004-0.0016,
                            # the rejected ones 0.011-0.015
PRIMARY = "K2s"

c = np.load("data/factorization_cgkA.npz")
Es, nss, nidx = c["E"], c["ns"].astype(int), c["nidx"].astype(int)
pA, F2 = c["p"], c["F2"]
dA = c["dl"] % np.pi
L = nss // 2
fold = lambda x: (x + np.pi / 2) % np.pi - np.pi / 2

# ------------------------------------------------------------ dispersion B
band = []
for ns in (14, 16, 18, 20):
    d = np.load(f"data/deep_levels_cgkinA_ns{ns}.npz")
    g, ph = d["gaps"], d["phases"]
    for kk in np.unique(np.round(np.abs(ph), 6)):
        m = np.isclose(np.abs(ph), kk, atol=1e-5) & (g > 0.1) & (g < 1.5)
        if m.any():
            band.append((kk, g[m].min(), ns))
band = np.array(band)


def make_dispersion(J):
    A = np.cos(np.outer(band[:, 0], np.arange(J + 1)) / 2)
    cc, *_ = np.linalg.lstsq(A, band[:, 1] ** 2, rcond=None)
    resid = np.sqrt(A @ cc) - band[:, 1]

    def E1(k):
        k = np.asarray(k)
        return np.sqrt(np.tensordot(
            np.cos(np.multiply.outer(k, np.arange(J + 1)) / 2), cc, axes=1))
    return E1, resid


E1, dres = make_dispersion(6)
M = float(E1(0.0))
STH = 4 * M * M
E2 = lambda p: 2 * E1(p)
print(f"dispersion B: {len(band)} band levels at "
      f"{len(np.unique(np.round(band[:, 0], 5)))} distinct momenta, J = 6, "
      f"residual rms "
      f"{np.sqrt(np.mean(dres**2)):.1e}, max {np.abs(dres).max():.1e}; "
      f"M = {M:.6f}, 2M = {2*M:.6f}")
for J in (5, 7):
    EJ, rJ = make_dispersion(J)
    print(f"  J = {J}: rms {np.sqrt(np.mean(rJ**2)):.1e}; "
          f"2E(1.43-0.2i) = {complex(2*EJ(1.43-0.2j)):.6f} "
          f"(J = 6: {complex(E2(1.43-0.2j)):.6f})")
pB = np.array([brentq(lambda q: float(E2(q)) - e, 1e-9, np.pi) for e in Es])
dB = fold((2 * np.pi * nidx - pB * L) / 2) % np.pi
print("\nlevels (all cached; fits use N_s >= 14):")
print(" N_s n   E         p_A      p_B      delta_A  delta_B  B-A")
for i in np.argsort(Es):
    print(f" {nss[i]:3d} {nidx[i]}  {Es[i]:.6f}  {pA[i]:.5f}  {pB[i]:.5f}  "
          f"{dA[i]:.4f}   {dB[i]:.4f}  {fold(dB[i]-dA[i]):+.4f}")


# ------------------------------------------------------- parametrizations
def K1s(p, t):
    s = E2(p) ** 2
    return p * (t[0] - s), t[1] + t[2] * (t[0] - s)


def K2s(p, t):
    s = E2(p) ** 2
    return p * (t[0] - s), t[1] + (t[2] + t[3] * (s - STH)) * (t[0] - s)


def K3s(p, t):
    s = E2(p) ** 2
    x = s - STH
    return p * (t[0] - s), t[1] + (t[2] + t[3] * x + t[4] * x * x) * (t[0] - s)


def K1sr(p, t):
    s = E2(p) ** 2
    return p * E2(p) * (t[0] - s), t[1] + t[2] * (t[0] - s)


def K2sr(p, t):
    s = E2(p) ** 2
    return (p * E2(p) * (t[0] - s),
            t[1] + (t[2] + t[3] * (s - STH)) * (t[0] - s))


def K3sr(p, t):
    s = E2(p) ** 2
    x = s - STH
    return (p * E2(p) * (t[0] - s),
            t[1] + (t[2] + t[3] * x + t[4] * x * x) * (t[0] - s))


def K1p(p, t):
    q = p * p
    return p * (t[0] - q), t[1] + t[2] * (t[0] - q)


def K2p(p, t):
    q = p * p
    return p * (t[0] - q), t[1] + (t[2] + t[3] * q) * (t[0] - q)


def K3p(p, t):
    q = p * p
    return p * (t[0] - q), t[1] + (t[2] + t[3] * q + t[4] * q * q) * (t[0] - q)


def ERE2(p, t):
    q = p * p
    return p * (t[0] + t[1] * q + t[2] * q * q), 1.0 + 0 * p


def ERE3(p, t):
    q = p * p
    return p * (t[0] + t[1] * q + t[2] * q * q + t[3] * q ** 3), 1.0 + 0 * p


def ERE4(p, t):
    q = p * p
    return (p * (t[0] + t[1] * q + t[2] * q * q + t[3] * q ** 3
                 + t[4] * q ** 4), 1.0 + 0 * p)


def EREpole(p, t):
    q = p * p
    return p * ((t[0] + t[1] * q) * (q - t[3]) + t[2]), (q - t[3])


MODELS = {
    "K1s": (K1s, [4.5, 1.0, 1.0]),
    "K2s": (K2s, [4.5, 1.0, 1.0, 0.0]),
    "K3s": (K3s, [4.52, 1.44, 0.18, -0.23, 0.0]),
    "K1sr": (K1sr, [4.5, 2.0, 2.0]),
    "K2sr": (K2sr, [4.5, 2.0, 2.0, 0.0]),
    "K3sr": (K3sr, [4.52, 3.1, -0.07, -0.42, 0.0]),
    "K1p": (K1p, [2.0, 1.0, 1.0]),
    "K2p": (K2p, [2.0, 1.0, 1.0, 0.0]),
    "K3p": (K3p, [2.04, 2.04, 0.09, -0.19, 0.0]),
    "ERE2": (ERE2, [0.84, 0.0, -0.1]),
    "ERE3": (ERE3, [0.84, 0.0, -0.1, 0.0]),
    "ERE4": (ERE4, [0.91, -0.22, -0.2, 0.04, 0.0]),
    "EREpole": (EREpole, [0.97, -0.47, 0.01, 0.6]),
}
DESC = {
    "K1s": "p tan d = g/(m^2-s) + c0",
    "K2s": "p tan d = g/(m^2-s) + c0 + c1 (s-4M^2)",
    "K3s": "p tan d = g/(m^2-s) + c0 + c1 x + c2 x^2, x = s-4M^2",
    "K1sr": "p E tan d = g/(m^2-s) + c0",
    "K2sr": "p E tan d = g/(m^2-s) + c0 + c1 (s-4M^2)",
    "K3sr": "p E tan d = g/(m^2-s) + c0 + c1 x + c2 x^2",
    "K1p": "p tan d = g/(q0-p^2) + c0",
    "K2p": "p tan d = g/(q0-p^2) + c0 + c1 p^2",
    "K3p": "p tan d = g/(q0-p^2) + c0 + c1 p^2 + c2 p^4",
    "ERE2": "cot d / p = a + b p^2 + c p^4",
    "ERE3": "cot d / p = a + b p^2 + c p^4 + d p^6",
    "ERE4": "cot d / p = a + b p^2 + c p^4 + d p^6 + e p^8",
    "EREpole": "cot d / p = a + b p^2 + R/(p^2-q0)",
}


def dmod(f, t, p):
    N, D = f(p, t)
    return np.arctan2(D, N) % np.pi


def fit_delta(f, t0, p, d):
    best = None
    for sc in (1.0, 0.5, 2.0, -1.0):
        x0 = np.array(t0, float)
        x0[1:] *= sc
        try:
            r = least_squares(lambda t: fold(dmod(f, t, p) - d), x0,
                              xtol=1e-14, ftol=1e-14, gtol=1e-14,
                              max_nfev=20000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best


def level_energies(f, t, p, Lv, nv):
    """Solve p L + 2 delta_model(p) = 2 pi n next to each level."""
    out = []
    for p0, l, n in zip(p, Lv, nv):
        h = lambda q: fold(dmod(f, t, q) - (2 * np.pi * n - q * l) / 2)
        lo, hi = max(p0 - 0.12, 1e-4), p0 + 0.12
        try:
            out.append(float(E2(brentq(h, lo, hi))))
        except ValueError:
            out.append(np.nan)
    return np.array(out)


def fit_energy(f, t0, p, Lv, nv, Ev):
    def res(t):
        e = level_energies(f, t, p, Lv, nv)
        return np.where(np.isfinite(e), e - Ev, 1.0)
    return least_squares(res, t0, xtol=1e-13, ftol=1e-13, gtol=1e-13,
                         max_nfev=4000)


def crossing(f, t, lo=0.95, hi=1.64):
    """Energy where delta = pi/2 inside the window, and d delta/dE there."""
    g = lambda p: dmod(f, t, p) - np.pi / 2
    pp = np.linspace(lo, hi, 600)
    gg = g(pp)
    for j in np.flatnonzero(np.sign(gg[:-1]) * np.sign(gg[1:]) < 0):
        if abs(gg[j]) > 1:
            continue
        pR = brentq(g, pp[j], pp[j + 1])
        h = 1e-4
        sl = ((dmod(f, t, pR + h) - dmod(f, t, pR - h))
              / (float(E2(pR + h)) - float(E2(pR - h))))
        return float(E2(pR)), float(sl)
    return np.nan, np.nan


def find_poles(f, t, sheet=-1):
    """Roots of cot delta = i.  sheet = -1: Im p < 0 (resonances);
    sheet = +1: Im p > 0, Re p > 0 (physical sheet, should be empty)."""
    def F(x):
        N, D = f(x[0] + 1j * x[1], t)
        z = N - 1j * D
        return [z.real, z.imag]
    poles = []
    for re0 in (0.6, 1.0, 1.2, 1.4, 1.6, 2.0):
        for im0 in (0.05, 0.1, 0.3, 0.5, 0.8):
            s = root(F, [re0, sheet * im0], tol=1e-13)
            if not s.success or s.x[0] < 0.02 or sheet * s.x[1] < 1e-6:
                continue
            if abs(s.x[0]) > 2.6 or abs(s.x[1]) > 1.2:
                continue
            Ep = complex(E2(s.x[0] + 1j * s.x[1]))
            if not any(abs(Ep - q) < 1e-6 for q in poles):
                poles.append(Ep)
    return poles


def bound_states(f, t):
    G = lambda k: (complex(f(1j * k, t)[0]) - 1j * complex(f(1j * k, t)[1])) / 1j
    ks = np.linspace(0.02, 1.6, 800)
    v = np.array([G(k).real for k in ks])
    out = []
    for j in np.flatnonzero(np.sign(v[:-1]) * np.sign(v[1:]) < 0):
        kb = brentq(lambda k: G(k).real, ks[j], ks[j + 1])
        out.append(float(E2(1j * kb).real))
    return out


def resonance_pole(poles, ER):
    """The Im p < 0 pole nearest the delta = pi/2 crossing, with a
    non-negligible width (drops spurious zero-width artefacts)."""
    cand = [q for q in poles if -q.imag > 0.02]
    if not cand:
        return complex(np.nan, np.nan)
    return min(cand, key=lambda q: abs(q.real - ER))


def analyse(name, p, d, sel, objective="delta", quiet=False):
    f, t0 = MODELS[name]
    r = fit_delta(f, t0, p[sel], d[sel])
    t = r.x
    if objective == "energy":
        r2 = fit_energy(f, t, p[sel], L[sel], nidx[sel], Es[sel])
        t = r2.x
    res = fold(dmod(f, t, p[sel]) - d[sel])
    eres = level_energies(f, t, p[sel], L[sel], nidx[sel]) - Es[sel]
    n, k = int(sel.sum()), len(t0)
    rms = float(np.sqrt(np.mean(res ** 2)))
    aicc = n * np.log(np.mean(res ** 2)) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
    ER, sl = crossing(f, t)
    pol = find_poles(f, t, -1)
    rp = resonance_pole(pol, ER)
    out = dict(model=name, form=DESC[name], npar=k, nlev=n, theta=t.tolist(),
               rms_delta=rms, max_delta=float(np.abs(res).max()),
               rms_E=float(np.sqrt(np.nanmean(eres ** 2))), aicc=float(aicc),
               E_cross=ER, slope=sl, Gamma_K=2 / sl,
               pole_re=rp.real, pole_im=rp.imag, Gamma_pole=-2 * rp.imag,
               other_poles=[[q.real, q.imag] for q in pol if q != rp],
               physical_sheet=[[q.real, q.imag] for q in find_poles(f, t, +1)],
               bound=bound_states(f, t))
    if not quiet:
        print(f"{name:8s} k={k} rms={rms:.4f} max={out['max_delta']:.4f} "
              f"rms_E={out['rms_E']:.5f} AICc={aicc:7.1f} | "
              f"d=pi/2 at {ER:.4f}, slope {sl:+.3f}, 2/slope {2/sl:.4f} | "
              f"pole {rp.real:.4f} {rp.imag:+.4f}i")
    return out


def bw_reference(Ev, dv, tag):
    o = np.argsort(Ev)
    Eo, do = Ev[o], dv[o]

    def dm(E, a, b, er, gam):
        return a + b * (E - 2 * M) + np.pi / 2 + np.arctan(2 * (E - er) / gam)
    pf, cov = curve_fit(dm, Eo, do, p0=[0.0, 0.5, 2.128, 0.277])
    err = np.sqrt(np.diag(cov))
    rms = np.sqrt(np.mean((do - dm(Eo, *pf)) ** 2))
    ex = brentq(lambda e: dm(e, *pf) - np.pi / 2, 2.0, 2.25)
    print(f"BWlin [{tag}] N={len(Eo)}: E_R={pf[2]:.4f}({err[2]:.4f}) "
          f"Gamma={pf[3]:.4f}({err[3]:.4f}) a={pf[0]:+.3f} b={pf[1]:+.3f} "
          f"rms={rms:.4f}; fitted delta = pi/2 at E = {ex:.4f}")
    return dict(E_R=pf[2], dE_R=err[2], Gamma=pf[3], dGamma=err[3],
                a=pf[0], b=pf[1], rms=rms, E_cross=ex, nlev=len(Eo))


sel = nss >= 14
out = {"couplings": dict(m0=0.1, g2=0.4, eta=1.0), "M": M, "primary": PRIMARY,
       "rms_accept": RMS_ACCEPT}

print("\n=== reference: the manuscript's BW + linear-in-E background ===")
out["BWlin_A_ns14"] = bw_reference(Es[sel], dA[sel], "dispersion A, N_s>=14")
_m = (nss >= 12) & (nss <= 22)
out["BWlin_A_ns12to22"] = bw_reference(Es[_m], dA[_m],
                                       "dispersion A, N_s=12..22")
out["BWlin_B_ns14"] = bw_reference(Es[sel], dB[sel], "dispersion B, N_s>=14")

print("\n=== dispersion B, N_s >= 14 (16 levels), delta objective ===")
base = {n: analyse(n, pB, dB, sel) for n in MODELS}
out["fits_B"] = base
acc = [n for n in MODELS if base[n]["rms_delta"] < RMS_ACCEPT]
print(f"\nacceptance: rms(delta) < {RMS_ACCEPT} rad  ->  {acc}")
print("rejected:", {n: round(base[n]['rms_delta'], 4)
                    for n in MODELS if n not in acc})
for n in MODELS:
    b = base[n]
    print(f"  {n:8s} bound-state poles (E): {np.round(b['bound'], 4)}; "
          f"physical-sheet complex poles: "
          f"{[(round(a, 3), round(bb, 3)) for a, bb in b['physical_sheet']]}; "
          f"other Im p<0 poles: "
          f"{[(round(a, 3), round(bb, 3)) for a, bb in b['other_poles']]}")

print("\n=== dispersion A (cached p, delta), N_s >= 14 ===")
print("(rms_E is not meaningful here: the level solver uses dispersion B)")
out["fits_A"] = {n: analyse(n, pA, dA, sel) for n in MODELS}
for _n in out["fits_A"]:
    out["fits_A"][_n]["rms_E"] = None

print("\n=== volume cuts and objective, accepted forms (dispersion B) ===")
cuts = {"N_s>=12": nss >= 12, "N_s>=16": nss >= 16}
for v in (14, 16, 18, 20, 22, 24):
    cuts[f"drop N_s={v}"] = (nss >= 14) & (nss != v)
var = {}
for tag, m in cuts.items():
    var[tag] = {n: analyse(n, pB, dB, m, quiet=True) for n in acc}
    a = var[tag]
    print(f"{tag:12s} N={int(m.sum()):2d}  cross "
          f"{min(a[n]['E_cross'] for n in acc):.4f}-"
          f"{max(a[n]['E_cross'] for n in acc):.4f}  slope "
          f"{min(a[n]['slope'] for n in acc):.3f}-"
          f"{max(a[n]['slope'] for n in acc):.3f}  pole Re "
          f"{min(a[n]['pole_re'] for n in acc):.4f}-"
          f"{max(a[n]['pole_re'] for n in acc):.4f}  Gamma_pole "
          f"{min(a[n]['Gamma_pole'] for n in acc):.4f}-"
          f"{max(a[n]['Gamma_pole'] for n in acc):.4f}  max rms "
          f"{max(a[n]['rms_delta'] for n in acc):.4f}")
var["energy objective"] = {n: analyse(n, pB, dB, sel, "energy", quiet=True)
                           for n in acc}
a = var["energy objective"]
print("energy objective (minimize E_n residuals), N=16:")
for n in acc:
    print(f"   {n:6s} rms_E={a[n]['rms_E']:.5f} rms_delta={a[n]['rms_delta']:.4f}"
          f" cross {a[n]['E_cross']:.4f} slope {a[n]['slope']:.3f} "
          f"pole {a[n]['pole_re']:.4f} {a[n]['pole_im']:+.4f}i")
out["variations_B"] = var


def spread(key, pools):
    vals = np.array([x[n][key] for x in pools for n in acc])
    return float(vals.min()), float(vals.max())


print("\n=== summary (dispersion B) ===")
summ = {}
P = base[PRIMARY]
for key, lab in (("E_cross", "E(delta = pi/2)"), ("slope", "d delta/dE there"),
                 ("Gamma_K", "2/(d delta/dE)"), ("pole_re", "Re E_pole"),
                 ("Gamma_pole", "-2 Im E_pole")):
    lo1, hi1 = spread(key, [base])
    lo2, hi2 = spread(key, [base] + list(var.values()))
    c0 = P[key]
    summ[key] = dict(primary=c0, param_lo=lo1, param_hi=hi1,
                     all_lo=lo2, all_hi=hi2,
                     param_dev=max(c0 - lo1, hi1 - c0),
                     all_dev=max(c0 - lo2, hi2 - c0))
    print(f"{lab:18s}: {PRIMARY} {c0:.4f}; parametrizations [{lo1:.4f}, "
          f"{hi1:.4f}] (max dev {summ[key]['param_dev']:.4f}); with volume "
          f"cuts and energy objective [{lo2:.4f}, {hi2:.4f}] "
          f"(max dev {summ[key]['all_dev']:.4f})")
lo, hi = (min(base[n]["E_cross"] for n in MODELS),
          max(base[n]["E_cross"] for n in MODELS))
print(f"all 13 forms incl. rejected: crossing [{lo:.4f}, {hi:.4f}], slope "
      f"[{min(base[n]['slope'] for n in MODELS):.3f}, "
      f"{max(base[n]['slope'] for n in MODELS):.3f}] (all positive), pole Re "
      f"[{min(base[n]['pole_re'] for n in MODELS):.4f}, "
      f"{max(base[n]['pole_re'] for n in MODELS):.4f}], Gamma_pole "
      f"[{min(base[n]['Gamma_pole'] for n in MODELS):.4f}, "
      f"{max(base[n]['Gamma_pole'] for n in MODELS):.4f}]")
fA = out["fits_A"]
print(f"dispersion A, same accepted forms: crossing "
      f"[{min(fA[n]['E_cross'] for n in acc):.4f}, "
      f"{max(fA[n]['E_cross'] for n in acc):.4f}], pole Re "
      f"[{min(fA[n]['pole_re'] for n in acc):.4f}, "
      f"{max(fA[n]['pole_re'] for n in acc):.4f}], Gamma_pole "
      f"[{min(fA[n]['Gamma_pole'] for n in acc):.4f}, "
      f"{max(fA[n]['Gamma_pole'] for n in acc):.4f}], rms "
      f"[{min(fA[n]['rms_delta'] for n in acc):.4f}, "
      f"{max(fA[n]['rms_delta'] for n in acc):.4f}]")
out["summary"] = summ
out["accepted"] = acc

# model-independent bracket of the crossing, straight from the levels
o = np.argsort(Es[sel])
Eo, do = Es[sel][o], dB[sel][o]
j = np.flatnonzero((do[:-1] < np.pi / 2) & (do[1:] > np.pi / 2))[-1]
print(f"levels bracketing pi/2: E = {Eo[j]:.5f} (delta = {do[j]:.4f}) and "
      f"E = {Eo[j+1]:.5f} (delta = {do[j+1]:.4f})")
out["bracket"] = [float(Eo[j]), float(do[j]), float(Eo[j + 1]),
                  float(do[j + 1])]

# Wigner delay 2 d delta/dE from the primary fit (for the collision text)
f, t = MODELS[PRIMARY][0], np.array(P["theta"])
pp = np.linspace(pB[sel].min(), pB[sel].max(), 2000)
ee_, dd_ = E2(pp), dmod(f, t, pp)
sl = np.gradient(dd_, ee_)
k = int(np.argmax(sl))
print(f"primary fit: max d delta/dE = {sl[k]:.3f} at E = {ee_[k]:.4f} "
      f"(2x = {2*sl[k]:.2f}); at the crossing 2 d delta/dE = "
      f"{2*P['slope']:.2f}; at E = 2.06: "
      f"{2*float(np.interp(2.06, ee_, sl)):.2f}")
out["wigner"] = dict(max_slope=float(sl[k]), E_at_max=float(ee_[k]),
                     twice_slope_cross=2 * P["slope"],
                     twice_slope_2p06=2 * float(np.interp(2.06, ee_, sl)))

# pole stability against the order of the dispersion series
_E1_keep = E1
chk = {}
for J in (5, 7):
    E1, _ = make_dispersion(J)
    _p = np.array([brentq(lambda q: float(E2(q)) - e, 1e-9, np.pi)
                   for e in Es])
    _d = fold((2 * np.pi * nidx - _p * L) / 2) % np.pi
    chk[J] = analyse(PRIMARY, _p, _d, sel, quiet=True)
    print(f"dispersion order J = {J}: {PRIMARY} crossing "
          f"{chk[J]['E_cross']:.5f}, pole {chk[J]['pole_re']:.5f} "
          f"{chk[J]['pole_im']:+.5f}i (J = 6: {P['E_cross']:.5f}, "
          f"{P['pole_re']:.5f} {P['pole_im']:+.5f}i)")
E1 = _E1_keep
out["dispersion_order_check"] = chk

# accepted forms without the two polynomial expansions, which carry
# complex poles on the physical sheet away from the fit window
kacc = [n for n in acc if not base[n]["physical_sheet"]]
print(f"accepted forms with no physical-sheet complex pole: {kacc}")
for key in ("E_cross", "slope", "pole_re", "Gamma_pole"):
    v = [base[n][key] for n in kacc]
    print(f"   {key:10s} [{min(v):.4f}, {max(v):.4f}]")
out["accepted_causal"] = kacc

# sub-threshold continuation: bound-state pole of the K-matrix forms
# against the C-even level seen below threshold in the same O channel
_r = np.load("data/fact_raw_ns24.npz")
_m = (_r["dE"] > 0.5) & (_r["dE"] < 1.70) & (_r["res"] > 1e-6)
print(f"sub-threshold level with O residue at N_s = 24: "
      f"{np.round(_r['dE'][_m], 5)}; bound-state poles of the fits: "
      f"{ {n: np.round(base[n]['bound'], 4).tolist() for n in acc} }")
out["subthreshold_level_ns24"] = _r["dE"][_m].tolist()

# effect of the dispersion change on the Lellouch-Luscher density of the
# bottom panel (diagnostic only; the bottom panel keeps the cached F2)
h = 1e-5
dpdE = np.array([2 * h / (float(E2(q + h)) - float(E2(q - h))) for q in pB])
dddE = np.array([(dmod(f, t, q + h) - dmod(f, t, q - h))
                 / (float(E2(q + h)) - float(E2(q - h))) for q in pB])
rhoB = L * dpdE / (2 * np.pi) + dddE / np.pi
ratio = (rhoB / c["rho"])[sel]
print(f"rho(dispersion B, {PRIMARY} slope) / rho(cached), 16 levels: "
      f"mean {ratio.mean():.4f}, min {ratio.min():.4f}, max {ratio.max():.4f}")
out["rho_ratio"] = dict(mean=float(ratio.mean()), min=float(ratio.min()),
                        max=float(ratio.max()))

# real-time line shape against the smeared ED spectra (the statement that
# the line shape agrees with the spectroscopy)
_ee = np.linspace(1.72, 2.30, 300)
_cv = []
for v in (20, 22, 24):
    dr = np.load(f"data/fact_raw_ns{v}.npz")
    el = dr["dE"] > 1.70
    _cv.append(np.array([(dr["res"][el] * np.exp(-((dr["dE"][el] - e) ** 2)
               / (2 * 0.10 ** 2))).sum() / (np.sqrt(2 * np.pi) * 0.10)
               / (v // 2) for e in _ee]))
_cv = np.array(_cv).mean(0)
_q = np.load("data/quench_SE_curves.npz")
_s10 = np.interp(_ee, _q["E"], _q["S10"])
_mid = (_ee > 1.78) & (_ee < 2.24)
_rel = np.abs(_s10 / _cv - 1)[_mid]
print(f"real-time sigma_E = 0.10 curve vs smeared ED mean on [1.78, 2.24]: "
      f"max |ratio - 1| = {_rel.max():.3f}; peaks at E = "
      f"{_ee[np.argmax(_s10)]:.3f} (real time), {_ee[np.argmax(_cv)]:.3f} "
      f"(ED); largest unsmeared level density at E = "
      f"{Es[sel][np.argmax(F2[sel])]:.4f}")
out["lineshape"] = dict(max_rel_dev=float(_rel.max()),
                        peak_realtime=float(_ee[np.argmax(_s10)]),
                        peak_ED=float(_ee[np.argmax(_cv)]),
                        peak_level=float(Es[sel][np.argmax(F2[sel])]))

# dependent numbers for the collision paragraph (paper/round2_edits/
# collision.md quotes the pair-energy weight inside E_R +- Gamma/2 with the
# old E_R, Gamma).  Same construction as scripts/round2_collision.py block B:
# N_x = 20 momentum grid, Gaussian weights exp(-2 sigma_x^2 dk^2),
# sigma_x from data/wpCGKA_params_k1.26_L3.npz, clamped N_s = 20 band spline.
from scipy.interpolate import CubicSpline
_d = np.load("data/deep_levels_cgkinA_ns20.npz")
_ks, _es = [], []
for kk in np.unique(np.round(np.abs(_d["phases"]), 6)):
    _mm = (np.isclose(np.abs(_d["phases"]), kk) & (_d["gaps"] > 0.1)
           & (_d["gaps"] < 1.5))
    if _mm.any():
        _ks.append(kk)
        _es.append(_d["gaps"][_mm].min())
_band = CubicSpline(np.array(_ks), np.array(_es), bc_type=((1, 0.0), (1, 0.0)))
_sx = float(np.load("data/wpCGKA_params_k1.26_L3.npz")["sigma_x"])
_kg = 2 * np.pi * np.arange(20) / 20
_kg = (_kg + np.pi) % (2 * np.pi) - np.pi
coll = {}
for _name, _K in (("resonant", 4 * np.pi * 3 / 30),
                  ("control", 4 * np.pi * 2 / 30)):
    _w = np.exp(-2 * _sx ** 2 * ((_kg - _K + np.pi) % (2 * np.pi) - np.pi) ** 2)
    _w /= _w.sum()
    _e = _band(np.abs(_kg))
    _se = np.sqrt(2) * np.sqrt(_w @ (_e - _w @ _e) ** 2)
    _pe = (_e[:, None] + _e[None, :]).ravel()
    _pw = (_w[:, None] * _w[None, :]).ravel()
    coll[_name] = dict(
        sigma_E_pair=float(_se),
        old_frac=float(_pw[np.abs(_pe - 2.128) < 0.277 / 2].sum()),
        new_frac=float(_pw[np.abs(_pe - P["pole_re"])
                           < P["Gamma_pole"] / 2].sum()),
        new_sigma_over_Gamma=float(_se / P["Gamma_pole"]))
    print(f"collision {_name}: sigma_E(pair) = {_se:.4f}; weight inside "
          f"E_R +- Gamma/2: old (2.128, 0.277) {coll[_name]['old_frac']:.3f}, "
          f"new ({P['pole_re']:.3f}, {P['Gamma_pole']:.3f}) "
          f"{coll[_name]['new_frac']:.3f}; sigma_E/Gamma = "
          f"{coll[_name]['new_sigma_over_Gamma']:.2f}")
out["collision_dependents"] = coll

# ---- recorded cross-checks quoted in paper/round2_edits/resonance.md
# (i) the six-point clamped band spline of factorization.py against the
#     single-meson levels of the other volumes
_bm = band[:, 2] < 20
_df = _band(band[_bm, 0]) - band[_bm, 1]
_lo = band[_bm, 0] < 1.8
_i = int(np.argmax(np.abs(_df)))
print(f"band spline (N_s = 20, clamped) minus N_s = 14-18 levels: max |diff| "
      f"{np.abs(_df[_lo]).max():.2e} for k < 1.8, {np.abs(_df).max():.2e} "
      f"overall (at k = {band[_bm, 0][_i]:.3f})")
out["spline_check"] = dict(max_k_lt_1p8=float(np.abs(_df[_lo]).max()),
                           max_all=float(np.abs(_df).max()),
                           k_at_max=float(band[_bm, 0][_i]))
_sh = fold(dB - dA)[sel]
print(f"delta(B) - delta(A) on the 16 levels: [{_sh.min():+.4f}, "
      f"{_sh.max():+.4f}] rad")
out["delta_shift_range"] = [float(_sh.min()), float(_sh.max())]

# (ii) the manuscript form with one level removed (dispersion A)
_i18 = np.flatnonzero(sel & (nss == 18) & (nidx == 2))[0]
_m = sel.copy()
_m[_i18] = False
out["BWlin_A_drop_18_n2"] = bw_reference(Es[_m], dA[_m],
                                         "dispersion A, drop N_s=18 n=2")

# (iii) brute-force scan for poles of the primary fit, Im p < 0
_re = np.linspace(0.8, 2.2, 701)
_im = np.linspace(-0.9, -0.01, 446)
_Pg = _re[None, :] + 1j * _im[:, None]
_N, _D = f(_Pg, t)
_Z = np.abs(_N / _D - 1j)
from scipy.ndimage import minimum_filter
_mins = np.argwhere((_Z == minimum_filter(_Z, size=9)) & (_Z < 0.05))
print(f"brute-force scan of |cot delta - i|, {PRIMARY}: {len(_mins)} "
      f"minimum(a) below 0.05: "
      f"{[complex(np.round(E2(_Pg[a, b]), 4)) for a, b in _mins]}")
out["pole_scan"] = [[float(E2(_Pg[a, b]).real), float(E2(_Pg[a, b]).imag)]
                    for a, b in _mins]

# (iv) line-shape comparison in other norms
_cva = []
for v in (20, 22, 24):
    dr = np.load(f"data/fact_raw_ns{v}.npz")
    el = dr["dE"] > 1.70
    _cva.append(np.array([(dr["res"][el] * np.exp(-((dr["dE"][el] - e) ** 2)
                / (2 * 0.10 ** 2))).sum() / (np.sqrt(2 * np.pi) * 0.10)
                / (v // 2) for e in _ee]))
_cva = np.array(_cva)
_env = np.maximum(_cva.min(0) - _s10, _s10 - _cva.max(0))
print(f"real time vs smeared ED on [1.78, 2.24]: max |diff|/peak = "
      f"{(np.abs(_s10 - _cv)[_mid]).max() / _cv.max():.3f}; max excursion "
      f"outside the N_x = 10-12 envelope / mean = "
      f"{(_env[_mid] / _cv[_mid]).max():.3f}")
out["lineshape"]["max_abs_over_peak"] = float(
    np.abs(_s10 - _cv)[_mid].max() / _cv.max())
out["lineshape"]["max_outside_envelope"] = float((_env[_mid] / _cv[_mid]).max())

# (v) scatter of the Lellouch-Luscher markers about a smooth (quartic) curve
_F2B = c["res"] * rhoB / L
sc = {}
for _nm, _F in (("cached", F2), ("dispersion B + K-matrix slope", _F2B)):
    _o = np.argsort(Es[sel])
    _x, _y = Es[sel][_o], _F[sel][_o]
    _r = (_y - np.polyval(np.polyfit(_x, _y, 4), _x)) / _y
    sc[_nm] = float(np.sqrt(np.mean(_r ** 2)))
    print(f"level-marker scatter about a quartic in E, {_nm}: rms "
          f"{sc[_nm]:.3f}, max {np.abs(_r).max():.3f}")
print("rho ratio per level (N_s, n, ratio):",
      [(int(a), int(b), round(float(r_), 4))
       for a, b, r_ in zip(nss[sel], nidx[sel], (rhoB / c["rho"])[sel])])
out["marker_scatter"] = sc

print("\nQUOTED: delta = pi/2 at E = %.4f (max dev %.4f); slope %.3f (%.3f); "
      "E_pole = %.4f (%.4f) - i %.4f (%.4f); Gamma = %.4f (%.4f)" % (
          summ["E_cross"]["primary"], summ["E_cross"]["all_dev"],
          summ["slope"]["primary"], summ["slope"]["all_dev"],
          summ["pole_re"]["primary"], summ["pole_re"]["all_dev"],
          summ["Gamma_pole"]["primary"] / 2, summ["Gamma_pole"]["all_dev"] / 2,
          summ["Gamma_pole"]["primary"], summ["Gamma_pole"]["all_dev"]))

with open("data/round2_resonance.json", "w") as fh:
    json.dump(out, fh, indent=1, default=float)
np.savez("data/round2_resonance.npz", E=Es, ns=nss, nidx=nidx, pA=pA, dA=dA,
         pB=pB, dB=dB, band=band, M=M, primary=PRIMARY,
         theta=np.array(P["theta"]), E_cross=P["E_cross"],
         pole=complex(P["pole_re"], P["pole_im"]))
print("wrote data/round2_resonance.json, data/round2_resonance.npz")

# ------------------------------------------------------------------ figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI, MARKERS

ER_ = round(P["pole_re"], 3)
G_ = round(P["Gamma_pole"], 3)
EX_ = P["E_cross"]
ee = np.linspace(1.72, 2.30, 300)
sig = 0.10
shown = [v for v in sorted(set(nss)) if v // 2 >= 7]
style = {v: (OI[i], MARKERS[i]) for i, v in enumerate(shown)}

fig, (axd, ax) = plt.subplots(
    2, 1, sharex=True, figsize=(3.6, 4.3), constrained_layout=True,
    height_ratios=[1.0, 1.15])
for a_ in (axd, ax):
    a_.axvspan(ER_ - G_ / 2, ER_ + G_ / 2, color="0.93", zorder=0)
    a_.axvline(ER_, ls=":", color="0.55", lw=0.9)

# ---- top: phase shift with the K-matrix fit
pe = np.array([brentq(lambda q: float(E2(q)) - e, 1e-9, np.pi) for e in ee])
axd.plot(ee, dmod(f, t, pe), "-", color="0.35", lw=1.2, zorder=2)
for v in shown:
    cc_, mk = style[v]
    m = nss == v
    axd.plot(Es[m], dB[m], mk, color=cc_, ms=5, lw=0,
             label=f"$N_x={v//2}$", zorder=6)
axd.axhline(np.pi / 2, color="0.7", lw=0.6, ls=":")
axd.text(1.735, np.pi / 2 + 0.07, r"$\pi/2$", fontsize=7, color="0.4")
axd.set_ylabel(r"elastic phase shift $\delta(E)$")
axd.set_ylim(0.99, 2.33)
axd.legend(fontsize=6.2, ncol=3, loc="upper left", framealpha=0.9,
           columnspacing=0.7, handletextpad=0.35)

# ---- bottom: identical to scripts/factorization.py
msk = np.isin(nss, shown)
curves = []
for v in (20, 22, 24):
    dr = np.load(f"data/fact_raw_ns{v}.npz")
    el = dr["dE"] > 1.70
    rr, de = dr["res"][el], dr["dE"][el]
    curves.append(np.array([(rr * np.exp(-((de - e) ** 2) / (2 * sig ** 2))).sum()
                  / (np.sqrt(2 * np.pi) * sig) / (v // 2) for e in ee]))
cv = np.array(curves)
_o = np.argsort(Es[msk])
_sp = UnivariateSpline(Es[msk][_o], F2[msk][_o],
                       s=msk.sum() * (0.05 * F2[msk].max()) ** 2)
ax.plot(ee, _sp(ee), "-", color="0.6", lw=0.8, zorder=2)
ax.fill_between(ee, cv.min(0), cv.max(0), color="0.78", lw=0, zorder=1)
ax.plot(ee, cv.mean(0), "-", color="0.35", lw=1.2, zorder=3,
        label=r"ED, $\sigma_E{=}0.10$")
q = np.load("data/quench_SE_curves.npz")
ax.plot(ee, np.interp(ee, q["E"], q["S10"]), "-", color=OI[0], lw=1.4,
        zorder=4, label=r"real time, $\sigma_E{=}0.10$")
ax.plot(ee, np.interp(ee, q["E"], q["S05"]), "--", color=OI[0], lw=1.4,
        zorder=5, label=r"real time, $\sigma_E{=}0.05$")
for v in shown:
    cc_, mk = style[v]
    m = nss == v
    ax.plot(Es[m], F2[m], mk, color=cc_, ms=5, lw=0, zorder=6)
ax.text(ER_, 0.0018, r"$E_R$", fontsize=7.5, color="0.35", ha="center")
ax.set_xlabel("$E$ (two-meson energy)")
ax.set_ylabel(r"spectral density $\,|\langle n|O|0\rangle|^2\rho/N_x$")
ax.set_xlim(1.72, 2.30)
ax.set_ylim(0, 0.049)
ax.legend(fontsize=6.2, loc="upper left", framealpha=0.9)
fig.savefig("data/round2_resonance.pdf", dpi=200)
print(f"wrote data/round2_resonance.pdf (band: {ER_} +- {G_}/2)")
