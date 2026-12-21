"""Round-2 numbers audit: independent recomputation of the numbers that
changed between paper/archive/pre_round2/main_v4_2026-10-01.tex and
paper/main_v4.tex.  Nothing here imports htensor or the other round2
scripts; inputs are the pre-existing level files only.

  PYTHONPATH=. python3 scripts/round2_verify_numbers.py

Sections
  A  vacuum circuit built literally from Eqs. (hva), (hva-generators),
     (hva-reference) of the manuscript with the angles as printed there
     (four decimals): <H>, exact E0, F, <sigma^x>, deficit per site at
     N_s = 6, 8, 10
  B  exact energy density from data/deep_levels_ns*.npz
  C  production elastic phase shift: dispersion from the N_s = 20 band alone
     (exact cosine interpolation in k/2), levels -> (p, delta), cot(delta)
     fits, zero crossing
  D  Chai elastic point: reciprocal fit, -pi/2 crossing, slope near 4.86
  E  M*_+ / M*_-: finite-volume decay rates and binding momentum
  F  CGK-A resonance: K-matrix pole on a linear background, refit, crossing
     and S-matrix pole

Writes data/round2_verify_numbers.json.
"""
import json

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.sparse.linalg import LinearOperator, eigsh

out = {}


# =================================================================== A
def site_q(n):
    return 2 * n


def link_q(n):
    return 2 * n + 1


def apply_pauli(psi, string):
    """string: dict axis -> 'X' | 'Y' | 'Z'."""
    for ax, p in string.items():
        if p == "Z":
            sh = [1] * psi.ndim
            sh[ax] = 2
            psi = psi * np.array([1.0, -1.0]).reshape(sh)
        elif p == "X":
            psi = np.flip(psi, axis=ax)
        elif p == "Y":
            sh = [1] * psi.ndim
            sh[ax] = 2
            psi = np.flip(psi, axis=ax) * np.array([-1j, 1j]).reshape(sh)
    return psi


def generators(ns):
    """Lists of (coefficient, Pauli string) for h_g, h_m, h_e, h_o."""
    seam = (-1) ** (ns // 2 + 1)
    hg = [(0.5, {link_q(n): "X"}) for n in range(ns)]
    hm = [(-0.5 * (-1) ** n, {site_q(n): "Z"}) for n in range(ns)]
    he, ho = [], []
    for n in range(ns):
        a, b, l = site_q(n), site_q((n + 1) % ns), link_q(n)
        c = 0.25 * (seam if n == ns - 1 else 1)
        tgt = he if n % 2 == 0 else ho
        tgt.append((c, {a: "X", b: "X", l: "Z"}))
        tgt.append((c, {a: "Y", b: "Y", l: "Z"}))
    return hg, hm, he, ho


def expo(psi, terms, theta):
    """exp(-i theta sum c P) for mutually commuting Pauli terms."""
    for c, s in terms:
        psi = np.cos(theta * c) * psi - 1j * np.sin(theta * c) * apply_pauli(psi, s)
    return psi


def reference(ns):
    psi = np.ones(1, dtype=complex)
    for q in range(2 * ns):
        if q % 2 == 1:                       # link: |+>
            v = np.array([1.0, 1.0]) / np.sqrt(2)
        else:                                # site n = q/2: |0> even, |1> odd
            v = np.array([1.0, 0.0]) if (q // 2) % 2 == 0 else np.array([0.0, 1.0])
        psi = np.kron(psi, v)
    return psi.reshape((2,) * (2 * ns))


M0, G2, ETA = 0.7, 1.1, 1.3
TH1 = (3.0898, -3.7421, -0.7854, 1.5708)     # (e, o, m, g) as printed
TH2 = (-0.4611, 0.1942, 0.7854, 3.1416)
TH_FULL = [3.0897527902991624, -3.7420555311088712, -0.7853974132908735,
           1.5707944652359562, -0.4610680861148842, 0.19418095540900795,
           0.7853894286017091, 3.14161051037728]   # data/vac_prod.npz


def H_apply(psi, ns):
    hg, hm, he, ho = generators(ns)
    r = np.zeros_like(psi)
    for coup, terms in ((G2, hg), (M0, hm), (ETA, he), (ETA, ho)):
        for c, s in terms:
            r = r + coup * c * apply_pauli(psi, s)
    return r


def gauss(psi, ns, n):
    s = {site_q(n): "Z", link_q((n - 1) % ns): "X", link_q(n): "X"}
    return (-1) ** n * apply_pauli(psi, s)


def ansatz(ns, th1, th2):
    hg, hm, he, ho = generators(ns)
    psi = reference(ns)
    for te, to, tm, tg in (th1, th2):
        psi = expo(psi, he, te)
        psi = expo(psi, ho, to)
        psi = expo(psi, hm, tm)
        psi = expo(psi, hg, tg)
    return psi


def exact_ground(ns, lam=8.0):
    dim = 4 ** ns
    shape = (2,) * (2 * ns)

    def mv(v):
        psi = v.reshape(shape).astype(complex)
        r = H_apply(psi, ns)
        for n in range(ns):
            r = r + lam * (psi - gauss(psi, ns, n))
        return r.reshape(dim)
    op = LinearOperator((dim, dim), matvec=mv, dtype=complex)
    w, v = eigsh(op, k=1, which="SA", tol=1e-12)
    return float(w[0]), v[:, 0].reshape(shape)


print("=" * 70, "\nA  vacuum circuit from the manuscript's equations")
A = {}
ref6 = reference(6)
A["reference_energy_ns6"] = float(np.vdot(ref6, H_apply(ref6, 6)).real)
A["reference_gauss_ns6"] = [float(np.vdot(ref6, gauss(ref6, 6, n)).real) for n in range(6)]
print(f"  reference state N_s=6: <H> = {A['reference_energy_ns6']:+.4f}, "
      f"G_n = {np.round(A['reference_gauss_ns6'], 6)}")
for ns in (6, 8, 10):
    row = {}
    for tag, (t1, t2) in (("printed", (TH1, TH2)),
                          ("stored", (TH_FULL[:4], TH_FULL[4:]))):
        psi = ansatz(ns, t1, t2)
        e = float(np.vdot(psi, H_apply(psi, ns)).real)
        gmin = min(float(np.vdot(psi, gauss(psi, ns, n)).real) for n in range(ns))
        sx = [float(np.vdot(psi, apply_pauli(psi, {link_q(n): "X"})).real)
              for n in range(ns)]
        row[tag] = dict(E=e, gauss_min=gmin, sigx_mean=float(np.mean(sx)),
                        sigx_minmax=[min(sx), max(sx)])
        row[tag + "_psi"] = psi
    e0 = float(np.load(f"data/deep_levels_ns{ns}.npz")["energies"][0]) if ns >= 8 else None
    if ns <= 8:
        e0p, gs = exact_ground(ns)
        row["E0_penalty"] = e0p
        sxg = [float(np.vdot(gs, apply_pauli(gs, {link_q(n): "X"})).real)
               for n in range(ns)]
        row["exact_sigx_mean"] = float(np.mean(sxg))
        for tag in ("printed", "stored"):
            row[tag]["F"] = float(abs(np.vdot(gs, row[tag + "_psi"])) ** 2)
        if e0 is None:
            e0 = e0p
    row["E0"] = e0
    for tag in ("printed", "stored"):
        row[tag]["deficit_per_site"] = (row[tag]["E"] - e0) / ns
        del row[tag + "_psi"]
    A[ns] = row
    print(f"  N_s={ns:2d}: E0 = {e0:.10f}" + (f" (penalty ED {row['E0_penalty']:.10f})" if ns <= 8 else ""))
    for tag in ("printed", "stored"):
        r = row[tag]
        print(f"     angles {tag:7s}: <H> = {r['E']:.10f}  deficit/site = "
              f"{r['deficit_per_site']:.5e}  min<G> = {r['gauss_min']:.10f}  "
              f"<sigx> = {r['sigx_mean']:+.5f}"
              + (f"  F = {r['F']:.7f}" if "F" in r else ""))
    if ns <= 8:
        print(f"     exact ground state <sigx> = {row['exact_sigx_mean']:+.5f}")
out["A_vacuum"] = A

# =================================================================== B
print("=" * 70, "\nB  exact energy density")
B = {}
for ns in (8, 10, 12, 14, 16, 18, 20):
    e = float(np.load(f"data/deep_levels_ns{ns}.npz")["energies"][0])
    B[ns] = dict(E0=e, density=e / ns)
dens = np.array([B[n]["density"] for n in (10, 12, 14, 16, 18, 20)])
B["spread_10_20"] = float(np.ptp(dens))
B["E0_50"] = 50 * B[20]["density"]
B["gap_abs"] = -52.22543793403846 - B["E0_50"]
B["gap_rel"] = B["gap_abs"] / abs(B["E0_50"])
print(f"  density N_s=20: {B[20]['density']:.10f}; spread 10..20: "
      f"{B['spread_10_20']:.2e}; 50 x density = {B['E0_50']:.6f}; recorded "
      f"-52.22543793 lies {B['gap_abs']:.4e} above (relative {B['gap_rel']:.3e})")
out["B_density"] = B


# =================================================================== C
def band_unfolded(prefix, ns=20):
    """One-meson band of one volume unfolded onto x = k/2 in [0, pi]:
    lower branch at x = k/2, upper branch at x = pi - k/2."""
    d = np.load(f"data/{prefix}_ns{ns}.npz")
    g, ph = d["gaps"], d["phases"]
    L = ns // 2
    xs, es = [], []
    for j in range(L // 2 + 1):
        k = 2 * np.pi * j / L
        sec = sorted(x for x, q in zip(g, ph)
                     if abs(np.angle(np.exp(1j * (q - k)))) < 1e-4 and x > 0.1)
        xs.append(k / 2)
        es.append(sec[0])
        if j < L // 2 or L % 2:
            xs.append(np.pi - k / 2)
            es.append(sec[1])
    o = np.argsort(xs)
    return np.array(xs)[o], np.array(es)[o]


def cos_interp(xs, es):
    """Exact interpolation E(x) = sum_j c_j cos(j x) through all points."""
    m = len(xs)
    c = np.linalg.solve(np.cos(np.outer(xs, np.arange(m))), es)

    def E(k):                      # k = T2 momentum, x = k/2; complex allowed
        return np.sum(c * np.cos(np.arange(m) * k / 2))
    return E, c


def invert(levels, E):
    rows = []
    for ns, E2, n in levels:
        L = ns / 2
        p = brentq(lambda q: 2 * E(q).real - E2, 1e-9, np.pi)
        d = ((2 * np.pi * n - p * L) / 2 + np.pi / 2) % np.pi - np.pi / 2
        rows.append((ns, E2, p, n, d))
    return np.array(rows)


print("=" * 70, "\nC  production elastic channel")
xs, es = band_unfolded("deep_levels")
Ep, cp = cos_interp(xs, es)
C = dict(M=float(es[0]), E_pi=float(Ep(np.pi).real), Mprime0=float(es[-1]),
         n_band_points=len(xs))
print(f"  band (N_s=20): M = {es[0]:.7f}, E(pi) = {Ep(np.pi).real:.7f}, "
      f"E_M'(0) = {es[-1]:.7f}, {len(xs)} points")
# does the interpolant reproduce the other volumes' one-meson levels?
worst = 0.0
for ns in (12, 14, 16, 18):
    x2, e2 = band_unfolded("deep_levels", ns)
    worst = max(worst, max(abs(Ep(2 * x).real - e) for x, e in zip(x2, e2)))
C["interp_vs_other_volumes"] = float(worst)
print(f"  interpolant vs one-meson levels of N_s = 12..18: max {worst:.1e}")
# elastic levels: P = 0, R = +1, between 2M and M + E_M'(0), every volume
twoM, thr = 2 * es[0], es[0] + es[-1]
lev = []
for ns in (8, 10, 12, 14, 16, 18, 20):
    d = np.load(f"data/deep_levels_ns{ns}.npz")
    rv = d["refl"][0]             # stored parity is absolute; compare to vacuum
    sel = sorted(g for g, q, r in zip(d["gaps"], d["phases"], d["refl"])
                 if abs(q) < 1e-6 and r * rv > 0.5 and twoM < g < thr)
    for n, g in enumerate(sel):
        lev.append((ns, g, n))
stored = np.load("data/phase_shifts_6vol.npz")["rows"]
C["n_levels"] = len(lev)
C["levels_match_stored"] = bool(
    len(lev) == len(stored) and
    np.allclose(sorted(l[1] for l in lev), sorted(stored[:, 1]), atol=1e-9))
print(f"  thresholds 2M = {twoM:.6f}, M + E_M'(0) = {thr:.6f}; "
      f"{len(lev)} parity-even P=0 levels in between; identical to the "
      f"stored set: {C['levels_match_stored']}")
R = invert(lev, Ep)
R = R[np.argsort(R[:, 2])]
P, D = R[:, 2], R[:, 4]
y = 1 / np.tan(D)
fits = {}
for n in (3, 4, 5, 6):
    p = P[:n]
    X2 = np.vstack([p, p ** 3]).T
    c2, *_ = np.linalg.lstsq(X2, y[:n], rcond=None)
    rms = float(np.sqrt(np.mean((X2 @ c2 - y[:n]) ** 2)))
    X3 = np.vstack([p, p ** 3, p ** 5]).T
    c3, *_ = np.linalg.lstsq(X3, y[:n], rcond=None)
    Xt = np.vstack([np.ones(n), p ** 2]).T
    ct, *_ = np.linalg.lstsq(Xt, p * np.tan(D[:n]), rcond=None)
    fits[n] = dict(p_max=float(p[-1]), a2=float(c2[0]), c2=float(c2[1]),
                   rms_cot=rms, a3=float(c3[0]), a_tan=float(1 / ct[0]))
    print(f"  n={n} p_max={p[-1]:.4f}: cot2 a={c2[0]:.4f} c={c2[1]:.4f} "
          f"rms={rms:.2e} | cot3 a={c3[0]:.4f} | p tan a={1/ct[0]:.4f}")
a0 = fits[4]["a2"]
cands = [fits[n][k] for k in ("a2", "a3", "a_tan") for n in (3, 4, 5)]
C["fits"] = fits
C["a"] = a0
C["a_spread_all_forms"] = float(max(abs(x - a0) for x in cands))
C["a_spread_windows_only"] = float(max(abs(fits[n]["a2"] - a0) for n in (3, 4, 5)))
C["a_candidates_range"] = [float(min(cands)), float(max(cands))]
C["n6_over_n4"] = dict(a_ratio=fits[6]["a2"] / a0 - 1,
                       rms_ratio=fits[6]["rms_cot"] / fits[4]["rms_cot"])
C["n6_over_n5"] = dict(a_ratio=fits[6]["a2"] / fits[5]["a2"] - 1,
                       rms_ratio=fits[6]["rms_cot"] / fits[5]["rms_cot"])
C["p_max_all"] = float(P.max())
print(f"  a = {a0:.4f}; max deviation over windows only {C['a_spread_windows_only']:.4f}, "
      f"over windows + p^5 + reciprocal {C['a_spread_all_forms']:.4f}; "
      f"candidates in [{min(cands):.4f}, {max(cands):.4f}]")
print(f"  adding the 6th level (p = {fits[6]['p_max']:.3f}): a changes by "
      f"{100*C['n6_over_n4']['a_ratio']:+.1f}% and rms x{C['n6_over_n4']['rms_ratio']:.1f} "
      f"relative to the 4-level fit; {100*C['n6_over_n5']['a_ratio']:+.1f}% and "
      f"x{C['n6_over_n5']['rms_ratio']:.1f} relative to the 5-level fit")
print(f"  largest p = {P.max():.4f}")
# zero crossing: cubic through the four levels nearest in E
Rs = R[np.argsort(R[:, 1])]
i = int(np.where(Rs[:, 4] > 0)[0].max())
co = np.polyfit(Rs[i - 1:i + 3, 1] - Rs[i, 1], Rs[i - 1:i + 3, 4], 3)
E0 = brentq(lambda e: np.polyval(co, e - Rs[i, 1]), Rs[i, 1], Rs[i + 1, 1])
sl = 2 * float(np.polyval(np.polyder(co), E0 - Rs[i, 1]))
Elin = Rs[i, 1] - Rs[i, 4] * (Rs[i + 1, 1] - Rs[i, 1]) / (Rs[i + 1, 4] - Rs[i, 4])
p0 = brentq(lambda q: 2 * Ep(q).real - E0, 1e-9, np.pi)
C["crossing"] = dict(E0_cubic=float(E0), E0_linear=float(Elin), p0=float(p0),
                     slope2=sl, bracket=[float(Rs[i, 1]), float(Rs[i + 1, 1])])
print(f"  delta = 0: cubic through 4 nearest E0 = {E0:.5f} (linear between "
      f"the bracketing pair {Elin:.5f}), p0 = {p0:.4f}, 2 ddelta/dE = {sl:.3f}")
out["C_production"] = C

# =================================================================== D
print("=" * 70, "\nD  Chai et al. elastic point (0.1, 2.0, 1.0)")
xs, es = band_unfolded("deep_levels_cgkel")
Ec, cc = cos_interp(xs, es)
pt = np.load("data/predict_tables.npz", allow_pickle=True)
cg = pt["cgkel_points"]                         # ns, E2, p, delta
lev = []
for ns in sorted(set(cg[:, 0].astype(int))):
    sv = np.sort(cg[cg[:, 0] == ns][:, 1])
    lev += [(ns, e, n) for n, e in enumerate(sv)]
R = invert(lev, Ec)
R = R[np.argsort(R[:, 2])]
P, Dl = R[:, 2], R[:, 4]
Dd = {}
for n in (7, 8):
    p = P[:n]
    Xt = np.vstack([np.ones(n), p ** 2]).T
    ct, *_ = np.linalg.lstsq(Xt, p * np.tan(Dl[:n]), rcond=None)
    Dd[n] = dict(p_max=float(p[-1]), a=float(1 / ct[0]), s=float(ct[1]),
                 rms=float(np.sqrt(np.mean((Xt @ ct - p * np.tan(Dl[:n])) ** 2))))
    print(f"  p tan(delta) = 1/a + s p^2 on the {n} lowest (p <= {p[-1]:.3f}): "
          f"a = {1/ct[0]:.4f}, s = {ct[1]:.4f}")
Dd["a_change_with_8th"] = abs(Dd[8]["a"] - Dd[7]["a"])
du = np.where((R[:, 1] > 4.95) & (R[:, 4] > 0), R[:, 4] - np.pi, R[:, 4])
Rs = np.argsort(R[:, 1])
Ex, dx = R[Rs, 1], du[Rs] + np.pi / 2
i = int(np.where(dx > 0)[0].max())
co = np.polyfit(Ex[i - 1:i + 3] - Ex[i], dx[i - 1:i + 3], 3)
Ecross = brentq(lambda e: np.polyval(co, e - Ex[i]), Ex[i], Ex[i + 1])
sel = (R[:, 1] > 4.78) & (R[:, 1] < 4.95)
slope = 2 * np.polyfit(R[sel, 1], du[sel], 1)[0]
# local slope at E = 4.86 from the two levels that bracket it
j = int(np.where(Ex < 4.86)[0].max())
loc = 2 * (dx[j + 1] - dx[j]) / (Ex[j + 1] - Ex[j])
Dd.update(crossing_cubic=float(Ecross), slope_window_fit=float(slope),
          slope_local_bracket=float(loc), n_in_window=int(sel.sum()),
          E_kbar6=float(2 * Ec(6 * 2 * np.pi / 30).real),
          E_kbar8=float(2 * Ec(8 * 2 * np.pi / 30).real),
          p_cross_units=float(brentq(lambda q: 2 * Ec(q).real - Ecross, 1e-9, np.pi) / (2 * np.pi / 30)))
print(f"  change in a when the 8th level (p = {Dd[8]['p_max']:.3f}) is added: "
      f"{Dd['a_change_with_8th']:.3f}")
print(f"  -pi/2 crossing (cubic, 4 nearest): {Ecross:.5f}; 2 ddelta/dE linear "
      f"fit over 4.78 < E < 4.95 ({sel.sum()} levels): {slope:.3f}; from the "
      f"two levels bracketing 4.86: {loc:.3f}")
print(f"  2E(kbar=6) = {Dd['E_kbar6']:.4f}, 2E(kbar=8) = {Dd['E_kbar8']:.4f}; "
      f"crossing at kbar = {Dd['p_cross_units']:.2f}")
out["D_cgkel"] = Dd

# =================================================================== E
print("=" * 70, "\nE  M* levels")
xs, es = band_unfolded("deep_levels")
Ep, cp = cos_interp(xs, es)
Es = {+1: [], -1: []}
for ns in (8, 10, 12, 14, 16, 18, 20):
    d = np.load(f"data/deep_levels_ns{ns}.npz")
    rv = d["refl"][0]             # parity relative to the vacuum
    for r in (+1, -1):
        Es[r].append(min((g for g, q, rr in zip(d["gaps"], d["phases"], d["refl"])
                          if abs(q) < 1e-6 and rr * r * rv > 0.5 and 4.9 < g < 5.1)))
Ee = {}
for r, thr_, name in ((+1, 2 * es[0], "plus"), (-1, es[0] + es[-1], "minus")):
    e = np.array(Es[r])
    dif = np.diff(e)
    kap = -np.log(dif[1:] / dif[:-1])
    # binding momentum: plus: 2 E(i kappa) = E; minus: E(i kappa) + E'(i kappa) = E
    m = len(cp)
    if r == +1:
        f = lambda k: 2 * np.sum(cp * np.cosh(np.arange(m) * k / 2)) - e[-1]
    else:
        f = lambda k: (np.sum(cp * np.cosh(np.arange(m) * k / 2))
                       + np.sum(cp * (-1.0) ** np.arange(m) * np.cosh(np.arange(m) * k / 2))
                       - e[-1])
    kd = brentq(f, 0.5, 6.0)
    Ee[name] = dict(E=e.tolist(), kappa_eff=kap.tolist(), kappa_disp=float(kd),
                    binding=float(thr_ - e[-1]))
    if r == +1:
        Nx = np.arange(4, 11)
        Einf = e[-1] + dif[-1] / (np.exp(kd) - 1)
        coef = (Einf - e) * np.exp(kd * Nx)
        Ee[name]["E_inf"] = float(Einf)
        Ee[name]["coef"] = coef.tolist()
    print(f"  M*_{name}: N_x=10 value {e[-1]:.6f}, binding {thr_-e[-1]:.4f}, "
          f"decay rates {np.round(kap, 4)}, kappa(dispersion) {kd:.4f}"
          + (f", coefficient {np.round(Ee[name]['coef'], 3)}" if r == +1 else ""))
out["E_mstar"] = Ee
# sub-threshold continuation: polynomial fits of G = p tan(delta) in s = p^2
# to the elastic levels, evaluated at s = -kappa^2 (pole condition G = kappa)
lev = []
for ns in (8, 10, 12, 14, 16, 18, 20):
    d = np.load(f"data/deep_levels_ns{ns}.npz")
    rv = d["refl"][0]
    sel = sorted(g for g, q, r in zip(d["gaps"], d["phases"], d["refl"])
                 if abs(q) < 1e-6 and r * rv > 0.5 and 2 * es[0] < g < es[0] + es[-1])
    lev += [(ns, g, n) for n, g in enumerate(sel)]
Rm = invert(lev, Ep)
Rm = Rm[np.argsort(Rm[:, 2])]
Pm, Gm = Rm[:, 2], Rm[:, 2] * np.tan(Rm[:, 4])
kap = Ee["plus"]["kappa_disp"]
cont = []
for deg in (1, 2, 3, 4):
    for pmax in (0.8, 1.2, 1.6, 2.0, 2.7):
        m = Pm < pmax
        if m.sum() < deg + 2:
            continue
        co = np.polyfit(Pm[m] ** 2, Gm[m], deg)
        rms = float(np.sqrt(np.mean((np.polyval(co, Pm[m] ** 2) - Gm[m]) ** 2)))
        cont.append(dict(deg=deg, p_max=pmax, n=int(m.sum()), rms=rms,
                         G=float(np.polyval(co, -kap ** 2)),
                         dG=float(np.polyval(np.polyder(co), -kap ** 2)),
                         a=float(1 / np.polyval(co, 0.0))))
        print(f"  p tan(delta) degree {deg} in p^2, p < {pmax}: n = {m.sum():2d}, "
              f"rms {rms:.1e}, G(-kappa^2) = {cont[-1]['G']:.3f} (need {kap:.4f}), "
              f"dG/ds = {cont[-1]['dG']:+.3f}, a = {cont[-1]['a']:.4f}")
Ee["continuation"] = cont
Ee["G_range"] = [min(c_["G"] for c_ in cont), max(c_["G"] for c_ in cont)]
# slope implied by the finite-volume shifts: G(s) = kappa tanh(kappa N_x / 2)
sub = [(-(k_ := brentq(lambda k: 2 * np.sum(cp * np.cosh(np.arange(len(cp)) * k / 2)) - e_, 0.5, 6.0)) ** 2,
        k_ * np.tanh(k_ * nx / 2)) for nx, e_ in zip(range(4, 11), Es[+1])]
sub = np.array(sub)
Ee["slope_from_fv"] = float(np.polyfit(sub[1:5, 0], sub[1:5, 1], 1)[0])
print(f"  dG/ds from the finite-volume sub-threshold points (N_x = 5..8): "
      f"{Ee['slope_from_fv']:+.4f}")
# Davoudi et al. point: sub-threshold levels of the elastic channel
xd, ed = band_unfolded("deep_levels_dhk")
Edk, cd = cos_interp(xd, ed)
dh = {"M": float(ed[0]), "twoM": float(2 * ed[0]), "Mprime0": float(ed[-1])}
for lo, hi, name in ((4.0, 4.2, "lower"), (5.1, 5.3, "upper")):
    e = []
    for ns in (8, 10, 12, 14, 16, 18, 20):
        d = np.load(f"data/deep_levels_dhk_ns{ns}.npz")
        rv = d["refl"][0]
        c_ = [g for g, q, r in zip(d["gaps"], d["phases"], d["refl"])
              if abs(q) < 1e-6 and r * rv > 0.5 and lo < g < hi]
        e.append(min(c_) if c_ else np.nan)
    e = np.array(e)
    dif = np.diff(e)
    with np.errstate(invalid="ignore", divide="ignore"):
        kp = -np.log(dif[1:] / dif[:-1])
    kd = brentq(lambda k: 2 * np.sum(cd * np.cosh(np.arange(len(cd)) * k / 2)) - e[-1], 0.5, 8.0)
    dh[name] = dict(E=e.tolist(), kappa_eff=kp.tolist(), kappa_disp=float(kd),
                    binding=float(2 * ed[0] - e[-1]),
                    spread_Nx6_10=float(np.nanmax(e[2:]) - np.nanmin(e[2:])))
    print(f"  Davoudi point {name}: E(N_x=10) = {e[-1]:.6f}, binding {2*ed[0]-e[-1]:.4f}, "
          f"decay rates {np.round(kp, 3)}, kappa(dispersion) {kd:.4f}, "
          f"spread over N_x = 6..10: {dh[name]['spread_Nx6_10']:.1e}")
print(f"  Davoudi point: M = {ed[0]:.7f}, 2M = {2*ed[0]:.7f}, E_M'(0) = {ed[-1]:.7f}, "
      f"M + E_M'(0) = {ed[0]+ed[-1]:.7f}")
out["E_dhk"] = dh

# =================================================================== F
print("=" * 70, "\nF  CGK-A resonance")
c = np.load("data/factorization_cgkA.npz", allow_pickle=True)
# dispersion: E(k)^2 = sum_{j<=6} c_j cos(j k/2) through the lowest one-meson
# level at each momentum, N_s = 14, 16, 18, 20
kk, ee = [], []
for ns in (14, 16, 18, 20):
    d = np.load(f"data/deep_levels_cgkinA_ns{ns}.npz")
    L = ns // 2
    for j in range(L // 2 + 1):
        k = 2 * np.pi * j / L
        kk.append(k)
        ee.append(min(g for g, q in zip(d["gaps"], d["phases"])
                      if abs(np.angle(np.exp(1j * (q - k)))) < 1e-4 and g > 0.1))
kk, ee = np.array(kk), np.array(ee)
J = 6
Am = np.cos(np.outer(kk / 2, np.arange(J + 1)))
cj, *_ = np.linalg.lstsq(Am, ee ** 2, rcond=None)
disp_rms = float(np.sqrt(np.mean((np.sqrt(Am @ cj) - ee) ** 2)))


def EA(p):
    return np.sqrt(np.sum(cj * np.cos(np.arange(J + 1) * p / 2)))


MA = float(EA(0.0).real)
E_l, ns_l, n_l = c["E"], c["ns"].astype(int), c["nidx"].astype(int)


def phases(mask):
    pp, dd = [], []
    for E2, ns, n in zip(E_l[mask], ns_l[mask], n_l[mask]):
        p = brentq(lambda q: 2 * EA(q).real - E2, 1e-6, np.pi)
        pp.append(p)
        dd.append(((2 * np.pi * n - p * ns / 2) / 2) % np.pi)
    return np.array(pp), np.array(dd)


def K2s(p, t, E=None):
    s = (2 * EA(p)) ** 2 if E is None else E ** 2
    return t[1] / (t[0] - s) + t[2] + t[3] * (s - 4 * MA ** 2)


def fit(mask):
    pp, dd = phases(mask)
    Ev = E_l[mask]

    def res(t):
        return np.arctan2(K2s(pp, t, Ev), pp) % np.pi - dd
    r = least_squares(res, [4.5, 1.4, 0.2, -0.2], xtol=1e-14, ftol=1e-14)
    t = r.x
    rms = float(np.sqrt(np.mean(res(t) ** 2)))
    Ecr = float(np.sqrt(t[0]))
    # slope d delta / dE at the crossing, numerically
    def dl(E):
        p = brentq(lambda q: 2 * EA(q).real - E, 1e-6, np.pi)
        return np.arctan2(K2s(p, t, E), p) % np.pi
    slope = (dl(Ecr + 1e-4) - dl(Ecr - 1e-4)) / 2e-4

    # S-matrix pole: cot(delta) = i  <=>  p - i K = 0, Im p < 0
    def F(x):
        p = x[0] + 1j * x[1]
        s = (2 * EA(p)) ** 2
        v = p - 1j * (t[1] / (t[0] - s) + t[2] + t[3] * (s - 4 * MA ** 2))
        return [v.real, v.imag]
    from scipy.optimize import fsolve
    x = fsolve(F, [1.45, -0.25], xtol=1e-13)
    Ep_ = 2 * EA(x[0] + 1j * x[1])
    return dict(n=int(mask.sum()), rms=rms, E_cross=Ecr, slope=float(slope),
                pole_re=float(Ep_.real), Gamma=float(-2 * Ep_.imag),
                residual=float(np.hypot(*F(x))))


Fd = dict(dispersion_rms=disp_rms, M=MA, n_band=len(kk))
print(f"  dispersion: {len(kk)} band levels, rms {disp_rms:.1e}, M = {MA:.6f}")
cuts = {"N_s>=14": ns_l >= 14, "N_s>=16": ns_l >= 16, "N_s>=12": ns_l >= 12}
for v in (14, 16, 18, 20, 22, 24):
    cuts[f"drop {v}"] = (ns_l >= 14) & (ns_l != v)
for name, m in cuts.items():
    Fd[name] = fit(m)
    r = Fd[name]
    print(f"  K2s {name:8s} N={r['n']:2d} rms={r['rms']:.4f}  delta=pi/2 at "
          f"{r['E_cross']:.4f}  slope {r['slope']:.3f}  pole {r['pole_re']:.4f} "
          f"- i {r['Gamma']/2:.4f}  (Gamma {r['Gamma']:.4f})")
prim = Fd["N_s>=14"]
Fd["cut_spread"] = dict(
    E_cross=max(abs(Fd[k]["E_cross"] - prim["E_cross"]) for k in cuts),
    pole_re=max(abs(Fd[k]["pole_re"] - prim["pole_re"]) for k in cuts),
    Gamma=max(abs(Fd[k]["Gamma"] - prim["Gamma"]) for k in cuts),
    slope=max(abs(Fd[k]["slope"] - prim["slope"]) for k in cuts))
print(f"  spread over volume cuts (this form only): {Fd['cut_spread']}")
out["F_resonance"] = Fd
out["F_keys"] = list(c.files)
json.dump(out, open("data/round2_verify_numbers.json", "w"), indent=1, default=float)
print("\nwrote data/round2_verify_numbers.json")
