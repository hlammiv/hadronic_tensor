"""Round-3 verifier for the findings ere_analytic, mstar_levinson and
resonance_tower (REVIEW_ROUND2 "Still open" items 4, 5, 7, 11, 13, 14, 17).

Every level used here comes from an exact diagonalization that shares no
code with htensor/ or the round-2/round-3 scripts
(scripts/round3_verify_ed.py, run by scripts/round3_verify_levels.py ->
data/round3_verify_scattering_levels.npz).  The files of the findings are
read only for comparison (and, for item 17, for the cached residues and the
N_s = 24 levels, which were not recomputed).

Sections
  A  levels and (R, S) labels against data/round2_mstar.json,
     data/round3_ere_xcheck.json (N_s = 22), data/round3_resonance_tower.npz
  B  production couplings: dispersion, inversion, level counting
  C  scattering length, effective range, zero of delta
  D  rational / AAA fits: poles of p tan(delta); continuation to M*_+, to
     M'(0) and above the band; N_s = 22 out of sample
  E  top edge of the band, M*_+ finite-volume coefficient, Weinberg numbers,
     decay rates of M'(0), M*_-, M; Hellmann-Feynman content at N_s = 16
  F  Chai couplings: thresholds, phases, pole of the broad resonance,
     narrow resonance with and without N_x = 7, 8
  G  two-domain-wall model
  H  item 17: marker scatter

  OMP_NUM_THREADS=4 .venv/bin/python scripts/round3_verify_levels.py
  OMP_NUM_THREADS=4 .venv/bin/python scripts/round3_verify_scattering.py
"""
import json
import os
import sys
import warnings

import numpy as np
from scipy.interpolate import AAA
from scipy.optimize import brentq, fsolve, least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from round3_verify_common import Disp, band_points, load          # noqa: E402
from round3_verify_ed import Ring, group_images, sector_basis      # noqa: E402

warnings.filterwarnings("ignore")
OUT = {}


def wrap(d):
    return (d + np.pi / 2) % np.pi - np.pi / 2


def ratfit(sv, yv, resfun, m, n):
    """[m/n] rational fit y = P(s)/Q(s), Q(0) = 1, minimizing resfun(model)."""
    A = np.hstack([sv[:, None] ** np.arange(m + 1),
                   -yv[:, None] * sv[:, None] ** np.arange(1, n + 1)])
    c0, *_ = np.linalg.lstsq(A, yv, rcond=None)

    def R(c, z):
        num = np.polyval(c[:m + 1][::-1], z)
        return num / (1 + z * np.polyval(c[m + 1:][::-1], z)) if n else num
    o = least_squares(lambda c: resfun(R(c, sv)), c0, xtol=1e-15, ftol=1e-15,
                      gtol=1e-15, max_nfev=8000)
    c = o.x
    num = c[:m + 1][::-1]
    den = np.concatenate([c[m + 1:][::-1], [1.0]])
    return (lambda z: R(c, z)), num, den, float(np.sqrt(np.mean(o.fun ** 2))), float(np.abs(o.fun).max())


# =========================================================== A. levels
print("[A] independent levels against the stored ones")
P = load("prod")
C = load("chai")
ms = json.load(open("data/round2_mstar.json"))
worst = 0.0
for ns in (8, 10, 12, 14, 16, 18, 20):
    for x in ms["symmetry"][str(ns)]["P0_levels"]:
        key = f"ns{ns}_R{round(x['R']):+d}_S{round(x['S']):+d}"
        if key in P and x["gap"] < P[key][-1] - 1e-6:
            worst = max(worst, np.min(np.abs(P[key] - x["gap"])))
xc = json.load(open("data/round3_ere_xcheck.json"))
all22 = np.concatenate([P[k] for k in P if k.startswith("ns22_R")])
w22 = max(np.min(np.abs(all22 - g)) for g in xc["ns22"]["gaps"])
pp22 = P["ns22_R+1_S+1"]
z3 = np.load("data/round3_resonance_tower.npz")
wch = 0.0
for ns in (14, 16, 18, 20, 22):
    lv = z3[f"lev_ns{ns}"]
    mine = C[f"ns{ns}_R+1_S+1"]
    th = lv[(np.round(lv[:, 1]) == 1) & (np.round(lv[:, 2]) == 1)][:, 0]
    wch = max(wch, max(np.min(np.abs(mine - e)) for e in th if e < mine[-1] - 1e-6))
print(f"    production N_s = 8..20, every labelled level: max |dE| {worst:.1e}")
print(f"    production N_s = 22, their 36 gaps: max |dE| {w22:.1e}")
print(f"    Chai couplings N_s = 14..22, (+,+): max |dE| {wch:.1e}")
OUT["A"] = dict(prod_max_dE=float(worst), prod_ns22_max_dE=float(w22), chai_max_dE=float(wch))

# ============================================== B. production: inversion
print("\n[B] production couplings: dispersion, inversion, counting")
xs, Es = band_points(P, (14, 16, 18, 20, 22))
D = Disp(xs, Es, 12)
M, MP = float(D(0.0)), float(D(np.pi))
Eim = lambda y: float(np.cosh(y * D.m) @ D.c)                       # noqa: E731
Etp = lambda y: float(((-1.0) ** D.m * np.cosh(y * D.m)) @ D.c)     # noqa: E731
dEim = lambda y: float((D.m * np.sinh(y * D.m)) @ D.c)              # noqa: E731
decay = np.log(abs(D.c[2] / D.c[9])) / 7
print(f"    {len(xs)} band points, 12 cosines, max residual {D.resid:.1e}; "
      f"2M = {2 * M:.6f}, top = {2 * MP:.6f}; dE/dx > 0 on (0, pi): "
      f"{bool(D.d(np.linspace(0.01, 3.13, 400)).min() > 0)}")
print(f"    cosine coefficients fall as exp(-{decay:.2f} n) (n = 2..9): E(x) "
      f"analytic for |Im x| < about {decay:.1f}; the pole pair needs 0.57")
rows, count, outside = [], {}, {}
for ns in (8, 10, 12, 14, 16, 18, 20, 22):
    w = P[f"ns{ns}_R+1_S+1"]
    nx = ns // 2
    inb = w[(w > 2 * M + 1e-9) & (w < 2 * MP - 1e-9)]
    count[ns] = len(inb)
    outside[ns] = w[(w > 3.5) & (w < 7.2) & ~((w > 2 * M) & (w < 2 * MP))]
    for j, E in enumerate(inb, 1):
        x = brentq(lambda t: 2 * D(t) - E, 1e-9, np.pi - 1e-9)
        rows.append((ns, j, E, 2 * x, np.pi * j - x * nx))
rows = np.array(rows)
NS, J, EE, PM, DL = rows.T
for ns in count:
    print(f"    N_s = {ns:2d}: N_in = {count[ns]} (N_x - 2 = {ns // 2 - 2}); (+,+) "
          f"outside the band, 3.5 < E < 7.2: {np.round(outside[ns], 5)}")
OUT["B"] = dict(twoM=2 * M, top=2 * MP, N_in={str(k): v for k, v in count.items()},
                outside={str(k): v.tolist() for k, v in outside.items()},
                cos_decay_rate=float(decay))
S = PM ** 2
G = PM * np.tan(DL)
X = np.cos(PM / 2)
F = np.sin(PM / 2) * np.tan(DL)
s34 = (NS >= 10) & (NS <= 20)
s43 = NS >= 10

# ================================ C. scattering length, range, the zero
print("\n[C] a, r, zero of delta")
avals = []
for pmax in (1.3, 1.6, 2.0, 2.7, 3.2):
    for deg in (2, 3, 4, 5, 6):
        sel = (PM < pmax) & s34
        if sel.sum() < deg + 3:
            continue
        c = np.polyfit(S[sel], G[sel], deg)
        rms = np.sqrt(np.mean(wrap(np.arctan2(np.polyval(c, S[sel]), PM[sel]) - DL[sel]) ** 2))
        if rms < 1e-4:
            avals.append((pmax, deg, int(sel.sum()), rms, 1 / c[-1], 2 * c[-2]))
avals = np.array(avals)
print(f"    {len(avals)} polynomial fits with rms < 1e-4 rad (N_s = 10..20): a = "
      f"{avals[:, 4].min():.5f} .. {avals[:, 4].max():.5f} (median {np.median(avals[:, 4]):.5f}), "
      f"r = {avals[:, 5].min():.4f} .. {avals[:, 5].max():.4f}")
sel = (PM < 1.6) & s34
c3 = np.polyfit(S[sel], G[sel], 3)
rms3 = np.sqrt(np.mean(wrap(np.arctan2(np.polyval(c3, S[sel]), PM[sel]) - DL[sel]) ** 2))
sel8 = (PM < 1.6) & (NS <= 20)
c38 = np.polyfit(S[sel8], G[sel8], 3)
rms38 = np.sqrt(np.mean(wrap(np.arctan2(np.polyval(c38, S[sel8]), PM[sel8]) - DL[sel8]) ** 2))
print(f"    cubic, p < 1.6: N_s >= 10 ({sel.sum()} levels) a = {1 / c3[-1]:.5f}, rms {rms3:.1e}; "
      f"with the N_s = 8 level ({sel8.sum()}) a = {1 / c38[-1]:.5f}, rms {rms38:.1e}")
o = np.argsort(PM[s43])
pp, dd = PM[s43][o], DL[s43][o]
i0 = np.searchsorted(-dd, 0)
p0s = []
for wdt in (2, 3, 4):
    cc = np.polyfit(pp[i0 - wdt:i0 + wdt], dd[i0 - wdt:i0 + wdt], min(2 * wdt - 1, 5))
    r = np.roots(cc)
    r = r[abs(r.imag) < 1e-9].real
    p0s.append(float(r[(r > pp[i0 - wdt]) & (r < pp[i0 + wdt - 1])][0]))
p0 = float(np.mean(p0s))
print(f"    zero of delta (local interpolation, 4/6/8 points): {np.round(p0s, 5)}; "
      f"E = {2 * float(D(p0 / 2)):.5f}; p0^2 = {p0 ** 2:.4f}")
a_, r_ = 1 / c3[-1], 2 * c3[-2]
print(f"    sqrt(-2/(a r)) = {np.sqrt(-2 / (a_ * r_)):.4f}; ratio p0 / that = "
      f"{p0 / np.sqrt(-2 / (a_ * r_)):.4f}")
OUT["C"] = dict(a_range=[float(avals[:, 4].min()), float(avals[:, 4].max())],
                r_range=[float(avals[:, 5].min()), float(avals[:, 5].max())],
                a_cubic_p16=float(a_), r_cubic_p16=float(r_), rms_cubic=float(rms3),
                rms_cubic_with_ns8=float(rms38), p0=p0, E0=2 * float(D(p0 / 2)),
                ratio=float(p0 / np.sqrt(-2 / (a_ * r_))))

# ========================= D. rational fits in x = cos(p/2); continuation
print("\n[D] rational fits of F(x) = sin(p/2) tan(delta), x = cos(p/2)")
MST = float(P["ns22_R+1_S+1"][2])
KAP = 2 * brentq(lambda y: 2 * Eim(y) - MST, 0.1, 2.0)
KMP = 2 * brentq(lambda y: 2 * Eim(y) - MP, 0.5, 2.4)
Dfit = {}
for tag, sel in (("34 (N_s 10..20)", s34), ("43 (N_s 10..22)", s43), ("N_s 12..22", NS >= 12)):
    for (m, n) in ((5, 4), (6, 4), (5, 5), (6, 5)):
        res = lambda Fm, sel=sel: wrap(np.arctan2(Fm, np.sin(PM[sel] / 2)) - DL[sel])  # noqa: E731
        Rf, num, den, rms, mx = ratfit(X[sel], F[sel], res, m, n)
        pl = np.roots(den)
        cp = pl[pl.imag > 0.05]
        zr = np.roots(num)
        cz = zr[zr.imag > 0.05]
        q = np.arccos(cp[0]) if len(cp) else np.nan
        a_fit = 1 / (2 * Rf(1.0))
        Gst = KAP * Rf(np.cosh(KAP / 2)) / np.sinh(KAP / 2)
        Gmp = KMP * Rf(np.cosh(KMP / 2)) / np.sinh(KMP / 2)
        tt = np.linspace(1.0001, 4, 4000)
        gv = Rf(tt) - np.sqrt(tt * tt - 1)
        Eb = [2 * Eim(np.arccosh(brentq(lambda t: Rf(t) - np.sqrt(t * t - 1), tt[i], tt[i + 1])))
              for i in range(len(tt) - 1) if gv[i] * gv[i + 1] < 0 and abs(gv[i]) < 5]
        tt = np.linspace(1.00001, 3, 6000)
        gv = Rf(-tt) + np.sqrt(tt * tt - 1)
        Ea = [2 * Etp(np.arccosh(brentq(lambda t: Rf(-t) + np.sqrt(t * t - 1), tt[i], tt[i + 1])))
              for i in range(len(tt) - 1) if gv[i] * gv[i + 1] < 0 and abs(gv[i]) < 5]
        # S-matrix pole: tan(delta) = -i, F(cos q) = -i sin q
        def g(v, Rf=Rf):
            qq = v[0] + 1j * v[1]
            f = Rf(np.cos(qq)) + 1j * np.sin(qq)
            return [f.real, f.imag]
        v, _, ier, _ = fsolve(g, (1.63, -0.57), full_output=True, xtol=1e-13)
        qS = v[0] + 1j * v[1]
        ES = 2 * complex(np.cos(qS * D.m) @ D.c)
        key = f"{tag} [{m}/{n}]"
        Dfit[key] = dict(rms=rms, a=float(a_fit), pole_x=[complex(z).real for z in cp[:1]] + [complex(z).imag for z in cp[:1]],
                         G_at_Mstar=float(Gst), G_at_Mprime=float(Gmp), E_below=Eb, E_above=Ea)
        s_pole = (2 * q) ** 2 if len(cp) else np.nan
        print(f"    {key:22s} rms {rms:.1e} a {a_fit:.5f} pole x = {np.round(cp, 3)} zero {np.round(cz, 3)} "
              f"p^2 = {np.round(s_pole, 2)} | G(-k*^2) {Gst:.4f}/{KAP:.4f}  G(-kM'^2) {Gmp:.3f}/{KMP:.3f} "
              f"| poles E {np.round(Eb, 4)} {np.round(Ea, 5)} | S pole p {2 * qS:.3f} E {ES:.3f}")
OUT["D"] = dict(fits=Dfit, kappa_Mstar=KAP, kappa_Mprime=KMP)
for tag, sel in (("34", s34), ("43", s43)):
    o = np.argsort(X[sel])
    for tol in (1e-4, 1e-5, 1e-6):
        r = AAA(X[sel][o], F[sel][o], rtol=tol)
        pl = r.poles()
        print(f"    AAA {tag} rtol {tol:.0e}: {len(r.support_points)} support points, complex "
              f"poles {np.round(pl[pl.imag > 0.05], 3)}")
# N_s = 22 out of sample from the [5/4] fit to N_s = 10..20
res = lambda Fm: wrap(np.arctan2(Fm, np.sin(PM[s34] / 2)) - DL[s34])  # noqa: E731
Rf, *_ = ratfit(X[s34], F[s34], res, 5, 4)
dE = []
for j, E in zip(J[NS == 22], EE[NS == 22]):
    f = lambda p, j=j: np.arctan2(Rf(np.cos(p / 2)), np.sin(p / 2)) - (np.pi * j - p * 11 / 2)  # noqa: E731
    pg = PM[(NS == 22) & (J == j)][0]
    g = lambda p: wrap(f(p))                                         # noqa: E731
    pr = brentq(g, pg - 0.02, pg + 0.02)
    dE.append(2 * float(D(pr / 2)) - E)
print(f"    N_s = 22 (labels now known: all nine are (+,+)), predicted from N_s <= 20: "
      f"E_pred - E_ED = {np.array2string(np.array(dE), precision=1)}")
OUT["D"]["ns22_dE"] = [float(x) for x in dE]

# =================== E. band top, M*_+ coefficient, Weinberg, decay rates
print("\n[E] band top, M*_+, M'(0)")
ETOP = 2 * MP
pts = []
for ns in (10, 12, 14, 16, 18, 20, 22):
    w = P[f"ns{ns}_R+1_S+1"]
    ea = w[(w > ETOP) & (w < 6.6)][0]
    kp = 2 * brentq(lambda t: 2 * Etp(t) - ea, 1e-6, 1.0)
    pts.append((ns, -kp ** 2, kp * np.tanh(kp * ns / 4), ea - ETOP))
pts = np.array(pts)
PT = 2 * np.pi - PM
GT = PT * np.tan(-DL)
ib = np.c_[NS, PT ** 2, GT][(PT < 1.3) & (NS >= 10)]
print(f"    level above the top, E - E_top by N_s: {np.round(pts[:, 3], 5)}")
print(f"    highest in-band levels: N_s, p'^2, G_top: {np.round(ib[np.argsort(ib[:, 1])], 4).tolist()}")
gt = []
for nmin in (12, 14, 16):
    for deg in (2, 3):
        a = pts[pts[:, 0] >= nmin]
        b = ib[ib[:, 0] >= nmin]
        Sv, Gv = np.r_[a[:, 1], b[:, 1]], np.r_[a[:, 2], b[:, 2]]
        if len(Sv) < deg + 2:
            continue
        c = np.polyfit(Sv, Gv, deg)
        kinf = brentq(lambda k: np.polyval(c, -k * k) - k, 0.01, 0.5)
        gt.append((c[-1], kinf, 2 * Etp(kinf / 2) - ETOP))
gt = np.array(gt)
print(f"    G_top(0) = {gt[:, 0].min():.4f} .. {gt[:, 0].max():.4f}; kappa'_inf = "
      f"{gt[:, 1].min():.4f} .. {gt[:, 1].max():.4f}; E_inf - E_top = "
      f"{gt[:, 2].min():.5f} .. {gt[:, 2].max():.5f}")
i22 = (NS == 22) & (J == 9)
print(f"    N_s = 22 highest in-band level: delta = {DL[i22][0]:.5f} = {DL[i22][0] / np.pi:.4f} pi "
      f"(below -pi: the phase passes -pi inside the band)")
Cs = [-(P[f"ns{n}_R+1_S+1"][2] - MST) * np.exp(KAP * n / 2) for n in (10, 12, 14, 16)]
dEdk = dEim(KAP / 2)
ratio = Cs[2] / (2 * KAP * abs(dEdk))
g1p = (1 / ratio - 1) / (2 * KAP)
print(f"    M*_+: kappa = {KAP:.5f}; C (N_x = 5..8) = {np.round(Cs, 3)}; 1/(1 + 2 kappa G') = "
      f"C/(2 kappa |dE/dkappa|) = {ratio:.3f}; G'(pole) = {g1p:.4f}")
zs = dict(a_kappa=a_ * KAP, Z_from_a_kappa=(2 * a_ * KAP - 2) / (a_ * KAP - 2),
          Z_threshold_slope=1 - 1 / (1 + KAP * r_), Z_pole=1 - ratio)
print(f"    a kappa = {zs['a_kappa']:.3f}; formal Z: {zs['Z_from_a_kappa']:.1f} (a kappa), "
      f"{zs['Z_threshold_slope']:.2f} (threshold slope), {zs['Z_pole']:.2f} (pole residue)")
rates = {}
for lab, idx, key in (("M'(0)", 1, "R+1_S+1"), ("M*_-", 1, "R-1_S-1"), ("M", 0, "R-1_S-1")):
    e = np.array([P[f"ns{n}_{key}"][idx] for n in (8, 10, 12, 14, 16, 18)])
    d = np.diff(e)
    rates[lab] = np.log(np.abs(d[:-1] / d[1:]))
    print(f"    {lab}: finite-volume decay rates per spatial site {np.round(rates[lab], 3)}")
MM_ = float(P["ns22_R-1_S-1"][1])
km = 2 * brentq(lambda t: Eim(t) + Etp(t) - MM_, 0.1, 2.4)
print(f"    binding momenta from the continued dispersion: M'(0) -> MM {KMP:.4f}; "
      f"M*_- -> MM' {km:.4f}")
OUT["E"] = dict(G_top0=[float(gt[:, 0].min()), float(gt[:, 0].max())],
                kappa_top=[float(gt[:, 1].min()), float(gt[:, 1].max())],
                Einf_minus_Etop=[float(gt[:, 2].min()), float(gt[:, 2].max())],
                delta_top_ns22=float(DL[i22][0]), C_Mstar=[float(x) for x in Cs],
                residue_ratio=float(ratio), Gprime_pole=float(g1p), **{k: float(v) for k, v in zs.items()},
                rates={k: v.tolist() for k, v in rates.items()}, kappa_Mstar_minus=float(km))
# sign of the residue at the two sub-threshold poles: f(kappa) = kappa - G(-kappa^2)
# vanishes at both with f' = 1 + 2 kappa G' = 2 kappa |dE/dkappa| / C
Cp = [-(P[f"ns{n}_R+1_S+1"][1] - MP) * np.exp(KMP * n / 2) for n in (10, 12, 14)]
fp_star = 1 / ratio
fp_mp = 2 * KMP * abs(dEim(KMP / 2)) / float(np.mean(Cp))
print(f"    f'(kappa) = 1 + 2 kappa G' at the poles: M*_+ (s = {-KAP ** 2:.2f}) {fp_star:+.3f}; "
      f"M'(0) (s = {-KMP ** 2:.2f}, C = {np.mean(Cp):.1f}) {fp_mp:+.3f}")
print("    both positive: f = kappa - G(-kappa^2) cannot be continuous between two zeros "
      "of the same slope, so p tan(delta) has a singularity at "
      f"{-KMP ** 2:.2f} < p^2 < {-KAP ** 2:.2f}")
OUT["E"]["fprime_Mstar"] = float(fp_star)
OUT["E"]["fprime_Mprime"] = float(fp_mp)
OUT["E"]["C_Mprime"] = [float(x) for x in Cp]
# Hellmann-Feynman content, N_s = 16
ns = 16
ring = Ring(ns)
H, _ = ring.hamiltonian(0.7, 1.1, 1.3)
imgs = group_images(ring, True)
dm0 = (((-1.0) ** np.arange(ns))[:, None] * ring.bits).sum(axis=0)
dg2 = 0.5 * ring.e.sum(axis=0, dtype=np.int64)
hf = {}
ref = None
for (rho, sig) in ((1, 1), (-1, -1)):
    chars = np.array([sig ** k for k in range(ns)] + [rho * sig ** k for k in range(ns)], dtype=float)
    B = sector_basis(imgs, chars)
    w, v = np.linalg.eigh((B.T @ H @ B).toarray())
    V = B @ v[:, :14]
    a, b = (V * V * dm0[:, None]).sum(0), (V * V * dg2[:, None]).sum(0)
    if ref is None:
        ref = (w[0], a[0], b[0])
    for i in range(14):
        if 0 < w[i] - ref[0] < 7.2:
            hf[f"{w[i] - ref[0]:.4f}"] = (float(a[i] - ref[1]), float(b[i] - ref[2]))
print("    Hellmann-Feynman content at N_s = 16 (gap: fermion excitations dE/dm0, links dE/dg2):")
for k in sorted(hf, key=float):
    print(f"      {k}: {hf[k][0]:.3f}  {hf[k][1]:.3f}")
OUT["E"]["hellmann_feynman_ns16"] = hf

# =============================================== F. Chai couplings
print("\n[F] Chai couplings (0.1, 0.4, 1.0)")
xs, Es = band_points(C, (20, 22))
DC = Disp(xs, Es, 12)
Ec = lambda p: 2 * (np.cos(np.multiply.outer(p / 2, DC.m)) @ DC.c)   # noqa: E731
Mc, Mpc = float(DC(0.0)), float(C["ns22_R+1_S+1"][1])
Mppc = float(C["ns22_R-1_S-1"][1])
xmax = brentq(lambda t: DC.d(t), 1.5, 2.5)
g = np.linspace(-np.pi, np.pi, 721)
Eg = DC(np.abs(g))
thr3 = min((Eg[i] + Eg + DC(np.abs(((np.pi - a - g) + np.pi) % (2 * np.pi) - np.pi))).min()
           for i, a in enumerate(g))
print(f"    M = {Mc:.4f}, M' = {Mpc:.4f}, M'' = {Mppc:.4f}; 2M = {2 * Mc:.4f}; M + M'' = "
      f"{Mc + Mppc:.4f}; 2M' = {2 * Mpc:.4f}; band maximum E = {float(DC(xmax)):.4f} at x = {xmax:.3f}; "
      f"lowest three-meson threshold with S = +1 (total doubled-zone momentum pi): {thr3:.3f}")
r3 = json.load(open("data/round3_resonance_tower.json"))
their = np.c_[r3["phase_points"]["ns"], r3["phase_points"]["E"], r3["phase_points"]["delta_unwrapped"]]
E24 = their[their[:, 0] == 24][:, 1]
rc = []
for ns in (14, 16, 18, 20, 22, 24):
    w = C[f"ns{ns}_R+1_S+1"] if ns < 24 else E24          # N_s = 24 not recomputed
    inb = w[(w > 2 * Mc + 1e-9) & (w < 2 * Mpc - 1e-9)]
    for j, E in enumerate(inb, 1):
        x = brentq(lambda t: 2 * DC(t) - E, 1e-9, xmax)
        rc.append((ns, j, E, 2 * x, np.pi * j - x * ns / 2))
rc = np.array(rc)
rc = rc[np.argsort(rc[:, 2])]
cn, cj, cE, cp, cd = rc.T
dmax = max(abs(wrap(d - their[np.argmin(abs(their[:, 1] - e)), 2])) for e, d in zip(cE, cd))
print(f"    {len(rc)} elastic levels below 2M'; max |delta - theirs| = {dmax:.1e} rad")
cs = cp ** 2


def spoles(Rf, seeds):
    out = []
    for p0_ in seeds:
        def gg(v):
            pc = v[0] + 1j * v[1]
            f = pc - 1j * Rf(pc * pc)
            return [f.real, f.imag]
        v, _, ier, _ = fsolve(gg, p0_, full_output=True, xtol=1e-13)
        if ier == 1 and v[1] < -0.01 and 1.0 < v[0] < 3.0:
            e = complex(Ec(v[0] + 1j * v[1]))
            if not any(abs(e - q) < 1e-4 for q in out):
                out.append(e)
    return sorted(out, key=lambda z: z.real)


seeds = [(a, b) for a in np.arange(1.3, 2.7, 0.1) for b in (-0.05, -0.2, -0.4)]
FB = {}
for tag, sel, orders in (("16 levels, E < 2.265", cE < 2.265, ((2, 1), (3, 1), (2, 2), (3, 2))),
                         ("13 levels, own ED only", (cE < 2.265) & (cn <= 22), ((2, 1), (3, 1), (2, 2), (3, 2))),
                         ("19 levels, E < 2.36", cE < 2.36, ((3, 1), (2, 2), (3, 2))),
                         ("all N_x, E < 2.60", cE < 2.60, ((3, 2), (4, 2), (3, 3), (4, 3))),
                         ("N_x >= 9, E < 2.60", (cE < 2.60) & (cn >= 18), ((3, 2), (4, 2), (3, 3), (4, 3))),
                         ("N_x >= 9, E < 2.72", (cE < 2.72) & (cn >= 18), ((4, 3), (5, 3)))):
    for (m, n) in orders:
        res = lambda Gm, sel=sel: wrap(np.arctan2(Gm, cp[sel]) - cd[sel])   # noqa: E731
        Rf, _, _, rms, mx = ratfit(cs[sel], cp[sel] * np.tan(cd[sel]), res, m, n)
        pl = spoles(Rf, seeds)
        try:
            Ex = float(Ec(brentq(lambda t: 1 / Rf(t * t), 1.3, 1.6)))
        except ValueError:
            Ex = np.nan
        FB[f"{tag} [{m}/{n}]"] = dict(rms=rms, max=mx, poles=[[z.real, z.imag] for z in pl], crossing=Ex)
        print(f"    {tag:24s} [{m}/{n}] n = {int(sel.sum()):2d} rms {rms:.1e} max {mx:.1e} "
              f"S-matrix poles E = {np.round(pl, 4)} crossing {Ex:.4f}")
OUT["F"] = dict(M=Mc, Mp=Mpc, Mpp=Mppc, three_meson_S_even_threshold=float(thr3),
                band_max=float(DC(xmax)), fits=FB, max_delta_diff=float(dmax))

# ============================================ G. two-domain-wall model
print("\n[G] two domain walls, eps = sqrt(m0^2 + eta^2 sin^2 k), V = sigma r, odd r")
m0, g2, eta = 0.1, 0.4, 1.0


def two_wall(Ptot, sigma, rmax=301, nq=8192):
    q = 2 * np.pi * (np.arange(nq) + 0.5) / nq
    w = np.sqrt(m0 ** 2 + eta ** 2 * np.sin(Ptot / 2 + q) ** 2) \
        + np.sqrt(m0 ** 2 + eta ** 2 * np.sin(Ptot / 2 - q) ** 2)
    r = np.arange(1, rmax + 1, 2)
    dm, dp = np.abs(r[:, None] - r[None, :]), r[:, None] + r[None, :]
    ud = np.unique(np.r_[dm.ravel(), dp.ravel()])
    fv = np.zeros(ud.max() + 1)
    fv[ud] = (w[None, :] * np.cos(ud[:, None] * q[None, :])).mean(axis=1)
    return np.linalg.eigvalsh(fv[dm] - fv[dp] + np.diag(sigma * r))[:3]


sbar = (m0 ** 2 / (m0 ** 2 + eta ** 2)) ** 0.125
N = 600
h = np.diag(m0 * (-1.0) ** np.arange(N))
for i in range(N):
    h[i, (i + 1) % N] = h[(i + 1) % N, i] = eta / 2
_, v = np.linalg.eigh(h)
Cm = v[:, :N // 2] @ v[:, :N // 2].T
idx = np.arange(1, 121)
sb_num = float(np.sqrt(abs(np.linalg.det(np.eye(120) - 2 * Cm[np.ix_(idx, idx)]))))
print(f"    sbar: closed form {sbar:.6f}, determinant on 120 sites {sb_num:.6f}")
obs = np.array([0.8589, 1.4062, 1.9412, 2.157, 2.503])
GM = {}
for tag, sig in (("g2 sbar", g2 * sbar), ("static slope 0.200", 0.2), ("bare g2", 0.4)):
    o_, e_ = two_wall(np.pi, sig), two_wall(0.0, sig)
    mod = np.array([o_[0], e_[0], o_[1], e_[1], e_[2]])
    d = mod - obs
    GM[tag] = dict(sigma=sig, S_odd=o_.tolist(), S_even=e_.tolist(), rms=float(np.sqrt(np.mean(d ** 2))),
                   max=float(abs(d).max()))
    print(f"    sigma = {sig:.4f} ({tag}): S-odd {np.round(o_, 3)} S-even {np.round(e_, 3)}; against "
          f"M, M', M'', 2.157, 2.503: rms {GM[tag]['rms']:.3f}, max {GM[tag]['max']:.3f}; third S-odd "
          f"member predicted at {o_[2]:.3f}")
OUT["G"] = dict(sbar=sbar, sbar_numeric=sb_num, models=GM)

# ======================================================== H. item 17
print("\n[H] item 17: scatter of the Lellouch-Luscher markers (cached residues)")
fig = r3["figure"]["points"]
Ef, resd = np.array(fig["E"]), np.array(fig["residue"])
cch = np.load("data/factorization_cgkA.npz")


def scatter(Ev, Fv, deg):
    cc = np.polyfit(Ev - 2.0, Fv, deg)
    r = Fv / np.polyval(cc, Ev - 2.0) - 1
    return float(np.sqrt(np.mean(r ** 2))), float(abs(r).max())


Hh = {}
for tag, sel, (m, n) in (("16 levels", cE < 2.265, (3, 2)), ("19 levels", cE < 2.36, (3, 2))):
    res = lambda Gm, sel=sel: wrap(np.arctan2(Gm, cp[sel]) - cd[sel])   # noqa: E731
    Rf, *_ = ratfit(cs[sel], cp[sel] * np.tan(cd[sel]), res, m, n)
    dfun = lambda p: np.arctan2(Rf(p * p), p)                           # noqa: E731
    Fv = []
    for e, n_, p_ in zip(cE[sel], cn[sel], cp[sel]):
        k = np.argmin(abs(Ef - e))
        dEdp = float(DC.d(p_ / 2))
        ddp = (dfun(p_ + 1e-4) - dfun(p_ - 1e-4)) / 2e-4
        rho = (n_ / 2) / dEdp / (2 * np.pi) + ddp / dEdp / np.pi
        Fv.append(resd[k] * rho / (n_ / 2))
    Fv = np.array(Fv)
    Hh[tag] = dict(quartic=scatter(cE[sel], Fv, 4), sextic=scatter(cE[sel], Fv, 6))
    print(f"    {tag}: rms (max) about a quartic {Hh[tag]['quartic'][0]:.3f} ({Hh[tag]['quartic'][1]:.3f}), "
          f"about a sextic {Hh[tag]['sextic'][0]:.3f} ({Hh[tag]['sextic'][1]:.3f})")
mk = cch["ns"] >= 14
Hh["cached 16"] = dict(quartic=scatter(cch["E"][mk], cch["F2"][mk], 4), sextic=scatter(cch["E"][mk], cch["F2"][mk], 6))
print(f"    cached markers: quartic {Hh['cached 16']['quartic'][0]:.3f}, sextic {Hh['cached 16']['sextic'][0]:.3f}")
OUT["H"] = Hh

json.dump(OUT, open("data/round3_verify_scattering.json", "w"), indent=1, default=float)
print("\nwrote data/round3_verify_scattering.json")
