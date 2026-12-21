"""Round 3: analytic structure of the elastic phase shift at the production
couplings (REVIEW_ROUND2 "Still open" items 4, 11, 14).

Reads only:
  data/round2_ere.npz            refined one-meson dispersion points, 16 levels
  data/round2_mstar.json         (R, S)-tagged P = 0 levels, N_s = 8..20;
                                 M*_+ infinite-volume energy
  data/round2_verify_skeptic.json  the N_s = 22 lowest elastic level
                                 (out-of-sample point)
Writes data/round3_ere_analytic.json, data/round3_ere_analytic.npz.

Conventions.  p is the relative momentum per physical site (unit cell),
q = p/2 the momentum per staggered site, s = p^2, x = cos q.  The even-channel
phase is defined by psi(r) -> cos(p|r| + delta), so that
p N_x + 2 delta = 2 pi n; generic threshold value delta(0) = pi/2 mod pi.
G(s) = p tan(delta) (Barlette, Leite, Adhikari, Eur. J. Phys. 21, 435, Eq. 30)
and F(x) = sin(q) tan(delta), the lattice counterpart, which is regular at both
edges of the two-meson band (q = 0 and q = pi).

Sections
  A  levels: the 16 below E_MM' = 6.030, the 18 (N_s >= 10) above it, the
     N_s = 22 level; unwrapping; level count per volume
  B  polynomial fits of G(s), windows up to the first pole
  C  rational [m/n] fits of G(s) and of F(x): zeros, poles, residues,
     leave-one-volume-out error, stability
  D  AAA rational approximation as an independent pole/zero finder
  E  Taylor coefficients of G(s) and ratio estimate of the radius
  F  model forms: hard core, square well/barrier, core + shell (continuum
     kinematics); lattice two-meson model with the measured dispersion,
     exclusion and short-range terms
  K  left-hand scales in consistent units; zero of delta from the threshold
     coefficients; sensitivity of the fits to a left-hand pole term
  G  candidate scales against the located singularities
  H  scattering length: all determinations; N_s = 22 out-of-sample test
  I  finite-volume residuals by volume

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_ere_analytic.py
"""
import json
import warnings

import numpy as np
from scipy.interpolate import AAA, CubicSpline
from scipy.optimize import brentq, least_squares

warnings.filterwarnings("ignore")
OUT = {}
NCOS = 12
E_MMP = 6.0304

# ------------------------------------------------------------ dispersion
d2 = np.load("data/round2_ere.npz")
kk, ee = d2["prod_disp_k"], d2["prod_disp_E"]
A_ = np.cos(np.outer(kk / 2, np.arange(NCOS)))
CC, *_ = np.linalg.lstsq(A_, ee, rcond=None)
MM = np.arange(NCOS)


def Eq(q):
    """one-meson energy at staggered-site momentum q (q = k/2)."""
    return float(np.cos(q * MM) @ CC)


def Eq_im(kap):
    """one-meson energy at q = i kap."""
    return float(np.cosh(kap * MM) @ CC)


M1, MTOP = Eq(0.0), Eq(np.pi)
TWO_M, BAND_TOP, BAND_PI = 2 * M1, 2 * MTOP, 2 * Eq(np.pi / 2)
print(f"dispersion: {len(kk)} points, max resid "
      f"{np.abs(A_ @ CC - ee).max():.1e}; 2M = {TWO_M:.6f}, 2E(p=pi) = "
      f"{BAND_PI:.6f}, band top 2M' = {BAND_TOP:.6f}")
OUT["dispersion"] = dict(cos_coeffs=[float(c) for c in CC], twoM=TWO_M,
                         twoE_at_p_pi=BAND_PI, band_top=BAND_TOP,
                         max_residual=float(np.abs(A_ @ CC - ee).max()))


def invert(E2, L):
    q = brentq(lambda t: 2 * Eq(t) - E2, 1e-9, np.pi - 1e-9)
    p = 2 * q
    dl = (-p * L / 2 + np.pi / 2) % np.pi - np.pi / 2
    return p, dl


# ---------------------------------------------------------------- A. levels
ms = json.load(open("data/round2_mstar.json"))
sk = json.load(open("data/round2_verify_skeptic.json"))
MSTAR = float(ms["fv"]["plus"]["E_inf"])
rows = []
count = {}
outside = {}
for ns_s, v in ms["symmetry"].items():
    ns = int(ns_s)
    L = ns // 2
    inband = [x["gap"] for x in v["P0_levels"]
              if x["R"] > 0 and x["S"] > 0 and TWO_M < x["gap"] < BAND_TOP]
    outside[ns] = [x["gap"] for x in v["P0_levels"]
                   if x["R"] > 0 and x["S"] > 0 and x["gap"] > 3.5
                   and not (TWO_M < x["gap"] < BAND_TOP) and x["gap"] < 7.2]
    count[ns] = len(inband)
    for g in inband:
        p, dl = invert(g, L)
        rows.append((ns, g, p, dl))
E22 = float(sk["D_oos_ns22"]["E2_n0"])
p22, d22 = invert(E22, 11)
rows.append((22, E22, p22, d22))
rows = np.array(sorted(rows, key=lambda r: r[2]))
NS, EE, P, DF = rows[:, 0].astype(int), rows[:, 1], rows[:, 2], rows[:, 3]
# unwrap along p using volumes >= 10 only (N_s = 8 is flagged, see below)
DU = DF.copy()
good = NS >= 10
idx = np.where(good)[0]
for a, b in zip(idx[:-1], idx[1:]):
    while DU[b] - DU[a] > np.pi / 2:
        DU[b] -= np.pi
    while DU[b] - DU[a] < -np.pi / 2:
        DU[b] += np.pi
for i in np.where(~good)[0]:
    j = idx[np.argmin(np.abs(P[idx] - P[i]))]
    DU[i] = DF[i] + np.pi * np.round((DU[j] - DF[i]) / np.pi)
S = P ** 2
Qs = P / 2
X = np.cos(Qs)
below = EE < E_MMP
SEL16 = below & (NS <= 20)                     # the paper's 16 levels
SEL34 = (NS >= 10) & (NS <= 20) | (SEL16)      # 16 + 18 above (N_s >= 10)
SEL34 &= ~((NS == 8) & ~below)
ABOVE18 = SEL34 & ~below
IS22 = NS == 22
print(f"\n[A] levels: {SEL16.sum()} below E_MM', {ABOVE18.sum()} above "
      f"(N_s >= 10), 1 at N_s = 22; N_s = 8 levels above 6.03 not used: "
      f"{int(((NS == 8) & ~below).sum())}")
ref16 = d2["prod_ref"]
dev = np.abs(np.sort(P[SEL16]) - np.sort(ref16[:, 2])).max()
print(f"    16 levels against data/round2_ere.npz prod_ref: max |dp| = "
      f"{dev:.1e}")
print("    in-band (+,+) levels per volume, against N_x - 2 and the free "
      "count N_x + 1 (edges included):")
for ns in sorted(count):
    print(f"      N_s = {ns:2d}: {count[ns]} in band (N_x - 2 = "
          f"{ns//2 - 2}); (+,+) levels outside the band in (3.5, 7.2): "
          f"{np.round(outside[ns], 4)}")
print("    ns   E2        p        delta(unwrapped)   G = p tan(delta)")
for n_, e_, p_, d_ in zip(NS, EE, P, DU):
    tag = "" if n_ != 8 or e_ < E_MMP else "   (N_s = 8, not used)"
    tag = "   (out of sample)" if n_ == 22 else tag
    print(f"    {n_:2d}  {e_:.6f}  {p_:.5f}  {d_:+.5f}   "
          f"{p_*np.tan(d_):+.5f}{tag}")
OUT["A_levels"] = dict(
    columns="ns, E2, p, delta_unwrapped, used_in_34",
    points=[[int(n_), float(e_), float(p_), float(d_), bool(u_)]
            for n_, e_, p_, d_, u_ in zip(NS, EE, P, DU, SEL34)],
    n_below=int(SEL16.sum()), n_above_ns_ge_10=int(ABOVE18.sum()),
    inband_count_per_volume={str(k): int(v) for k, v in count.items()},
    outside_levels={str(k): [float(x) for x in v] for k, v in outside.items()},
    max_dp_vs_round2=float(dev), ns22=dict(E2=E22, p=p22, delta=d22))


def wrap(r):
    return (r + np.pi / 2) % np.pi - np.pi / 2


# local crossings of delta through 0, -pi/2, -pi (no global form)
def local_cross(target, sel):
    p_, d_ = P[sel], DU[sel] - target
    i = np.where((d_[:-1] > 0) & (d_[1:] <= 0))[0][0]
    out = []
    for w in (1, 2, 3):
        sl = slice(max(i - w + 1, 0), i + w + 1)
        co = np.polyfit(p_[sl], d_[sl], len(p_[sl]) - 1)
        rt = [r.real for r in np.roots(co)
              if abs(r.imag) < 1e-9 and p_[i] <= r.real <= p_[i + 1]]
        out.append(rt[0])
    return out, (p_[i], p_[i + 1])


LC = {}
print("\n    local polynomial crossings (2, 4, 6 nearest levels), N_s >= 10:")
for name, t in (("delta=0", 0.0), ("delta=-pi/2", -np.pi / 2),
                ("delta=-pi", -np.pi)):
    try:
        v, br = local_cross(t, SEL34)
        Ev = [2 * Eq(x / 2) for x in v]
        LC[name] = dict(p=[float(x) for x in v], E=[float(x) for x in Ev],
                        bracket=[float(br[0]), float(br[1])])
        print(f"      {name:12s} p = {np.round(v, 4)}  E = {np.round(Ev, 4)}"
              f"  bracket p = ({br[0]:.3f}, {br[1]:.3f})")
    except IndexError:
        LC[name] = None
        print(f"      {name:12s} not bracketed by the levels")
OUT["A_local_crossings"] = LC

# ----------------------------------------------------- B. polynomial fits
print("\n[B] polynomial fits of G(s) = p tan(delta), s = p^2")
G = P * np.tan(DU)
B = {}
print("  p_max  n  deg   a         b=G'(0)    rms(G)    rms(delta)  zero p0")
for pmax in (0.8, 1.2, 1.6, 2.0, 2.7, 3.2, 3.6):
    m = SEL34 & (P < pmax)
    for deg in (1, 2, 3, 4, 5, 6):
        if m.sum() < deg + 2:
            continue
        co = np.polyfit(S[m], G[m], deg)
        rg = np.polyval(co, S[m]) - G[m]
        rd = wrap(np.arctan2(np.polyval(co, S[m]), P[m]) - DU[m])
        z = [np.sqrt(r.real) for r in np.roots(co)
             if abs(r.imag) < 1e-9 and 0 < r.real < 12]
        B[f"pmax{pmax}_deg{deg}"] = dict(
            n=int(m.sum()), a=float(1 / co[-1]), b=float(co[-2]),
            rms_G=float(np.sqrt(np.mean(rg ** 2))),
            rms_delta=float(np.sqrt(np.mean(rd ** 2))),
            zeros_p=[float(t) for t in z],
            taylor=[float(c) for c in co[::-1]])
        print(f"  {pmax:.1f}  {m.sum():2d}  {deg}   {1/co[-1]:.5f}  "
              f"{co[-2]:+.5f}  {np.sqrt(np.mean(rg**2)):.1e}  "
              f"{np.sqrt(np.mean(rd**2)):.1e}   {np.round(z, 4)}")
OUT["B_polynomial"] = B


# ------------------------------------------------------ C. rational fits
from numpy.polynomial import chebyshev as Ch       # noqa: E402


class Rat:
    """tan(delta) = wn(u) P_m(t) / (wd(u) Q_n(t)), Chebyshev basis in
    t = (u - c)/h.  Fitted by Sanathanan-Koerner iteration on the linear
    form sin(delta) wd Q - cos(delta) wn P = 0 (weights 1/hypot), then
    polished by Levenberg-Marquardt on the wrapped residual in delta."""

    def __init__(self, m, n, c=0.0, h=1.0):
        self.m, self.n, self.c, self.h = m, n, c, h
        self.a = self.b = None

    def t(self, u):
        return (np.asarray(u) - self.c) / self.h

    def PQ(self, u):
        t = self.t(u)
        return Ch.chebval(t, self.a), Ch.chebval(t, self.b)

    def val(self, u):
        Pn, Qn = self.PQ(u)
        return Pn / Qn

    def resid(self, u, wn, wd, delta, v=None):
        if v is not None:
            a, b = v[:self.m + 1], v[self.m + 1:]
            t = self.t(u)
            Pn, Qn = Ch.chebval(t, a), Ch.chebval(t, b)
        else:
            Pn, Qn = self.PQ(u)
        return wrap(np.arctan2(wn * Pn, wd * Qn) - delta)

    def fit(self, u, wn, wd, delta, iters=40):
        t = self.t(u)
        Tn, Td = Ch.chebvander(t, self.m), Ch.chebvander(t, self.n)
        A0 = np.hstack([-(np.cos(delta) * wn)[:, None] * Tn,
                        (np.sin(delta) * wd)[:, None] * Td])
        w = np.ones(len(u))
        best = None
        for _ in range(iters):
            _, sv, Vt = np.linalg.svd(A0 * w[:, None], full_matrices=False)
            v = Vt[-1]
            Pn, Qn = Tn @ v[:self.m + 1], Td @ v[self.m + 1:]
            r = wrap(np.arctan2(wn * Pn, wd * Qn) - delta)
            cost = float(np.sum(r ** 2))
            if best is None or cost < best[0]:
                best = (cost, v.copy())
            w = 1 / np.hypot(wn * Pn, wd * Qn)
        v = best[1]

        def res(x):
            return np.r_[self.resid(u, wn, wd, delta, x),
                         1e-3 * (np.linalg.norm(x) - 1.0)]
        try:
            sol = least_squares(res, v, method="lm", xtol=1e-15, ftol=1e-15,
                                max_nfev=3000)
            if np.sum(sol.fun[:-1] ** 2) < best[0]:
                v = sol.x
        except Exception:
            pass
        self.a, self.b = v[:self.m + 1], v[self.m + 1:]
        return self.resid(u, wn, wd, delta)

    def zeros(self):
        return Ch.chebroots(self.a) * self.h + self.c if self.m else np.array([])

    def poles(self):
        return Ch.chebroots(self.b) * self.h + self.c if self.n else np.array([])

    def residues(self):
        out = []
        for z0 in self.poles():
            t0 = (z0 - self.c) / self.h
            out.append(Ch.chebval(t0, self.a)
                       / (Ch.chebval(t0, Ch.chebder(self.b)) / self.h))
        return np.array(out)


def lovo_rat(u, wn, wd, delta, ns, m, n, c, h):
    r = []
    for v in sorted(set(ns)):
        keep = ns != v
        if keep.sum() < m + n + 3:
            continue
        R_ = Rat(m, n, c, h)
        R_.fit(u[keep], wn[keep], wd[keep], delta[keep])
        r.extend(R_.resid(u[~keep], wn[~keep], wd[~keep], delta[~keep]))
    return float(np.sqrt(np.mean(np.square(r)))), float(np.max(np.abs(r)))


def fmt_c(z):
    return [f"{t.real:+.3f}{t.imag:+.3f}j" if abs(t.imag) > 1e-6
            else f"{t.real:+.4f}" for t in z]


def ser(z):
    return [[float(np.real(t)), float(np.imag(t))] for t in z]


def spoles_from_F(zeros, poles, gain):
    """S-matrix poles of F(x) = gain prod(x - z_i)/prod(x - p_j) in
    z = exp(iq): (z - 1/z) + 2 F((z + 1/z)/2) = 0.  |z| < 1: Im q > 0."""
    nz, npo = len(zeros), len(poles)
    K = max(nz, npo)
    num = np.poly1d([gain])
    for z0 in zeros:
        num = num * np.poly1d([1.0, -2 * z0, 1.0])
    den = np.poly1d([1.0])
    for p0_ in poles:
        den = den * np.poly1d([1.0, -2 * p0_, 1.0])
    two_z = np.poly1d([2.0, 0.0])
    poly = (np.poly1d([1.0, 0.0, -1.0]) * two_z ** (K - npo) * den
            + 2 * np.poly1d([1.0, 0.0]) * two_z ** (K - nz) * num)
    return poly.roots


def describe_spoles(zr):
    """bound-state candidates: real z in (0, 1) (below the band, q = i kappa)
    and in (-1, 0) (above the band, q = pi + i kappa); others listed by
    q = -i ln z."""
    below = [float(-np.log(t.real)) for t in zr
             if abs(t.imag) < 1e-7 and 0 < t.real < 1]
    above = [float(-np.log(-t.real)) for t in zr
             if abs(t.imag) < 1e-7 and -1 < t.real < 0]
    cplx = [complex(-1j * np.log(t)) for t in zr if abs(t.imag) >= 1e-7]
    return below, above, cplx




def E_below(kap_phys):
    """two-meson energy at q = i kappa/2 (below the band)."""
    return 2 * Eq_im(kap_phys / 2)


def E_above(kap_phys):
    """two-meson energy at q = pi + i kappa/2 (above the band)."""
    return 2 * float(((-1.0) ** MM * np.cosh(kap_phys / 2 * MM)) @ CC)


def E_cplx(q):
    return 2 * complex(np.cos(q * MM) @ CC)


kap_s = brentq(lambda t: 2 * Eq_im(t) - MSTAR, 0.2, 1.8)
print(f"\n    M*_+ = {MSTAR:.7f}: binding momentum kappa = {2*kap_s:.5f} per "
      f"physical site ({kap_s:.5f} per staggered site), x = cosh = "
      f"{np.cosh(kap_s):.4f}")

print("\n[C1] rational [m/n] fits of G(s) = P_m(s)/Q_n(s); residual in "
      "delta (rad)")
C1 = {}
windows = dict(p_lt_1p6=SEL34 & (P < 1.6), p_lt_2p7=SEL34 & (P < 2.7),
               p_lt_3p6=SEL34 & (P < 3.6), p_lt_4p6=SEL34 & (P < 4.6),
               all34=SEL34)
orders = [(2, 0), (3, 0), (4, 0), (5, 0), (1, 1), (2, 1), (3, 1), (4, 1),
          (1, 2), (2, 2), (3, 2), (4, 2), (2, 3), (3, 3), (4, 3), (5, 3),
          (4, 4), (5, 4)]
for wname, msk in windows.items():
    u = S[msk]
    one = np.ones(msk.sum())
    c_, h_ = u.max() / 2, u.max() / 2
    print(f"  window {wname}: {msk.sum()} levels, p <= {P[msk].max():.3f}")
    print("   [m/n]  rms      max      LOVO rms  a         b         "
          "G(-k^2)  zeros of G (s)                  poles of G (s) "
          "[|residue|]")
    for (m, n) in orders:
        if msk.sum() < m + n + 4:
            continue
        R_ = Rat(m, n, c_, h_)
        r = R_.fit(u, one, P[msk], DU[msk])
        zr, pl, rs = R_.zeros(), R_.poles(), R_.residues()
        g0 = float(R_.val(0.0))
        b = float((R_.val(1e-4) - R_.val(-1e-4)) / 2e-4)
        gk = float(R_.val(-(2 * kap_s) ** 2))
        lv = lovo_rat(u, one, P[msk], DU[msk], NS[msk], m, n, c_, h_)
        C1[f"{wname}_{m}_{n}"] = dict(
            window=wname, m=m, n=n, npts=int(msk.sum()),
            rms=float(np.sqrt(np.mean(r ** 2))), max=float(np.abs(r).max()),
            lovo_rms=lv[0], lovo_max=lv[1], a=1 / g0, b=b,
            G_at_minus_kappa2=gk, zeros_s=ser(zr), poles_s=ser(pl),
            residues=ser(rs))
        o_ = np.argsort(np.abs(pl)) if len(pl) else []
        print(f"   [{m}/{n}]  {np.sqrt(np.mean(r**2)):.1e}  "
              f"{np.abs(r).max():.1e}  {lv[0]:.1e}  {1/g0:.5f}  {b:+.5f}  "
              f"{gk:+.3f}  {fmt_c(sorted(zr, key=abs))}  |  "
              f"{fmt_c(pl[o_])} {[f'{abs(t):.1e}' for t in rs[o_]]}")
OUT["C1_rational_G_of_s"] = C1

print("\n[C2] rational fits of F(x) = sin(q) tan(delta) = P_m(x)/Q_n(x), "
      "x = cos(p/2); all 34 levels")
C2 = {}
C2obj = {}
msk = SEL34
u = X[msk]
sq = np.sin(Qs[msk])
one = np.ones(msk.sum())
print("   [m/n]  rms      max      LOVO rms  a         b         p0       "
      "p(-pi/2)  p(-pi)   F(-1)    kappa(S pole)  other zeros (x) | "
      "other poles (x) [|res|]")
orders_x = [(2, 1), (3, 1), (2, 2), (3, 2), (4, 1), (4, 2), (3, 3), (5, 1),
            (5, 2), (4, 3), (6, 1), (6, 2), (5, 3), (4, 4), (6, 3), (5, 4),
            (7, 2), (6, 4), (5, 5), (7, 3), (6, 5), (6, 6)]
for (m, n) in orders_x:
    R_ = Rat(m, n)
    r = R_.fit(u, one, sq, DU[msk])
    zr, pl, rs = R_.zeros(), R_.poles(), R_.residues()
    F1v = float(R_.val(1.0))
    dF1 = float((R_.val(1.0 + 1e-5) - R_.val(1.0 - 1e-5)) / 2e-5)
    a = 1 / (2 * F1v)
    b = F1v / 12 - dF1 / 4
    Fm1 = float(R_.val(-1.0))
    lv = lovo_rat(u, one, sq, DU[msk], NS[msk], m, n, 0.0, 1.0)

    def phys(zz):
        re = sorted([2 * np.arccos(t.real) for t in zz
                     if abs(t.imag) < 1e-7 and abs(t.real) <= 1])
        oth = [t for t in zz if not (abs(t.imag) < 1e-7 and abs(t.real) <= 1)]
        return re, oth
    zp, zo = phys(zr)
    pp, po = phys(pl)
    # S-matrix poles
    gain = (Ch.cheb2poly(R_.a)[-1] / Ch.cheb2poly(R_.b)[-1])
    sp_ = spoles_from_F(zr, pl, gain)
    bel, abv, cpx = describe_spoles(sp_)
    C2[f"{m}_{n}"] = dict(
        m=m, n=n, npts=int(msk.sum()), rms=float(np.sqrt(np.mean(r ** 2))),
        max=float(np.abs(r).max()), lovo_rms=lv[0], lovo_max=lv[1],
        a=float(a), b=float(b), F_at_top=Fm1,
        zeros_p_inband=[float(t) for t in zp],
        poles_p_inband=[float(t) for t in pp],
        zeros_x=ser(zr), poles_x=ser(pl), residues_x=ser(rs),
        S_poles_below_kappa_staggered=bel, S_poles_above_kappa_staggered=abv,
        S_poles_complex_q=[[t.real, t.imag] for t in cpx],
        E_above=[E_above(2 * t) for t in abv],
        S_lower_p=[[2 * t.real, 2 * t.imag] for t in cpx
                   if t.imag < -1e-3 and t.real > 0],
        cheb_num=[float(t) for t in R_.a], cheb_den=[float(t) for t in R_.b])
    C2obj[f"{m}_{n}"] = R_
    po_r = [abs(rs[list(pl).index(t)]) for t in po]
    C2[f"{m}_{n}"]["summary_line"] = (
        f"above-band kappa {np.round([2*t for t in abv], 3)} E "
        f"{np.round([E_above(2*t) for t in abv], 4)}; lower-half-plane S "
        f"poles p = {np.round([2*t for t in cpx if t.imag < -1e-3 and t.real > 0], 3)}")
    print(f"   [{m}/{n}]  {np.sqrt(np.mean(r**2)):.1e}  {np.abs(r).max():.1e}"
          f"  {lv[0]:.1e}  {a:.5f}  {b:+.5f}  "
          f"{zp[0] if zp else np.nan:.4f}   "
          f"{pp[0] if pp else np.nan:.4f}    "
          f"{zp[1] if len(zp) > 1 else np.nan:.4f}   {Fm1:+.4f}  "
          f"{np.round([2*t for t in bel], 3)}  {fmt_c(zo)} | {fmt_c(po)} "
          f"{[f'{t:.1e}' for t in po_r]}")
print("   S-matrix poles of the fits with LOVO rms < 3e-4:")
for k_, v_ in C2.items():
    if v_["lovo_rms"] < 3e-4:
        print(f"     [{k_}] {v_['summary_line']}")
OUT["C2_rational_F_of_x"] = C2

# the 16 levels alone: what do they determine beyond their range?
print("\n[C3] F(x) fits on the 16 levels below E_MM' only: prediction for "
      "the 18 above")
C3 = {}
m16 = SEL16
for (m, n) in [(2, 1), (3, 1), (2, 2), (3, 2), (4, 1), (4, 2), (3, 3)]:
    R_ = Rat(m, n)
    r = R_.fit(X[m16], np.ones(m16.sum()), np.sin(Qs[m16]), DU[m16])
    pr = R_.resid(X[ABOVE18], np.ones(ABOVE18.sum()), np.sin(Qs[ABOVE18]),
                  DU[ABOVE18])
    a = 1 / (2 * float(R_.val(1.0)))
    zin = sorted(2 * np.arccos(t.real) for t in R_.zeros()
                 if abs(t.imag) < 1e-7 and abs(t.real) <= 1)
    C3[f"{m}_{n}"] = dict(rms16=float(np.sqrt(np.mean(r ** 2))), a=float(a),
                          p0=float(zin[0]) if zin else None,
                          pred18_rms=float(np.sqrt(np.mean(pr ** 2))),
                          pred18_max=float(np.abs(pr).max()))
    print(f"   [{m}/{n}] rms(16) {np.sqrt(np.mean(r**2)):.1e}  a {a:.5f}  "
          f"p0 {zin[0] if zin else np.nan:.4f}  prediction of the 18: rms "
          f"{np.sqrt(np.mean(pr**2)):.3f} rad, max {np.abs(pr).max():.3f} rad")
OUT["C3_predict_18_from_16"] = C3

# ------------------------------------------------------------- D. AAA
print("\n[D] AAA rational approximation (scipy.interpolate.AAA)")
Dsec = {}
Fdat = np.sin(Qs) * np.tan(DU)


def aaa_report(label, zz, ff, conv, rtols=(1e-3, 3e-4, 1e-4, 3e-5)):
    seen = None
    for rtol in rtols:
        try:
            r = AAA(zz, ff, rtol=rtol)
        except Exception:
            continue
        if seen == len(r.support_points):
            continue
        seen = len(r.support_points)
        pol, res_, zer = r.poles(), r.residues(), r.roots()
        err = float(np.abs(r(zz) - ff).max() / np.abs(ff).max())
        o_ = np.argsort(np.abs(pol))
        key = f"{label} rtol={rtol:g}"
        Dsec[key] = dict(n_support=seen, max_rel_err=err, poles=ser(pol[o_]),
                         residues=ser(res_[o_]), zeros=ser(zer))
        print(f"  {key}: {seen} support points, max rel err {err:.1e}")
        print(f"     poles ({conv}): {fmt_c(pol[o_])}")
        print(f"     |residues|: {[f'{abs(t):.1e}' for t in res_[o_]]}")
        print(f"     zeros ({conv}): {fmt_c(sorted(zer, key=abs))}")


aaa_report("G(s), 16 levels", S[SEL16], G[SEL16], "s")
aaa_report("G(s), p < 3.6", S[SEL34 & (P < 3.6)], G[SEL34 & (P < 3.6)], "s")
aaa_report("F(x), 16 levels", X[SEL16], Fdat[SEL16], "x")
aaa_report("F(x), 34 levels", X[SEL34], Fdat[SEL34], "x")
aaa_report("F(x), N_s >= 12 (31 levels)", X[SEL34 & (NS >= 12)],
           Fdat[SEL34 & (NS >= 12)], "x")
aaa_report("F(x), N_s >= 14 (27 levels)", X[SEL34 & (NS >= 14)],
           Fdat[SEL34 & (NS >= 14)], "x")

# stability of the AAA features: leave one volume out, and noise
RT = 3e-4


def aaa_features(xx, ff):
    r = AAA(xx, ff, rtol=RT)
    pol, res_, zer = r.poles(), r.residues(), r.roots()
    f = dict(n=len(r.support_points))
    # real in-band pole (delta = -pi/2), zeros (delta = 0, -pi)
    rp = [(t.real, abs(w_)) for t, w_ in zip(pol, res_)
          if abs(t.imag) < 1e-8 and abs(t.real) < 1 and abs(w_) > 1e-3]
    f["p_pole"] = [float(2 * np.arccos(t)) for t, _ in rp]
    rz = sorted(float(2 * np.arccos(t.real)) for t in zer
                if abs(t.imag) < 1e-8 and abs(t.real) < 1
                and min(abs(t - pol)) > 1e-3)
    f["p_zeros"] = rz
    cp = [(t, abs(w_)) for t, w_ in zip(pol, res_)
          if t.imag > 1e-6 and abs(t) < 3]
    f["cpoles"] = [(complex(t), float(w_)) for t, w_ in cp]
    cz = [t for t in zer if t.imag > 1e-6 and abs(t) < 3]
    f["czeros"] = [complex(t) for t in cz]
    f["a"] = float(1 / (2 * r(1.0)))
    f["F_top"] = float(np.real(r(-1.0)))
    gain = None
    try:
        # gain from one sample point
        x0 = xx[len(xx) // 2]
        gain = (r(x0) * np.prod(x0 - pol) / np.prod(x0 - zer)).real
        sp_ = spoles_from_F(zer, pol, gain)
        bel, abv, cpx = describe_spoles(sp_)
        f["kappa_below"] = [2 * t for t in bel]
        f["kappa_above"] = [2 * t for t in abv]
        f["S_complex_q"] = cpx
    except Exception:
        pass
    f["obj"] = r
    return f


base = aaa_features(X[SEL34], Fdat[SEL34])
print(f"\n  AAA F(x), 34 levels, rtol {RT:g}: a = {base['a']:.5f}, zeros of "
      f"delta at p = {np.round(base['p_zeros'], 4)}, delta = -pi/2 at p = "
      f"{np.round(base['p_pole'], 4)}, F(-1) = {base['F_top']:+.4f}")
print(f"    complex poles (x): {[(np.round(t, 3), round(w_, 3)) for t, w_ in base['cpoles']]}"
      f"; complex zeros (x): {np.round(base['czeros'], 3)}")
print(f"    S-matrix poles: below band kappa (per physical site) = "
      f"{np.round(base.get('kappa_below', []), 4)} (M*_+: {2*kap_s:.4f}); "
      f"above band kappa = {np.round(base.get('kappa_above', []), 4)}")
print(f"      energies: below {np.round([E_below(t) for t in base.get('kappa_below', [])], 4)}"
      f" (M*_+ = {MSTAR:.4f}); above "
      f"{np.round([E_above(t) for t in base.get('kappa_above', [])], 4)} "
      f"(finite-volume (+,+) levels above the band: 6.5744, 6.5739, 6.5735, "
      f"6.5732, 6.5730 at N_x = 5..9, and 6.8788)")
low = [t for t in base.get("S_complex_q", []) if t.imag < -1e-3 and t.real > 0]
upp = [t for t in base.get("S_complex_q", []) if t.imag > 1e-3 and t.real > 0]
print(f"    complex S-matrix poles (Re q > 0): lower half plane p = 2q = "
      f"{np.round([2*t for t in low], 3)}, E = "
      f"{np.round([E_cplx(t) for t in low], 3)}; upper half plane "
      f"(unphysical if real: artifacts of the continuation) p = "
      f"{np.round([2*t for t in upp], 3)}")
base["S_lower_p"] = [2 * t for t in low]
base["S_lower_E"] = [E_cplx(t) for t in low]
base["S_upper_p"] = [2 * t for t in upp]
base["E_below"] = [E_below(t) for t in base.get("kappa_below", [])]
base["E_above"] = [E_above(t) for t in base.get("kappa_above", [])]
stab = {}
print("  leave one volume out (AAA refit; prediction error on the left-out "
      "levels in rad):")
lovo_all = []
for v in (10, 12, 14, 16, 18, 20):
    keep = SEL34 & (NS != v)
    f = aaa_features(X[keep], Fdat[keep])
    out_ = SEL34 & (NS == v)
    fx = np.real(f["obj"](X[out_]))
    pe = wrap(np.arctan2(fx, np.sin(Qs[out_])) - DU[out_])
    lovo_all.extend(pe)
    cpv = f["cpoles"][0][0] if f["cpoles"] else np.nan
    stab[f"drop{v}"] = dict(
        n=f["n"], a=f["a"], p_zeros=f["p_zeros"], p_pole=f["p_pole"],
        cpole=[float(np.real(cpv)), float(np.imag(cpv))],
        pred_rms=float(np.sqrt(np.mean(pe ** 2))),
        pred_max=float(np.abs(pe).max()),
        kappa_below=f.get("kappa_below"), kappa_above=f.get("kappa_above"),
        E_above=[E_above(t) for t in f.get("kappa_above", [])],
        S_lower_p=[2 * t for t in f.get("S_complex_q", [])
                   if t.imag < -1e-3 and t.real > 0])
    print(f"      above-band kappa {np.round(f.get('kappa_above', []), 3)} -> E "
          f"{np.round([E_above(t) for t in f.get('kappa_above', [])], 4)}; "
          f"lower-half-plane S poles p = "
          f"{np.round(stab[f'drop{v}']['S_lower_p'], 3)}")
    print(f"    drop N_s = {v}: {f['n']} support, a = {f['a']:.5f}, p0 = "
          f"{np.round(f['p_zeros'], 4)}, p(-pi/2) = {np.round(f['p_pole'], 4)}"
          f", complex pole x = {np.round(cpv, 3)}, kappa(M*) = "
          f"{np.round(f.get('kappa_below', []), 3)}, prediction rms "
          f"{np.sqrt(np.mean(pe**2)):.1e}, max {np.abs(pe).max():.1e}")
stab["lovo_rms"] = float(np.sqrt(np.mean(np.square(lovo_all))))
stab["lovo_max"] = float(np.max(np.abs(lovo_all)))
print(f"    all volumes: LOVO rms {stab['lovo_rms']:.1e}, max "
      f"{stab['lovo_max']:.1e} rad")
rng = np.random.default_rng(20261001)
for sig in (3e-5, 1e-4, 3e-4):
    cps, a_s_, p0s, pps, kbs, nsup = [], [], [], [], [], []
    for _ in range(300):
        dn = DU[SEL34] + sig * rng.standard_normal(SEL34.sum())
        f = aaa_features(X[SEL34], np.sin(Qs[SEL34]) * np.tan(dn))
        nsup.append(f["n"])
        a_s_.append(f["a"])
        if f["p_zeros"]:
            p0s.append(f["p_zeros"][0])
        if f["p_pole"]:
            pps.append(f["p_pole"][0])
        if f["cpoles"]:
            cps.append(min((t for t, _ in f["cpoles"]),
                           key=lambda t: abs(t - 0.6j)))
        if f.get("kappa_below"):
            kbs.append(min(f["kappa_below"], key=lambda t: abs(t - 2 * kap_s)))
    cps = np.array(cps)
    stab[f"noise_{sig:g}"] = dict(
        support_points=[int(min(nsup)), int(max(nsup))],
        a=[float(np.mean(a_s_)), float(np.std(a_s_))],
        p0=[float(np.mean(p0s)), float(np.std(p0s))],
        p_pole=[float(np.mean(pps)), float(np.std(pps))],
        frac_with_complex_pole=float(len(cps) / 300),
        cpole_re=[float(np.median(cps.real)), float(np.std(cps.real))]
        if len(cps) else None,
        cpole_im=[float(np.median(cps.imag)), float(np.std(cps.imag))]
        if len(cps) else None,
        kappa_Mstar=[float(np.median(kbs)), float(np.std(kbs)),
                     float(len(kbs) / 300)] if kbs else None)
    print(f"  noise {sig:g} rad on delta, 300 replicas: support "
          f"{min(nsup)}-{max(nsup)}; a = {np.mean(a_s_):.5f} +- "
          f"{np.std(a_s_):.5f}; p0 = {np.mean(p0s):.4f} +- {np.std(p0s):.4f}; "
          f"p(-pi/2) = {np.mean(pps):.4f} +- {np.std(pps):.4f}; complex pole "
          f"in {len(cps)/3:.0f}%: x = {np.median(cps.real):+.3f} +- "
          f"{np.std(cps.real):.3f} + i({np.median(cps.imag):.3f} +- "
          f"{np.std(cps.imag):.3f}); kappa(M*_+) = "
          f"{np.median(kbs) if kbs else np.nan:.3f} +- "
          f"{np.std(kbs) if kbs else np.nan:.3f} in {len(kbs)/3:.0f}%")
OUT["D_AAA"] = Dsec
stab["base"] = {k: v for k, v in base.items() if k != "obj"}
OUT["D_AAA_stability"] = stab
AAA_F = base["obj"]

# ------------------------------------------ E. Taylor coefficients, radius
print("\n[E] Taylor coefficients g_n of G(s) = sum g_n s^n about threshold "
      "(Cauchy integral on |s| = 2 of the global representation)")
Esec = {}


def taylor_from_F(fun, Rr=2.0, nmax=14):
    th = np.linspace(0, 2 * np.pi, 513)[:-1]
    sc = Rr * np.exp(1j * th)
    pc = np.sqrt(sc)
    Gc = pc * fun(np.cos(pc / 2)) / np.sin(pc / 2)
    return [float(np.mean(Gc * np.exp(-1j * k * th)).real / Rr ** k)
            for k in range(nmax)]


reps = {"AAA": AAA_F}
okx = sorted((k_ for k_ in C2 if C2[k_]["lovo_rms"] < 3e-4),
             key=lambda k_: C2[k_]["lovo_rms"])[:4]
for k_ in okx:
    reps[f"F[{k_}]"] = C2obj[k_].val
for nm, fun in reps.items():
    g = taylor_from_F(fun)
    ratios = [abs(g[k] / g[k + 1]) for k in range(1, 12)]
    Esec[nm] = dict(g=g, ratio_gn_over_gn1=ratios)
    print(f"  {nm}: g0..g5 = {np.array2string(np.array(g[:6]), precision=6)}")
    print(f"       |g_n/g_n+1|, n = 1..11: {np.round(ratios, 1)}")
co = B["pmax0.8_deg3"]["taylor"]
print(f"  direct cubic on p < 0.8: g0..g3 = {np.round(co, 6)}")
hc = [1.0, -1 / 3, -1 / 45, -2 / 945, -1 / 4725, -2 / 93555]
print(f"  hard core R = 1, p cot(p): g = {np.round(hc, 6)}; ratios "
      f"{np.round([abs(hc[k]/hc[k+1]) for k in range(1, 5)], 2)} -> pi^2 = "
      f"{np.pi**2:.2f}")
OUT["E_taylor"] = Esec

# ------------------------------------------------------- F. model forms
print("\n[F1] hard core delta = pi/2 - p R")
F1 = {}
for wname, msk in (("p<0.8", SEL34 & (P < 0.8)), ("p<1.6", SEL34 & (P < 1.6)),
                   ("16 levels", SEL16), ("34 levels", SEL34)):
    sol = least_squares(lambda R: wrap(np.pi / 2 - P[msk] * R[0] - DU[msk]),
                        [1.0])
    r = sol.fun
    F1[wname] = dict(R=float(sol.x[0]), rms=float(np.sqrt(np.mean(r ** 2))),
                     max=float(np.abs(r).max()),
                     zero_p=float(np.pi / 2 / sol.x[0]),
                     pole_p=float(np.pi / sol.x[0]))
    print(f"  {wname:10s} R = {sol.x[0]:.4f}, rms {np.sqrt(np.mean(r**2)):.4f}"
          f" rad, max {np.abs(r).max():.4f}; zero at pi/2R = "
          f"{np.pi/2/sol.x[0]:.4f}, pole of G at pi/R = {np.pi/sol.x[0]:.4f}")
r_fix = wrap(np.pi / 2 - P[SEL34] * 1.0 - DU[SEL34])
print(f"  R = 1 exactly (two staggered sites): rms {np.sqrt(np.mean(r_fix**2)):.4f}"
      f" rad on 34, {np.sqrt(np.mean(wrap(np.pi/2 - P[SEL16] - DU[SEL16])**2)):.4f}"
      f" on 16; delta(2 pi) = -3 pi/2")
F1["R=1 fixed"] = dict(rms34=float(np.sqrt(np.mean(r_fix ** 2))))
OUT["F1_hard_core"] = F1

print("\n[F2] continuum finite-range forms (quadratic kinematics in p)")


def sq_well(p, R, b2):
    """Barlette et al. Eq. (34): even channel, U = -b2 for r < R
    (b2 < 0: barrier)."""
    beta = np.sqrt((p ** 2 + b2).astype(complex))
    t = beta * np.tan(beta * R)            # real for real or imaginary beta
    t = t.real
    num = p * t - p ** 2 * np.tan(p * R)
    den = p + t * np.tan(p * R)
    return np.arctan2(num * np.sign(den), np.abs(den) * p) \
        if False else np.arctan2(num / p * np.sign(den), np.abs(den))


def core_shell(p, Rc, R, b2):
    """hard core at Rc (psi = 0), then U = -b2 for Rc < r < R."""
    beta = np.sqrt((p ** 2 + b2).astype(complex))
    ld = (beta / np.tan(beta * (R - Rc))).real       # psi'/psi at R
    # cos(pR + delta): -p tan(pR + delta) = ld
    return np.arctan(-ld / p) - p * R


F2 = {}
for wname, msk in (("16 levels", SEL16), ("34 levels", SEL34)):
    best = None
    for R0 in (0.6, 1.0, 1.5, 2.0):
        for b0 in (-20.0, -5.0, -1.0, 1.0, 5.0):
            try:
                sol = least_squares(
                    lambda t: wrap(sq_well(P[msk], t[0], t[1]) - DU[msk]),
                    [R0, b0], method="lm")
            except Exception:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
    r = best.fun
    F2[f"square {wname}"] = dict(R=float(best.x[0]), U=float(-best.x[1]),
                                 rms=float(np.sqrt(np.mean(r ** 2))),
                                 max=float(np.abs(r).max()))
    print(f"  square step, {wname}: R = {best.x[0]:.4f}, U = "
          f"{-best.x[1]:+.3f} (positive = barrier), rms "
          f"{np.sqrt(np.mean(r**2)):.4f} rad, max {np.abs(r).max():.4f}")
    best = None
    for Rc in (0.3, 0.6, 0.9):
        for dR in (0.3, 0.8, 1.5):
            for b0 in (-10.0, -2.0, 2.0, 10.0):
                try:
                    sol = least_squares(
                        lambda t: wrap(core_shell(P[msk], t[0], t[0] + abs(t[1]),
                                                  t[2]) - DU[msk]),
                        [Rc, dR, b0], method="lm")
                except Exception:
                    continue
                if np.isfinite(sol.cost) and (best is None
                                              or sol.cost < best.cost):
                    best = sol
    r = best.fun
    F2[f"core+shell {wname}"] = dict(
        Rc=float(best.x[0]), R=float(best.x[0] + abs(best.x[1])),
        U=float(-best.x[2]), rms=float(np.sqrt(np.mean(r ** 2))),
        max=float(np.abs(r).max()))
    print(f"  hard core + shell, {wname}: R_c = {best.x[0]:.4f}, R = "
          f"{best.x[0]+abs(best.x[1]):.4f}, U = {-best.x[2]:+.3f}, rms "
          f"{np.sqrt(np.mean(r**2)):.4f} rad, max {np.abs(r).max():.4f}")
OUT["F2_continuum_forms"] = F2

print("\n[F3] lattice two-meson model: relative coordinate r on the "
      "staggered ring, kernel = Fourier transform of 2E(q), symmetric sector")


def two_body(N, excl, V, extra=None):
    """Symmetric-sector relative Hamiltonian on a ring of N staggered
    sites.  excl: excluded |r|; V: dict |r| -> diagonal shift;
    extra: (E0, g, r0) one extra state coupled to |r0>."""
    K = np.zeros((N, N))
    for r in range(N):
        K[r, r] += 2 * CC[0]
        for mm in range(1, NCOS):
            K[r, (r + mm) % N] += CC[mm]
            K[r, (r - mm) % N] += CC[mm]
    half = N // 2
    basis = []
    lab = []
    for r in range(half + 1):
        if r in excl:
            continue
        v = np.zeros(N)
        if r == 0 or r == half:
            v[r] = 1.0
        else:
            v[r] = v[N - r] = 1 / np.sqrt(2)
        basis.append(v)
        lab.append(r)
    Bm = np.array(basis)
    H = Bm @ K @ Bm.T
    for r, val in V.items():
        if r in lab:
            H[lab.index(r), lab.index(r)] += val
    if extra is not None:
        E0, g, r0 = extra
        n = H.shape[0]
        H2 = np.zeros((n + 1, n + 1))
        H2[:n, :n] = H
        H2[n, n] = E0
        H2[n, lab.index(r0)] = H2[lab.index(r0), n] = g
        H = H2
    return np.linalg.eigvalsh(H)


def model_curve(excl, V, extra=None, N=400):
    w = two_body(N, excl, V, extra)
    inb = w[(w > TWO_M + 1e-9) & (w < BAND_TOP - 1e-9)]
    pp, dd = [], []
    for e in inb:
        p, dl = invert(e, N // 2)
        pp.append(p)
        dd.append(dl)
    pp, dd = np.array(pp), np.array(dd)
    o = np.argsort(pp)
    pp, dd = pp[o], np.unwrap(2 * dd[o]) / 2
    # anchor the branch near threshold to +pi/2
    dd += np.pi * np.round((np.pi / 2 - dd[0] - pp[0] * 1.0) / np.pi)
    return pp, dd, w[w < TWO_M - 1e-9], w[w > BAND_TOP + 1e-9]


def model_resid(excl, V, extra=None, msk=SEL34, N=400):
    pp, dd, lo, hi = model_curve(excl, V, extra, N)
    cs = CubicSpline(pp, dd)
    return wrap(cs(P[msk]) - DU[msk]), (pp, dd, lo, hi)


def model_summary(tag, excl, V, extra=None):
    r, (pp, dd, lo, hi) = model_resid(excl, V, extra)
    r16, _ = model_resid(excl, V, extra, msk=SEL16)
    # scattering length from the lowest model points: G -> 1/a
    Gm = pp[:8] * np.tan(dd[:8])
    co = np.polyfit(pp[:8] ** 2, Gm, 2)
    a = 1 / co[-1]
    cs = CubicSpline(pp, dd)
    try:
        p0 = brentq(lambda t: cs(t), 0.3, 3.5)
    except ValueError:
        p0 = np.nan
    try:
        ph = brentq(lambda t: cs(t) + np.pi / 2, p0, 6.2)
    except ValueError:
        ph = np.nan
    out = dict(excluded=sorted(excl), V={str(k): float(v) for k, v in V.items()},
               extra=None if extra is None else [float(extra[0]),
                                                 float(extra[1]), int(extra[2])],
               rms34=float(np.sqrt(np.mean(r ** 2))),
               max34=float(np.abs(r).max()),
               rms16=float(np.sqrt(np.mean(r16 ** 2))), a=float(a),
               p0=float(p0), p_minus_half_pi=float(ph),
               delta_drop_over_pi=float((dd[0] - dd[-1]) / np.pi),
               below_band=[float(t) for t in lo],
               above_band=[float(t) for t in hi])
    print(f"  {tag}: rms {out['rms34']:.4f} rad (34), {out['rms16']:.4f} (16)"
          f"; a = {a:.4f}, p0 = {p0:.4f}, p(-pi/2) = {ph:.4f}; "
          f"levels below band {np.round(lo, 4)}, above {np.round(hi, 4)}")
    return out


F3 = {}
F3["free"] = model_summary("no interaction (check: delta = 0 -> shown mod pi)",
                           set(), {}) if False else None
F3["excl0"] = model_summary("exclude r = 0", {0}, {})
F3["excl01"] = model_summary("exclude |r| <= 1", {0, 1}, {})
F3["excl012"] = model_summary("exclude |r| <= 2", {0, 1, 2}, {})
# one parameter fixed by the bound state alone: exclusion |r| <= 1 and V_2
# tuned so that the level below the band sits at M*_+


def bound_gap(V2):
    w = two_body(120, {0, 1}, {2: V2})
    return w[0] - MSTAR


try:
    V2b = brentq(bound_gap, -3.0, -0.05)
    F3["excl01_V2_from_Mstar"] = model_summary(
        f"exclude |r| <= 1, V_2 = {V2b:.4f} fixed by M*_+ = {MSTAR:.4f} "
        f"(no fit to scattering levels)", {0, 1}, {2: V2b})
except ValueError as ex:
    print("  V_2 from M*_+: no solution", ex)
# fitted short-range potentials


def fit_model(excl, sites, x0, extra_fn=None, with_bound=False):
    def res(t):
        V = {s_: t[i] for i, s_ in enumerate(sites)}
        extra = None if extra_fn is None else extra_fn(t[len(sites):])
        r, (pp, dd, lo, hi) = model_resid(excl, V, extra, N=200)
        if with_bound:
            eb = lo[0] if len(lo) else TWO_M
            r = np.r_[r, 3.0 * (eb - MSTAR)]
        return r
    best = None
    for s0 in x0:
        try:
            sol = least_squares(res, s0, method="lm", diff_step=1e-4)
        except Exception:
            continue
        if np.all(np.isfinite(sol.fun)) and (best is None
                                             or sol.cost < best.cost):
            best = sol
    return best


for tag, excl, sites, x0 in (
        ("excl01 + V2", {0, 1}, [2], [[-0.5], [0.5], [3.0]]),
        ("excl01 + V2,V3", {0, 1}, [2, 3], [[-0.5, 0.0], [0.5, 0.1],
                                             [3.0, 0.0], [-0.6, 0.2]]),
        ("excl01 + V2,V3,V4", {0, 1}, [2, 3, 4],
         [[-0.5, 0.0, 0.0], [3.0, 0.1, 0.0], [0.5, 0.1, 0.0]]),
        ("excl012 + V3", {0, 1, 2}, [3], [[0.0], [0.3], [-0.3]]),
        ("excl012 + V3,V4", {0, 1, 2}, [3, 4], [[0.0, 0.0], [0.3, 0.0]])):
    for wb in (False, True):
        sol = fit_model(excl, sites, x0, with_bound=wb)
        if sol is None:
            continue
        V = {s_: float(sol.x[i]) for i, s_ in enumerate(sites)}
        lab = tag + (" (+ M*_+ in the fit)" if wb else "")
        F3[lab] = model_summary(f"{lab}: V = "
                                f"{ {k: round(v, 4) for k, v in V.items()} }",
                                excl, V)
# exclusion plus one extra state (M*_+ as a state outside the two-meson
# space) coupled at the first allowed separation
for tag, excl, r0 in (("excl01 + extra state at r = 2", {0, 1}, 2),
                      ("excl012 + extra state at r = 3", {0, 1, 2}, 3)):
    sol = fit_model(excl, [], [[5.2, 0.3], [5.4, 0.2], [5.0, 0.1],
                               [6.8, 0.3]],
                    extra_fn=lambda t, r0=r0: (t[0], t[1], r0),
                    with_bound=True)
    if sol is not None:
        F3[tag] = model_summary(f"{tag}: E0 = {sol.x[0]:.4f}, g = "
                                f"{sol.x[1]:.4f}", excl, {},
                                (sol.x[0], sol.x[1], r0))
OUT["F3_lattice_two_meson_model"] = F3

# ------------------------------------------------------ G. candidate scales
print("\n[G] candidate scales, in s = p^2 (p per physical site)")
kap = brentq(lambda t: 2 * Eq_im(t) - MSTAR, 0.2, 1.8) * 2   # per unit cell
# zero of the one-meson energy at imaginary staggered momentum (the lattice
# counterpart of k = iM), from the two- to twelve-term cosine series
zeroE = {}
for nt in (3, 5, 8, 12):
    cc = np.linalg.lstsq(np.cos(np.outer(kk / 2, np.arange(nt))), ee,
                         rcond=None)[0]
    try:
        zeroE[nt] = brentq(lambda t: np.cosh(t * np.arange(nt)) @ cc, 0.5,
                           6.0)
    except ValueError:
        zeroE[nt] = None
# decay rate of the cosine coefficients (hopping range)
cdec = [float(np.log(abs(CC[j] / CC[j + 1]))) for j in range(1, 9)]
Gsec = dict(
    zero_of_delta_s=LC["delta=0"]["p"][1] ** 2,
    pole_delta_minus_half_pi_s=(LC["delta=-pi/2"]["p"][1] ** 2
                                if LC["delta=-pi/2"] else None),
    zero_delta_minus_pi_s=(LC["delta=-pi"]["p"][1] ** 2
                           if LC["delta=-pi"] else None),
    Mstar_plus_kappa=kap, Mstar_plus_s=-kap ** 2,
    relativistic_M_exchange_s=-M1 ** 2 / 4,
    relativistic_Mprime_exchange_s=-MTOP ** 2 / 4,
    zero_of_E_at_imag_q=zeroE,
    cos_coeff_log_ratios=cdec,
    equal_time_corr_length_staggered=0.47,
    lhc_from_corr_length_s=-(1 / 0.47) ** 2,
    E_MMprime_p=float(2 * brentq(lambda t: 2 * Eq(t) - E_MMP, 1e-6, 3.1)),
    zone_edge_p_pi_s=np.pi ** 2, band_top_p_2pi_s=4 * np.pi ** 2)
for k_, v_ in Gsec.items():
    print(f"  {k_}: {v_}")
OUT["G_scales"] = Gsec

# bound-state condition G(-kappa^2) = kappa (equivalently an S-matrix pole
# at q = i kappa/2) on the global representations
print(f"\n  continuation to the M*_+ pole: required G(-kappa^2) = kappa = "
      f"{kap:.4f}")
cont = {}
for key, v in C1.items():
    if v["lovo_rms"] < 3e-4 and v["m"] + v["n"] >= 3:
        cont["G_" + key] = v["G_at_minus_kappa2"]
for key, R_ in C2obj.items():
    val = float(kap * R_.val(np.cosh(kap / 2)) / np.sinh(kap / 2))
    C2[key]["G_at_minus_kappa2"] = val
    if C2[key]["lovo_rms"] < 3e-4:
        cont["F_" + key] = val
valA = float(np.real(kap * AAA_F(np.cosh(kap / 2)) / np.sinh(kap / 2)))
cont["AAA_F"] = valA
for k_, v_ in cont.items():
    print(f"    {k_}: {v_:.4f}")
OUT["G_pole_continuation"] = dict(required=kap, values=cont)

# ------------------------------------------------- H. scattering length
print("\n[H] scattering length a = 1/G(0), and b = G'(0)")
H = {}
sel_poly = {k_: v for k_, v in B.items() if v["rms_delta"] < 1e-4
            and v["n"] >= 5 and int(k_.split("deg")[1]) >= 2
            and v["n"] - int(k_.split("deg")[1]) >= 3}
sel_rat = {k_: v for k_, v in C1.items() if v["lovo_rms"] < 3e-4
           and v["m"] + v["n"] >= 3}
sel_x = {k_: v for k_, v in C2.items() if v["lovo_rms"] < 3e-4}
for nm, dd_ in (("polynomials in s below the first pole (deg >= 2, "
                 "rms < 1e-4, >= 3 dof)", sel_poly),
                ("rational G(s), LOVO rms < 3e-4", sel_rat),
                ("rational F(x), 34 levels, LOVO rms < 3e-4", sel_x)):
    if not dd_:
        print(f"  {nm}: none")
        continue
    aa = [v["a"] for v in dd_.values()]
    bb = [v["b"] for v in dd_.values()]
    H[nm] = dict(n=len(aa), a_min=float(min(aa)), a_max=float(max(aa)),
                 a_median=float(np.median(aa)), b_min=float(min(bb)),
                 b_max=float(max(bb)), b_median=float(np.median(bb)),
                 members=sorted(dd_))
    print(f"  {nm}: n = {len(aa)}, a = {min(aa):.5f} .. {max(aa):.5f} "
          f"(median {np.median(aa):.5f}); b = {min(bb):+.5f} .. "
          f"{max(bb):+.5f} (median {np.median(bb):+.5f})")
print(f"  AAA F(x), 34 levels: a = {base['a']:.5f}")
H["AAA"] = base["a"]
# windows restricted to the 16 levels versus windows that use the 18
def _pmax(k_):
    return float(k_.split("pmax")[1].split("_")[0])


a16 = [v["a"] for k_, v in sel_rat.items()
       if v["window"] in ("p_lt_1p6", "p_lt_2p7")] + \
      [v["a"] for k_, v in sel_poly.items() if _pmax(k_) <= 2.7]
a34 = [v["a"] for k_, v in sel_rat.items()
       if v["window"] in ("p_lt_3p6", "p_lt_4p6", "all34")] + \
      [v["a"] for k_, v in sel_poly.items() if _pmax(k_) > 2.7] + \
      [v["a"] for v in sel_x.values()] + [base["a"]]
H["a_16_levels_only"] = [float(min(a16)), float(max(a16)), len(a16)]
H["a_with_the_18"] = [float(min(a34)), float(max(a34)), len(a34)]
print(f"  fits confined to the 16 levels: a = {min(a16):.5f} .. "
      f"{max(a16):.5f} ({len(a16)} fits); fits that include levels above "
      f"E_MM': a = {min(a34):.5f} .. {max(a34):.5f} ({len(a34)} fits)")
# out-of-sample: the N_s = 22 lowest level (not in any fit)
print(f"  N_s = 22 lowest level (not in any fit): p = {p22:.6f}, delta = "
      f"{d22:.6f}, G = {p22*np.tan(d22):.6f}")
oos = {}
for key in ("pmax1.6_deg3", "pmax2.0_deg3", "pmax0.8_deg2", "pmax2.7_deg5"):
    co = np.array(B[key]["taylor"][::-1])
    dpred = np.arctan2(np.polyval(co, p22 ** 2), p22)
    pp = brentq(lambda t: t * 11 + 2 * np.arctan2(np.polyval(co, t * t), t)
                - 2 * np.pi, 0.2, 0.5)
    oos[key] = dict(delta_pred_minus_obs=float(dpred - d22),
                    E_pred_minus_obs=float(2 * Eq(pp / 2) - E22))
    print(f"    {key}: delta_pred - delta = {dpred - d22:+.1e} rad, "
          f"E_pred - E = {2*Eq(pp/2) - E22:+.1e}")
for key in list(sel_x)[:6]:
    f = float(C2obj[key].val(np.cos(p22 / 2)))
    dpred = np.arctan2(f, np.sin(p22 / 2))
    oos["F_" + key] = dict(delta_pred_minus_obs=float(dpred - d22))
    print(f"    F(x) [{key}]: delta_pred - delta = {dpred - d22:+.1e} rad")
dpred = np.arctan2(float(np.real(AAA_F(np.cos(p22 / 2)))), np.sin(p22 / 2))
oos["AAA_F"] = dict(delta_pred_minus_obs=float(dpred - d22))
print(f"    AAA F(x): delta_pred - delta = {dpred - d22:+.1e} rad")
H["oos_ns22"] = oos
# the reciprocal series cot(delta) = a p + c p^3 + ..., for item 4
o = np.argsort(P[SEL16])
pr, dr = P[SEL16][o], DU[SEL16][o]
y = 1 / np.tan(dr)
cot = {}
for n in (3, 4, 5, 6, 8, 10):
    r2 = np.linalg.lstsq(np.vstack([pr[:n], pr[:n] ** 3]).T, y[:n],
                         rcond=None)[0]
    r3 = np.linalg.lstsq(np.vstack([pr[:n], pr[:n] ** 3, pr[:n] ** 5]).T,
                         y[:n], rcond=None)[0]
    r4 = (np.linalg.lstsq(np.vstack([pr[:n] ** (2 * j + 1)
                                     for j in range(4)]).T, y[:n],
                          rcond=None)[0] if n >= 5 else [np.nan])
    cot[n] = dict(p_max=float(pr[n - 1]), two=float(r2[0]),
                  three=float(r3[0]), four=float(r4[0]))
    print(f"  cot(delta) series on the {n} lowest (p <= {pr[n-1]:.3f}): "
          f"two-term a = {r2[0]:.4f}, three-term {r3[0]:.4f}, four-term "
          f"{r4[0]:.4f}")
H["cot_series"] = cot
# Taylor coefficients of cot(delta)/p = 1/G: a + c s + d s^2, exact from g_n
g = Esec["AAA"]["g"]
inv = [1 / g[0]]
for k in range(1, 8):
    inv.append(-sum(g[j] * inv[k - j] for j in range(1, k + 1)) / g[0])
H["cot_over_p_taylor_from_global_fit"] = [float(t) for t in inv]
print(f"  cot(delta)/p = sum c_n s^n implied by the global fit: "
      f"{np.round(inv, 5)}; ratios |c_n/c_n+1| = "
      f"{np.round([abs(inv[k]/inv[k+1]) for k in range(7)], 3)} -> s0 = "
      f"{base['p_zeros'][0]**2:.3f}")
# what the two-term truncation does: bias of a from fitting a p + c p^3 to
# the exact series on a window
H["truncation_bias_note"] = ("two-term fit absorbs the s^2 and higher terms "
                             "of 1/G; ratio c_n/c_n+1 -> s0 = p0^2")
OUT["H_scattering_length"] = H

# ---------------------------------------- I. finite-volume residuals
print("\n[I] residual of each level against the AAA global representation "
      "of F(x), by volume (rad)")
dmod = np.arctan2(np.real(AAA_F(X)), np.sin(Qs))
rr = wrap(dmod - DU)
I = {}
for ns in sorted(set(NS)):
    mk = NS == ns
    I[str(ns)] = dict(rms=float(np.sqrt(np.mean(rr[mk] ** 2))),
                      max=float(np.abs(rr[mk]).max()),
                      resid=[float(t) for t in rr[mk]])
    print(f"  N_s = {ns:2d}: rms {np.sqrt(np.mean(rr[mk]**2)):.1e}, max "
          f"{np.abs(rr[mk]).max():.1e}  {np.round(rr[mk], 5)}")
OUT["I_fv_residuals"] = I
# dense table of the global representation for figures and other scripts
pg = np.linspace(0.02, 2 * np.pi - 0.02, 800)
dg = np.unwrap(2 * np.arctan2(np.real(AAA_F(np.cos(pg / 2))),
                              np.sin(pg / 2))) / 2
dg += np.pi * np.round((np.pi / 2 - dg[0]) / np.pi)
sl = np.gradient(dg, pg)
imin = np.argmin(np.abs(sl[(pg > 1) & (pg < 5)])) + np.argmax(pg > 1)
OUT["global_curve"] = dict(
    slope_at_threshold=float(sl[0]), slope_at_p0=float(
        np.interp(base["p_zeros"][0], pg, sl)),
    min_abs_slope=float(sl[imin]), p_at_min_abs_slope=float(pg[imin]),
    delta_at_p_pi=float(np.interp(np.pi, pg, dg)),
    delta_last=float(dg[-1]), p_last=float(pg[-1]))
print(f"\n  global curve: d(delta)/dp = {sl[0]:.3f} at threshold, "
      f"{np.interp(base['p_zeros'][0], pg, sl):.3f} at p0, smallest |slope| "
      f"{sl[imin]:.3f} at p = {pg[imin]:.3f}; delta(pi) = "
      f"{np.interp(np.pi, pg, dg):.4f}; delta({pg[-1]:.3f}) = {dg[-1]:.3f} "
      f"(-3 pi/2 = {-1.5*np.pi:.3f})")
key = "AAA"
c = np.array([0.0])

# ------------------------------------------------ J. summary of features
print("\n[J] features of the global representation (AAA on 34 levels), with "
      "the spread over leave-one-volume-out refits and over the F(x) fits "
      "with LOVO rms < 3e-4")


def spread(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return [float(np.min(vals)), float(np.max(vals))]


lo_keys = [k_ for k_ in stab if k_.startswith("drop")]
J = {}
p0_all = ([stab[k_]["p_zeros"][0] for k_ in lo_keys]
          + [v["zeros_p_inband"][0] for v in sel_x.values()]
          + [base["p_zeros"][0]])
ph_all = ([stab[k_]["p_pole"][0] for k_ in lo_keys]
          + [v["poles_p_inband"][0] for v in sel_x.values()]
          + [base["p_pole"][0]])
p2_all = ([stab[k_]["p_zeros"][1] for k_ in lo_keys
           if len(stab[k_]["p_zeros"]) > 1] + [base["p_zeros"][1]])
cx = ([complex(*stab[k_]["cpole"]) for k_ in lo_keys]
      + [base["cpoles"][0][0]])
for v in sel_x.values():
    cand = [complex(*t) for t in v["poles_x"] if t[1] > 1e-6]
    if cand:
        cx.append(min(cand, key=lambda t: abs(t - 0.6j)))
cx = np.array(cx)
pc = 2 * np.arccos(cx)            # p of the complex pole of F
sc = pc ** 2
sl_p = ([complex(*stab[k_]["S_lower_p"][0]) if not isinstance(
    stab[k_]["S_lower_p"][0], complex) else stab[k_]["S_lower_p"][0]
    for k_ in lo_keys if stab[k_]["S_lower_p"]] + list(base["S_lower_p"])
    + [complex(*v["S_lower_p"][0]) for v in sel_x.values() if v["S_lower_p"]])
sl_p = np.array(sl_p)
J["a"] = spread([stab[k_]["a"] for k_ in lo_keys] + [base["a"]]
                + [v["a"] for v in sel_x.values()])
J["b"] = spread([v["b"] for v in sel_x.values()])
J["p0"] = spread(p0_all)
J["E0"] = [2 * Eq(t / 2) for t in J["p0"]]
J["p_delta_minus_half_pi"] = spread(ph_all)
J["E_delta_minus_half_pi"] = [2 * Eq(t / 2) for t in J["p_delta_minus_half_pi"]]
J["s_delta_minus_half_pi"] = [t ** 2 for t in J["p_delta_minus_half_pi"]]
J["p_delta_minus_pi"] = spread(p2_all)
J["E_delta_minus_pi"] = [2 * Eq(t / 2) for t in J["p_delta_minus_pi"]]
J["last_level_p"] = float(P[SEL34].max())
J["K_pole_x_re"] = spread(cx.real)
J["K_pole_x_im"] = spread(cx.imag)
J["K_pole_p_re"] = spread(pc.real)
J["K_pole_p_im"] = spread(np.abs(pc.imag))
J["K_pole_s_re"] = spread(sc.real)
J["K_pole_s_im"] = spread(np.abs(sc.imag))
J["K_pole_abs_s"] = spread(np.abs(sc))
J["K_pole_cos_p"] = spread((2 * cx ** 2 - 1).real)
J["K_pole_E"] = [E_cplx(np.arccos(base["cpoles"][0][0])).real,
                 E_cplx(np.arccos(base["cpoles"][0][0])).imag]
J["S_pole_p_re"] = spread(sl_p.real)
J["S_pole_p_im"] = spread(sl_p.imag)
J["S_pole_E"] = [base["S_lower_E"][0].real, base["S_lower_E"][0].imag]
J["kappa_Mstar_pred"] = spread(
    [min(stab[k_]["kappa_below"], key=lambda t: abs(t - kap))
     for k_ in lo_keys if stab[k_]["kappa_below"]] + base["kappa_below"][:1])
J["E_Mstar_pred"] = [E_below(t) for t in J["kappa_Mstar_pred"]]
J["E_above_shallow_pred"] = spread(
    [stab[k_]["E_above"][0] for k_ in lo_keys if stab[k_]["E_above"]]
    + base["E_above"][:1])
J["E_above_second_pred"] = spread(
    [stab[k_]["E_above"][1] for k_ in lo_keys if len(stab[k_]["E_above"]) > 1]
    + base["E_above"][1:2])
p0c = base["p_zeros"][0]
dEdp = (2 * Eq((p0c + 1e-4) / 2) - 2 * Eq((p0c - 1e-4) / 2)) / 2e-4
J["two_ddelta_dE_at_p0"] = float(2 * np.interp(p0c, pg, sl) / dEdp)
J["taylor_G"] = Esec["AAA"]["g"][:6]
for k_, v_ in J.items():
    print(f"  {k_}: {np.round(v_, 5)}")
OUT["J_summary"] = J


# --------------------------- K. left-hand scales and sensitivity to a cut
print("\n[K] left-hand scales in the units of s (p per physical site = 2 q)")
E2nd = float(-(MM ** 2) @ CC)                  # d^2E/dq^2 at q = 0
c2 = M1 * E2nd                                 # E^2 = M^2 + c^2 q^2 near q = 0
K = dict(
    d2E_dq2_at_0=E2nd, c2_staggered=c2, M_kin=1 / E2nd,
    note=("t-channel exchange of a state of mass mu between the two mesons "
          "(backward scattering, t = -4 c^2 q^2 = mu^2) starts a left-hand "
          "cut at q^2 = -mu^2/(4 c^2), i.e. s = 4 q^2 = -mu^2/c^2; a static "
          "potential exp(-r/xi) (r, xi in staggered sites) starts it at "
          "q = i/(2 xi), s = -1/xi^2"),
    s_exchange_M=-M1 ** 2 / c2,
    s_exchange_Mprime=-MTOP ** 2 / c2,
    s_exchange_Mstar=-MSTAR ** 2 / c2,
    s_exchange_2M=-(2 * M1) ** 2 / c2,
    s_from_xi_0p47=-(1 / 0.47) ** 2,
    s_Mstar_pole=-kap ** 2,
    s_zero_of_delta=base["p_zeros"][0] ** 2,
    abs_s_K_pole_pair=J["K_pole_abs_s"],
    s_delta_minus_half_pi=J["s_delta_minus_half_pi"],
    s_E_MMprime=Gsec["E_MMprime_p"] ** 2,
    s_zone_edge=np.pi ** 2)
for k_, v_ in K.items():
    if k_ != "note":
        print(f"  {k_}: {np.round(v_, 4)}")
# zero of the one-meson energy at q = pi + i kappa (the (R, S) = (+, +)
# end of the band), by number of cosine terms: a static-exchange range
zeroEpi = {}
for nt in (3, 5, 8, 12):
    cq = np.linalg.lstsq(np.cos(np.outer(kk / 2, np.arange(nt))), ee,
                         rcond=None)[0]
    sg = (-1.0) ** np.arange(nt)
    try:
        zeroEpi[nt] = float(brentq(
            lambda t: (sg * np.cosh(t * np.arange(nt))) @ cq, 0.3, 6.0))
    except ValueError:
        zeroEpi[nt] = None
K["zero_of_E_at_pi_plus_i_kappa"] = zeroEpi
K["zero_of_E_at_i_kappa"] = zeroE
print(f"  zero of E(q) at q = i kappa by number of cosine terms: {zeroE}; "
      f"at q = pi + i kappa: {zeroEpi} (not stable: the series is being "
      f"continued to the edge of its strip)")
# the zero of delta from the threshold coefficients alone
gT = Esec["AAA"]["g"]
zero_from_taylor = {}
for nt in (2, 3, 4, 5, 6):
    rt = [r.real for r in np.roots(gT[:nt][::-1])
          if abs(r.imag) < 1e-9 and 0 < r.real < 6]
    zero_from_taylor[nt] = float(np.sqrt(min(rt))) if rt else None
    print(f"  zero of G from its first {nt} Taylor coefficients: p0 = "
          f"{zero_from_taylor[nt]}")
K["p0_from_taylor_truncations"] = zero_from_taylor
K["p0_times_a"] = float(base["p_zeros"][0] * base["a"])
K["r_eff"] = float(2 * gT[1])
K["r_over_a"] = float(2 * gT[1] * base["a"])
print(f"  p0 a = {K['p0_times_a']:.4f} (hard core: pi/2 = {np.pi/2:.4f}); "
      f"r = 2 G'(0) = {K['r_eff']:.4f}, r/a = {K['r_over_a']:.4f} "
      f"(hard core: -2/3)")
# sensitivity to a left-hand singularity: polynomial in s plus one pole
# lam/(s + sL) at fixed sL; and continuation to the M*_+ point
print("  polynomial of degree d in s plus lam/(s + sL), window p < p_max; "
      "lam and the change in rms(delta):")
sens = {}
for sL in (4.1, 4.5, 6.0):
    for pmax, deg in ((1.6, 2), (1.6, 3), (2.7, 3), (2.7, 4), (2.7, 5),
                      (3.2, 5)):
        m = SEL34 & (P < pmax)
        A0 = np.vander(S[m], deg + 1)
        A1 = np.hstack([A0, (1 / (S[m] + sL))[:, None]])
        c0 = np.linalg.lstsq(A0, G[m], rcond=None)[0]
        c1 = np.linalg.lstsq(A1, G[m], rcond=None)[0]
        r0 = wrap(np.arctan2(A0 @ c0, P[m]) - DU[m])
        r1 = wrap(np.arctan2(A1 @ c1, P[m]) - DU[m])
        gk = float(np.polyval(c1[:-1], -kap ** 2) + c1[-1] / (sL - kap ** 2))             if abs(sL - kap ** 2) > 1e-3 else None
        sens[f"sL{sL}_pmax{pmax}_deg{deg}"] = dict(
            lam=float(c1[-1]), share_of_G0=float(c1[-1] / sL / G[m][0]),
            rms_without=float(np.sqrt(np.mean(r0 ** 2))),
            rms_with=float(np.sqrt(np.mean(r1 ** 2))),
            a_with=float(1 / (np.polyval(c1[:-1], 0.0) + c1[-1] / sL)),
            n=int(m.sum()))
        print(f"    sL = {sL}: p < {pmax}, deg {deg} ({m.sum()} levels): "
              f"lam = {c1[-1]:+.3e} (lam/sL = {c1[-1]/sL:+.2e}), rms "
              f"{np.sqrt(np.mean(r0**2)):.1e} -> {np.sqrt(np.mean(r1**2)):.1e}"
              f", a = {1/(np.polyval(c1[:-1], 0.0) + c1[-1]/sL):.5f}")
K["pole_term_sensitivity"] = sens
K["Mstar_continuation"] = dict(
    required_kappa=kap, G_AAA=valA, kappa_solved=base["kappa_below"][:1],
    E_solved=base["E_below"][:1], Mstar=MSTAR, twoM=TWO_M,
    binding_true=TWO_M - MSTAR,
    binding_pred=[TWO_M - t for t in base["E_below"][:1]],
    lovo_kappa=J["kappa_Mstar_pred"], lovo_E=J["E_Mstar_pred"])
print(f"  M*_+ from the continuation: kappa = {base['kappa_below'][:1]} "
      f"(true {kap:.4f}), E = {base['E_below'][:1]} (true {MSTAR:.4f}); "
      f"binding {TWO_M - base['E_below'][0]:.4f} against {TWO_M - MSTAR:.4f}")
OUT["K_left_hand"] = K


def clean(o_):
    if isinstance(o_, dict):
        return {str(k_): clean(v_) for k_, v_ in o_.items()}
    if isinstance(o_, (list, tuple)):
        return [clean(v_) for v_ in o_]
    if isinstance(o_, (np.floating, np.integer)):
        return o_.item()
    if isinstance(o_, np.ndarray):
        return clean(o_.tolist())
    if isinstance(o_, (complex, np.complexfloating)):
        return [float(np.real(o_)), float(np.imag(o_))]
    return o_


json.dump(clean(OUT), open("data/round3_ere_analytic.json", "w"), indent=1)
np.savez("data/round3_ere_analytic.npz", ns=NS, E2=EE, p=P, delta=DU,
         used34=SEL34, below=SEL16, above18=ABOVE18,
         best_fit_key=key, best_fit_coef=c, cos_coeffs=CC)
print("\nwrote data/round3_ere_analytic.json, data/round3_ere_analytic.npz")
