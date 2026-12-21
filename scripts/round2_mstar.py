"""Round-2 analysis of the M* pair (REVIEW_ROUND2 item RW-3).

Question: the paper excludes the two P = 0 levels near 5.00 from the
scattering analysis "as a one-body sector, its flat volume-independent
dispersion confirming the assignment".  Volume independence cannot tell a
one-body state from a two-meson state bound by 0.49.  This script decides
what can be decided, with exact diagonalization in the Gauss-law-resolved
Q = 0 sector (htensor/gf_engine.py).  Nothing existing is modified; outputs
are data/round2_mstar.json and data/round2_mstar.npz.

Stages
  sym    : the shift symmetry S = T1 C is built explicitly on the gauge-fixed
           basis (site shift by one staggered site with particle-hole
           conjugation; signs fixed by requiring S H_hop S^T = H_hop on a
           breadth-first spanning tree, then [H, S] = 0 is asserted on the
           whole operator), with the reflection R of gaugefixed.py.  Every
           P = 0 level gets (R, S) relative to the vacuum.
  bands  : the lowest levels of every T2-momentum sector at N_s = 8..20: the
           single-meson band over the doubled zone and the M* band.
  fv     : finite-volume shifts of both M* levels against exp(-kappa N_x),
           kappa from the single-meson dispersion continued to imaginary
           momentum (cosine series, exact for a band of finite hopping
           range).
  qc     : the elastic quantization condition p N_x + 2 delta = 2 pi n, in
           the variable p tan(delta) (analytic in p^2 at threshold, finite
           where delta = 0), above threshold and continued to p = i kappa,
           where the level condition reads
           p tan(delta) = kappa tanh(kappa N_x / 2).
  content: Hellmann-Feynman derivatives dE/dm0, dE/dg2, dE/deta (H is linear
           in the couplings, so these are expectation values): the number of
           fermion excitations and of flipped electric links above the
           vacuum.  Operator spans: weight of each level in the span of
           one-bond bilinears, three-link string bilinears, and products of
           two single-meson creation operators acting on the vacuum.
           Residues of sum_b hop_b and of the uniform / staggered currents.
           Level counting in the (R, S) = (+, +) sector.
  dhk    : the same content test at the couplings of Davoudi et al., where
           the paper calls the level at 5.190 a meson-meson bound state, and
           the finite-volume decay rates of all four sub-threshold levels
           there against the binding momenta from the continued dispersion.

Conventions: energies are gaps above the vacuum; momenta p, kappa are per
spatial site (T2 momentum), N_x = N_s / 2; x is the doubled-zone momentum
with k = 2x; (R, S) are eigenvalues relative to the vacuum.  At P = 0 the
S eigenvalue is what the paper calls C.

Runtime: about 20 s on four threads (2026-10-01).

  PYTHONPATH=. .venv/bin/python scripts/round2_mstar.py
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np                                             # noqa: E402
import scipy.sparse as sp                                      # noqa: E402
import scipy.sparse.linalg as spla                             # noqa: E402
from scipy.optimize import brentq                              # noqa: E402
from scipy.sparse.csgraph import breadth_first_order           # noqa: E402

from htensor import Z2Lattice                                  # noqa: E402
from htensor.gaugefixed import PhysicalBasis                   # noqa: E402
from htensor.gf_engine import (GFHamiltonian, GFSpace,         # noqa: E402
                               _bloch_to_sector, _sector_hamiltonian)
from htensor.pauli import pauli_sum                            # noqa: E402

PROD = (0.7, 1.1, 1.3)
DHK = (1.0, 0.6, 1.0)
VOLS = (8, 10, 12, 14, 16, 18, 20)
T0 = time.time()
OUT = {}


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ context
class Ctx:
    """Q = 0 gauge-fixed sector of one ring with H, T2, and (optionally) the
    shift symmetry S and the reflection R as sparse matrices."""

    def __init__(self, ns, coup=PROD, sym=True):
        self.ns, self.nx, self.coup = ns, ns // 2, coup
        self.lat = Z2Lattice(ns, pbc=True)
        self.sp = s = GFSpace(self.lat)
        self.H = GFHamiltonian(s, *coup)
        dim = self.dim = s.dim
        self.hopb, self.curb = [], []
        for b in range(ns):
            I, J, sh, sc = s.bond_pairs(b)
            Mh = sp.coo_matrix((0.5 * sh.astype(float), (I, J)), shape=(dim, dim))
            self.hopb.append((Mh + Mh.T).tocsr())          # hop_term(eta = 1)
            Mc = sp.coo_matrix((0.5j * sc.astype(float), (I, J)), shape=(dim, dim))
            self.curb.append((Mc + Mc.conj().T).tocsr())   # -bond_current(eta = 1)
        self.Hhop = sum(self.hopb).tocsr()
        self.Hmat = (sp.diags(self.H.diag) + coup[2] * self.Hhop).tocsr()
        t, phi = s.translation()
        self.T2 = sp.coo_matrix((phi.astype(float), (t, np.arange(dim))),
                                shape=(dim, dim)).tocsr()
        # Hellmann-Feynman diagonals: dH/dm0 and dH/dg2
        self.d_m0 = -0.5 * s.stag_z.astype(float)
        self.d_g2 = 0.5 * s.e_sum.astype(float)
        if sym:
            self.S, self.sym_checks = self._build_S()
            self.R = self._build_R()
            self.sym_checks["RSR_minus_Sdag"] = float(
                abs(self.R @ self.S @ self.R.T - self.S.T).max())

    def _build_S(self):
        s, ns, dim = self.sp, self.ns, self.dim
        mask = (1 << ns) - 1
        zc = (~s.z) & mask
        z2 = ((zc << 1) | (zc >> (ns - 1))) & mask      # z'_n = 1 - z_{n-1}
        h2 = ((1 - s.es[ns - 1]) // 2).astype(np.int64)  # e'_n = e_{n-1}
        t = s.lut[(z2 << 1) | h2]
        assert np.all(t >= 0), "S left the sector"
        P = sp.coo_matrix((np.ones(dim), (t, np.arange(dim))), shape=(dim, dim)).tocsr()
        Hh = self.Hhop
        Hp = (P @ Hh @ P.T).tocsr()
        assert abs(abs(Hp) - abs(Hh)).max() < 1e-12, "S does not map hops to hops"
        order, pred = breadth_first_order(abs(Hh), 0, directed=False)
        assert len(order) == dim, "hop graph disconnected"
        o = order[1:]
        p = pred[o]
        ratio = np.asarray(Hh[o, p]).ravel() / np.asarray(Hp[o, p]).ravel()
        d = np.zeros(dim)
        d[order[0]] = 1.0
        for j, pj, r in zip(o, p, ratio):
            d[j] = d[pj] * r
        S = (sp.diags(d) @ P).tocsr()
        chk = dict(comm_H_S=float(abs(S @ self.Hmat - self.Hmat @ S).max()),
                   S2_minus_T2dag=float(abs(S @ S - self.T2.T).max()))
        assert chk["comm_H_S"] < 1e-10 and chk["S2_minus_T2dag"] < 1e-12, chk
        return S, chk

    def _build_R(self):
        b = PhysicalBasis(self.lat)
        sel = np.flatnonzero(b.q == 0)
        assert np.array_equal(b.z[sel], self.sp.z) and np.array_equal(b.h[sel], self.sp.h)
        Td = self.T2.T.tocsr()
        for shift in (0, 1, 2):
            for stag in (False, True):
                R = b.reflection(shift, stag)[sel][:, sel].tocsr()
                if abs(R).sum(axis=1).min() < 0.5:
                    continue
                if abs(self.Hmat @ R - R @ self.Hmat).max() > 1e-9:
                    continue
                if abs(R @ self.T2 @ R.T - Td).max() > 1e-9:
                    continue
                return R
        raise ValueError("no reflection variant commutes with H")

    def sector(self, k, nlev, tol=1e-13):
        """Lowest nlev levels of the T2 = e^{ik} sector: (energies, vectors)."""
        Hk, _, idx = _sector_hamiltonian(self.sp, self.H, k)
        if Hk.shape[0] <= 2500:
            w, v = np.linalg.eigh(Hk.toarray())
            w, v = w[:nlev], v[:, :nlev]
        else:
            w, v = spla.eigsh(Hk, k=nlev, which="SA", tol=tol, ncv=max(3 * nlev, 40))
            o = np.argsort(w)
            w, v = w[o], v[:, o]
        return w, [_bloch_to_sector(self.sp, v[:, i], k, idx) for i in range(len(w))]

    def labels(self, w, vecs):
        """[(gap, R/R_vac, S/S_vac)] for P = 0 levels."""
        v0 = vecs[0]
        r0 = np.vdot(v0, self.R @ v0).real
        s0 = np.vdot(v0, self.S @ v0).real
        return [(float(e - w[0]), float(np.vdot(v, self.R @ v).real / r0),
                 float(np.vdot(v, self.S @ v).real / s0)) for e, v in zip(w, vecs)]

    def hf(self, v, v0):
        """Hellmann-Feynman derivatives of the gap (dm0, dg2, deta)."""
        ev = lambda x, d: float(np.real(np.vdot(x, d * x)))     # noqa: E731
        hv = lambda x: float(np.real(np.vdot(x, self.Hhop @ x)))  # noqa: E731
        return (ev(v, self.d_m0) - ev(v0, self.d_m0),
                ev(v, self.d_g2) - ev(v0, self.d_g2), hv(v) - hv(v0))


def cos_series(p, E):
    n = np.arange(len(p))
    return np.linalg.solve(np.cos(np.outer(p, n)), E)


# =================================================================== bands
log("bands: low levels of every T2 sector, N_s = 8..20")
levels = {}            # levels[ns][j] = gaps of the lowest levels at k = 2 pi j / nx
p0 = {}                # P = 0 levels with labels
ctxs = {}
for ns in VOLS:
    c = Ctx(ns, sym=True)
    nx = ns // 2
    n0 = {8: 16, 10: 18, 12: 20, 14: 22, 16: 24, 18: 22, 20: 22}[ns]
    w0, v0s = c.sector(0.0, n0)
    lab = c.labels(w0, v0s)
    p0[ns] = lab
    lev = {0: w0 - w0[0]}
    for j in range(1, nx // 2 + 1):
        wk, _ = c.sector(2 * np.pi * j / nx, 6)
        lev[j] = wk - w0[0]
    levels[ns] = lev
    OUT.setdefault("symmetry", {})[str(ns)] = dict(
        dim=c.dim, **c.sym_checks,
        P0_levels=[dict(gap=g, R=round(r, 6), S=round(s, 6)) for g, r, s in lab])
    log(f"  N_s={ns}: dim {c.dim}, [H,S] {c.sym_checks['comm_H_S']:.1e}, "
        f"S^2 - T2^dag {c.sym_checks['S2_minus_T2dag']:.1e}, R S R - S^dag "
        f"{c.sym_checks['RSR_minus_Sdag']:.1e}")
    for g, r, s in lab[:7]:
        log(f"     gap {g:.9f}  (R, S) = ({r:+.3f}, {s:+.3f})")
    if ns in (12, 16):
        ctxs[ns] = (c, w0, v0s, lab)
    del c


def fine_bands(ns):
    """Single-meson band and M* band over the doubled zone, x_j = pi j / nx.
    Meson: x = k/2 on branch 1, x = pi - k/2 on branch 2 (x = 0 is M).
    M*: x = k/2 on the lower branch, x = pi - k/2 on the upper branch
    (x = 0 is the R = +1 member)."""
    nx, L = ns // 2, levels[ns]
    Em, Es = np.zeros(nx + 1), np.zeros(nx + 1)
    for j in range(nx + 1):
        jj = j if 2 * j <= nx else nx - j
        first = 2 * j <= nx
        off = 1 if jj == 0 else 0             # skip the vacuum at k = 0
        Em[j] = L[jj][off + (0 if first else 1)]
        Es[j] = L[jj][off + (2 if first else 3)]
    return np.pi * np.arange(nx + 1) / nx, Em, Es


x20, Em20, Es20 = fine_bands(20)
a_m = cos_series(x20, Em20)
a_s = cos_series(x20, Es20)
nn = np.arange(len(a_m))
Efine = lambda q: float(a_m @ np.cos(nn * q))                  # noqa: E731
Eimag = lambda kf: float(a_m @ np.cosh(nn * kf))               # noqa: E731
dEimag = lambda kf: float(a_m @ (nn * np.sinh(nn * kf)))       # noqa: E731
M, Mp = Efine(0.0), Efine(np.pi)
band_check, star_check = {}, {}
for ns in (14, 16, 18):
    x, Em, Es = fine_bands(ns)
    band_check[str(ns)] = float(max(abs(Efine(q) - e) for q, e in zip(x, Em)))
    star_check[str(ns)] = float(max(abs(float(a_s @ np.cos(nn * q)) - e)
                                    for q, e in zip(x, Es)))
qg = np.linspace(-np.pi, np.pi, 4001)
Eg = np.array([Efine(q) for q in qg])


def threshold(X):
    """Two-meson threshold at total doubled-zone momentum X."""
    return float(np.min(Eg + np.array([Efine(X - q) for q in qg])))


thr = [threshold(x) for x in x20]
xs = np.linspace(0, np.pi, 2001)
Es_dense = np.cos(np.outer(xs, nn)) @ a_s
curv_star = float(-(nn ** 2 * a_s).sum())          # d^2 E*/dx^2 at x = 0
curv_m = float(-(nn ** 2 * a_m).sum())
OUT["bands"] = dict(
    note="x = doubled-zone momentum in units where T2 momentum k = 2x; N_s = 20",
    x=x20.tolist(), meson=Em20.tolist(), mstar=Es20.tolist(),
    meson_cos_coeffs=a_m.tolist(), mstar_cos_coeffs=a_s.tolist(),
    M=M, Mprime_k0=Mp, twoM=2 * M, M_plus_Mprime=M + Mp,
    meson_width=float(Em20.max() - Em20.min()),
    mstar_width=float(Es_dense.max() - Es_dense.min()),
    mstar_width_on_grid=float(Es20.max() - Es20.min()),
    mstar_max_at_x_over_pi=float(xs[np.argmax(Es_dense)] / np.pi),
    mstar_kpi_doublet=[float(levels[20][5][2]), float(levels[20][5][3])],
    two_meson_threshold=thr,
    binding_below_threshold=[t - e for t, e in zip(thr, Es20)],
    kinetic_mass_T2=dict(
        note="1 / (d^2 E / dk^2) at k = 0, k the T2 momentum (k = 2x)",
        meson=4.0 / curv_m, mstar_plus=4.0 / curv_star,
        two_free_mesons=8.0 / curv_m),
    one_band_test_meson=band_check, one_band_test_mstar=star_check)
log(f"  meson band {Em20.min():.6f}..{Em20.max():.6f}; M* band width "
    f"{OUT['bands']['mstar_width']:.6f}; thresholds {thr[0]:.4f}..{thr[-1]:.4f}; "
    f"kinetic masses {OUT['bands']['kinetic_mass_T2']}")
log(f"  one-band test (cos series of N_s=20 vs other volumes): meson {band_check}, M* {star_check}")

# ====================================================================== fv
log("fv: finite-volume shifts against exp(-kappa N_x)")
fv = {}
for name, idx in (("plus", 3), ("minus", 4)):
    E = np.array([levels[ns][0][idx] for ns in VOLS])
    L = np.array([ns // 2 for ns in VOLS])
    d = np.diff(E)
    k_eff = np.log(d[:-1] / d[1:])
    if name == "plus":       # MM threshold: 2 E(i kappa_f) = E
        f = lambda kf, e: 2 * Eimag(kf) - e                    # noqa: E731
        dE = lambda kf: dEimag(kf)                             # noqa: E731  d(2E(i k/2))/dk
    else:                    # MM' threshold: E(i q) + E(pi - i q) = E
        ev = (1 + (-1.0) ** nn)
        f = lambda kf, e: float(a_m @ (np.cosh(nn * kf) * ev)) - e          # noqa: E731
        dE = lambda kf: 0.5 * float(a_m @ (nn * np.sinh(nn * kf) * ev))     # noqa: E731
    kap_last = 2 * brentq(lambda z: f(z, E[-1]), 1e-6, 3.0)
    Einf = E[-1] + d[-1] / (np.exp(kap_last) - 1.0)
    kap = 2 * brentq(lambda z: f(z, Einf), 1e-6, 3.0)
    C = -(E - Einf) * np.exp(kap * L)
    # truncation sensitivity of the continued dispersion
    kap_trunc = {}
    for ns in (14, 16, 18):
        x, Em, _ = fine_bands(ns)
        a2 = cos_series(x, Em)
        n2 = np.arange(len(a2))
        if name == "plus":
            g = lambda z: 2 * float(a2 @ np.cosh(n2 * z)) - Einf            # noqa: E731
        else:
            g = lambda z: float(a2 @ (np.cosh(n2 * z) * (1 + (-1.0) ** n2))) - Einf  # noqa: E731
        kap_trunc[str(ns)] = 2 * brentq(g, 1e-6, 3.0)
    fv[name] = dict(Nx=L.tolist(), E=E.tolist(), E_inf=float(Einf),
                    successive_differences=d.tolist(),
                    kappa_eff_from_ratios=k_eff.tolist(),
                    kappa_from_dispersion=float(kap),
                    kappa_from_dispersion_other_volumes=kap_trunc,
                    coefficient_C=C.tolist(),
                    dE_dkappa=float(dE(kap / 2)),
                    threshold=("2M" if name == "plus" else "M + M'(0)"),
                    binding=float((2 * M if name == "plus" else M + Mp) - Einf))
    log(f"  M*_{name}: E_inf {Einf:.9f}, kappa(dispersion) {kap:.5f} "
        f"(other volumes {kap_trunc}), kappa_eff {np.round(k_eff, 4)}, "
        f"C {np.round(C[:-1], 3)}")
# reference: the same successive-difference exponents for M and M'(k = 0)
for name, idx in (("M", 1), ("Mprime_k0", 2)):
    E = np.array([levels[ns][0][idx] for ns in VOLS])
    d = np.diff(E)
    with np.errstate(divide="ignore", invalid="ignore"):
        fv[name] = dict(E=E.tolist(), successive_differences=d.tolist(),
                        kappa_eff_from_ratios=np.log(d[:-1] / d[1:]).tolist())
OUT["fv"] = fv
kap_p = fv["plus"]["kappa_from_dispersion"]
Einf_p = fv["plus"]["E_inf"]
# shift of kappa per exp(-kappa L), against the zero-range value 2 kappa
dk_coef = float(np.mean(fv["plus"]["coefficient_C"][1:5]) / abs(fv["plus"]["dE_dkappa"]))
fv["plus"]["delta_kappa_coefficient"] = dk_coef
fv["plus"]["zero_range_value_2kappa"] = 2 * kap_p
fv["plus"]["ratio_to_zero_range"] = dk_coef / (2 * kap_p)
fv["plus"]["slope_dG_ds_from_fv"] = -0.5 / kap_p * (1 - 2 * kap_p / dk_coef)
# G(-k^2) = k tanh(k L/2):  G'(s*) (-2 k dk) = dk - 2 k e^{-kL}  ->  G' = -(1 - 2k/coef)/(2k)

# ====================================================================== qc
log("qc: p tan(delta) above threshold and continued to the M*_+ level")
E_INEL = M + Mp
pts = []
for ns in VOLS:
    Lx = ns // 2
    for g, r, s in p0[ns]:
        if r > 0.99 and s > 0.99 and 2 * M + 1e-9 < g < E_INEL:
            q = brentq(lambda z: 2 * Efine(z) - g, 1e-9, np.pi)
            p = 2 * q
            delta = (-(p * Lx / 2) + np.pi / 2) % np.pi - np.pi / 2
            pts.append((ns, g, p, delta, -p * np.tan(p * Lx / 2)))
pts = np.array(sorted(pts, key=lambda t: t[2]))
sub = []
for ns in VOLS:
    Lx = ns // 2
    e = levels[ns][0][3]
    k = 2 * brentq(lambda z: 2 * Eimag(z) - e, 1e-6, 3.0)
    sub.append((ns, e, k, k * np.tanh(k * Lx / 2)))
sub = np.array(sub)
s_el, G_el = pts[:, 2] ** 2, pts[:, 4]
s_star, G_star = -kap_p ** 2, kap_p
fits = []
for deg, pmax in ((1, 0.8), (2, 1.2), (2, 1.6), (2, 2.0), (2, 2.7), (3, 1.6),
                  (3, 2.0), (3, 2.7), (4, 2.0), (4, 2.7)):
    m = pts[:, 2] < pmax
    cf = np.polyfit(s_el[m], G_el[m], deg)
    res = G_el[m] - np.polyval(cf, s_el[m])
    h = lambda k: np.polyval(cf, -k * k) - k                   # noqa: E731
    kk = np.linspace(0.05, 3.5, 1400)
    hv = h(kk)
    roots = [float(brentq(h, kk[i], kk[i + 1])) for i in range(len(kk) - 1)
             if hv[i] * hv[i + 1] < 0]
    fits.append(dict(degree=deg, p_max=pmax, n_points=int(m.sum()),
                     a=float(1 / np.polyval(cf, 0.0)),
                     rms=float(np.sqrt(np.mean(res ** 2))),
                     G_at_minus_kappa2=float(np.polyval(cf, s_star)),
                     dG_ds_at_minus_kappa2=float(np.polyval(np.polyder(cf), s_star)),
                     min_of_G_minus_kappa=float(hv.min()),
                     pole_kappa=roots,
                     pole_E=[float(2 * Eimag(k / 2)) for k in roots]))
    log(f"  deg {deg}, p < {pmax} ({int(m.sum())} pts): rms {fits[-1]['rms']:.1e}, "
        f"G(-kappa^2) = {fits[-1]['G_at_minus_kappa2']:.3f} (level: {G_star:.3f}), "
        f"dG/ds = {fits[-1]['dG_ds_at_minus_kappa2']:.3f}, poles at kappa {np.round(roots, 3)}")
# joint fits: elastic levels and the seven sub-threshold points on one curve
joint = []
for deg in (3, 4, 5):
    s_all = np.concatenate([s_el, -sub[:, 2] ** 2])
    G_all = np.concatenate([G_el, sub[:, 3]])
    cf = np.polyfit(s_all, G_all, deg)
    r_el = G_el - np.polyval(cf, s_el)
    r_sub = sub[:, 3] - np.polyval(cf, -sub[:, 2] ** 2)
    joint.append(dict(degree=deg, rms_elastic=float(np.sqrt(np.mean(r_el ** 2))),
                      rms_subthreshold=float(np.sqrt(np.mean(r_sub ** 2))),
                      a=float(1 / np.polyval(cf, 0.0))))
    log(f"  joint deg {deg}: rms elastic {joint[-1]['rms_elastic']:.1e}, "
        f"sub-threshold {joint[-1]['rms_subthreshold']:.1e}")
# cot(delta) = a p + c p^3 continued: needs a kappa - c kappa^3 = 1
ere = []
for nlow in (4, 5):
    cf = np.polyfit(s_el[:nlow], 1.0 / G_el[:nlow], 1)
    ere.append(dict(n_points=nlow, a=float(cf[1]), c=float(cf[0]),
                    cot_over_p_at_minus_kappa2=float(np.polyval(cf, s_star)),
                    required=1.0 / kap_p))
# zero of delta: pole of cot(delta), limit of the cot(delta) series
i0 = int(np.flatnonzero(np.diff(np.sign(G_el)) < 0)[0])
OUT["qc"] = dict(
    note="G = p tan(delta); s = p^2; delta = -p N_x/2 mod pi; p from E = 2E(p) "
         "with the cosine-series dispersion of N_s = 20",
    elastic_points=[dict(Ns=int(a), E=float(b), p=float(c_), delta=float(d_), G=float(e_))
                    for a, b, c_, d_, e_ in pts],
    subthreshold_points=[dict(Ns=int(a), E=float(b), kappa=float(c_), G=float(d_))
                         for a, b, c_, d_ in sub],
    pole_condition=dict(s=s_star, G=G_star),
    slope_from_fv=fv["plus"]["slope_dG_ds_from_fv"],
    elastic_only_fits=fits, joint_fits=joint, cot_series=ere,
    delta_zero_bracket_p=[float(pts[i0, 2]), float(pts[i0 + 1, 2])],
    kappa_over_p_zero=float(kap_p / (0.5 * (pts[i0, 2] + pts[i0 + 1, 2]))))

# ================================================================= content
log("content: Hellmann-Feynman derivatives, operator spans, residues")


def string_op(lat, n, length, kind):
    qa, qb = lat.site_qubit(n), lat.site_qubit(n + length)
    assert n + length <= lat.ns - 1                      # no seam crossing
    mid = {lat.site_qubit(m): "Z" for m in range(n + 1, n + length)}
    links = {lat.link_qubit(m): "Z" for m in range(n, n + length)}
    if kind == "hop":
        terms = [({qa: "X", qb: "X", **mid, **links}, 0.25),
                 ({qa: "Y", qb: "Y", **mid, **links}, 0.25)]
    else:
        terms = [({qa: "Y", qb: "X", **mid, **links}, 0.25),
                 ({qa: "X", qb: "Y", **mid, **links}, -0.25)]
    return pauli_sum(lat.n_qubits, terms)


content = {}
for ns in (12, 16):
    c, w, vecs, lab = ctxs[ns]
    v0 = vecs[0]
    rows = []
    for (g, r, s), v in zip(lab[1:], vecs[1:]):
        dm, dg, dh = c.hf(v, v0)
        rows.append(dict(gap=g, R=int(round(r)), S=int(round(s)), dE_dm0=dm,
                         dE_dg2=dg, dE_deta=dh,
                         check_sum=PROD[0] * dm + PROD[1] * dg + PROD[2] * dh))
    content[str(ns)] = rows
    log(f"  N_s={ns}: gap, (R,S), dE/dm0, dE/dg2, dE/deta")
    for r_ in rows[:9]:
        log(f"     {r_['gap']:.6f} ({r_['R']:+d},{r_['S']:+d}) {r_['dE_dm0']:.4f} "
            f"{r_['dE_dg2']:.4f} {r_['dE_deta']:.4f}")
OUT["content_hellmann_feynman"] = content

c, w, vecs, lab = ctxs[16]
ns, v0 = 16, vecs[0]
s0 = np.vdot(v0, c.S @ v0).real
r0 = np.vdot(v0, c.R @ v0).real
U = c.S / s0


def proj(v, sS, sR=None):
    """Project on S/S_vac = sS (P = 0) and optionally R/R_vac = sR."""
    acc, cur = np.zeros(c.dim, complex), v.astype(complex)
    for _ in range(ns):
        acc += cur
        cur = sS * (U @ cur)
    acc /= ns
    return acc if sR is None else 0.5 * (acc + sR * (c.R @ acc) / r0)


def weights(states, sS, sR, drop):
    P = []
    for v in states:
        u = proj(v, sS, sR)
        for d_ in drop:
            u = u - d_ * np.vdot(d_, u)
        P.append(u)
    Uu, sv, _ = np.linalg.svd(np.array(P).T, full_matrices=False)
    Q = Uu[:, sv > 1e-8 * sv[0]]
    return int(Q.shape[1]), [float(np.linalg.norm(Q.conj().T @ v) ** 2) for v in vecs]


b0 = 2
one1 = [c.sp.apply(string_op(c.lat, b0, 1, k), v0) for k in ("hop", "cur")]
one3 = [c.sp.apply(string_op(c.lat, b0, 3, k), v0) for k in ("hop", "cur")]
assert np.linalg.norm(one1[0] - c.hopb[b0] @ v0) < 1e-12
spans = {}
for sel, drop in (((1, 1), (v0,)), ((-1, -1), ())):
    key = f"R{sel[0]:+d}_S{sel[1]:+d}"
    spans[key] = {}
    for nm, st in (("one_bond", one1), ("three_link_string", one3),
                   ("one_bond_plus_three_link", one1 + one3)):
        rank, wt = weights(st, sel[1], sel[0], drop)
        spans[key][nm] = dict(rank=rank, levels=[
            dict(gap=g, weight=x) for (g, r, s), x in zip(lab, wt)
            if (int(round(r)), int(round(s))) == sel and g > 1e-6])
        log(f"  span {nm} in {key} (rank {rank}): " + ", ".join(
            f"{d_['gap']:.4f}: {d_['weight']:.3f}" for d_ in spans[key][nm]["levels"][:5]))

# products of two single-meson creation operators A^dag(p1) A^dag(p2)|0>,
# A^dag(p) the one-bond combination that best creates the exact band state
band = {}
for j in range(-((c.nx - 1) // 2), c.nx // 2 + 1):
    wk, vk = c.sector(2 * np.pi * j / c.nx, 3 if j else 4)
    V = np.array(vk[(1 if j == 0 else 0):][:2]).T
    V, _ = np.linalg.qr(V)       # the k = pi doublet comes back non-orthogonal
    evU, X = np.linalg.eig(V.conj().T @ (U @ V))
    for m in range(2):
        vec = V @ X[:, m]
        vec /= np.linalg.norm(vec)
        band[int(round(np.angle(evU[m]) * ns / (2 * np.pi))) % ns] = vec


def projU(v, P):
    acc, cur = np.zeros(c.dim, complex), v.astype(complex)
    for n in range(ns):
        acc += np.exp(-1j * P * n) * cur
        cur = U @ cur
    return acc / ns


ops = [c.hopb[b0], c.curb[b0]]
coef, fid = {}, {}
for m, vec in band.items():
    X = [projU(O @ v0, 2 * np.pi * m / ns) for O in ops]
    if m == 0:
        X = [x - v0 * np.vdot(v0, x) for x in X]
    A = np.array(X).T
    cc, *_ = np.linalg.lstsq(A, vec, rcond=None)
    coef[m] = cc / np.linalg.norm(A @ cc)       # A^dag(p)|0> has unit norm
    fid[m] = float(abs(np.vdot(vec, A @ cc)) ** 2 / np.linalg.norm(A @ cc) ** 2)
UdO = [[O @ v0] for O in ops]
for b in range(2):
    for _ in range(1, ns):
        UdO[b].append(U @ UdO[b][-1])
two = {}
SV_CUT = 1e-2          # drops the one nearly null combination (two mesons on one bond)
for Mtot, sS, key in ((0, 1, "S+1"), (ns // 2, -1, "S-1")):
    pairs = sorted({tuple(sorted((m1, (Mtot - m1) % ns))) for m1 in range(ns)})
    st = []
    for m1, m2 in pairs:
        acc = np.zeros(c.dim, complex)
        for d_ in range(ns):
            inner = coef[m2][0] * UdO[0][d_] + coef[m2][1] * UdO[1][d_]
            acc += np.exp(-2j * np.pi * m2 * d_ / ns) * (
                coef[m1][0] * (ops[0] @ inner) + coef[m1][1] * (ops[1] @ inner))
        v = projU(acc, 2 * np.pi * Mtot / ns)
        for x in ([v0] if Mtot == 0 else []) + [band[Mtot]]:
            v = v - x * np.vdot(x, v)
        st.append(v / np.linalg.norm(v))
    A = np.array(st).T
    Uu, sv, _ = np.linalg.svd(A, full_matrices=False)
    Q = Uu[:, sv > SV_CUT * sv[0]]
    lv = []
    for (g, r, s_), v in zip(lab, vecs):
        if int(round(s_)) == sS and 1e-6 < g < 7.2:
            ov = np.abs(A.conj().T @ v) ** 2
            lv.append(dict(gap=g, R=int(round(r)),
                           weight=float(np.linalg.norm(Q.conj().T @ v) ** 2),
                           weight_all_singular_values=float(np.linalg.norm(Uu.conj().T @ v) ** 2),
                           largest_single_overlap=float(ov.max()),
                           overlaps=ov.tolist()))
    two[key] = dict(n_pair_momenta=len(pairs), singular_values=sv.tolist(),
                    rank_above_cut=int(Q.shape[1]), sv_cut=SV_CUT, levels=lv,
                    n_levels_weight_above_0p9=int(sum(x["weight"] > 0.9 for x in lv)))
    log(f"  two-meson product span {key}: singular values {np.round(sv, 4)}, rank "
        f"{Q.shape[1]} above cut; weights " + ", ".join(
            f"{d_['gap']:.4f}: {d_['weight']:.4f}" for d_ in lv))
counting = {}
for ns_ in (8, 10, 12, 14, 16):
    pp = [g for g, r, s_ in p0[ns_] if r > 0.99 and s_ > 0.99 and Mp + 0.1 < g < 7.2]
    mm = [g for g, r, s_ in p0[ns_] if s_ < -0.99 and M + 0.1 < g < 7.2]
    counting[str(ns_)] = dict(Nx=ns_ // 2, highest_P0_level_computed=p0[ns_][-1][0],
                              n_Rp_Sp_between_Mprime_and_7p2=len(pp), levels_Rp_Sp=pp,
                              n_Sm_between_M_and_7p2=len(mm))
    log(f"  counting N_x={ns_ // 2}: (+,+) levels in (M', 7.2): {len(pp)}; S = -1 levels in (M, 7.2): {len(mm)}")
OUT["level_counting"] = counting
OUT["content_spans_Ns16"] = dict(
    one_body=spans, two_meson_operator_products=two,
    single_meson_creation_fidelity=dict(min=min(fid.values()), max=max(fid.values())),
    note="weights are |projection|^2 of each exact P = 0 level on the span, "
         "after projecting the span on the level's (R, S) and removing the "
         "vacuum; the two-meson products A^dag(p1) A^dag(p2)|0> use the "
         "one-bond combination that creates each exact band state, are "
         "projected on S only, have the vacuum and the single-meson state "
         "removed, and are normalized before the singular-value cut")

# residues of the pair interpolator and of the currents
Ohop = c.Hhop
J1u = -sum(c.curb)                                  # sum_b J1_b (eta = 1)
J1s = -sum(((-1) ** b) * c.curb[b] for b in range(ns))
res = {}
for nm, O in (("sum_hop", Ohop), ("uniform_current", J1u), ("staggered_current", J1s)):
    x = O @ v0
    x = x - v0 * np.vdot(v0, x)
    tot = float(np.vdot(x, x).real)
    res[nm] = dict(total=tot, levels=[
        dict(gap=g, R=int(round(r)), S=int(round(s)),
             fraction=float(abs(np.vdot(v, x)) ** 2 / tot))
        for (g, r, s), v in zip(lab[1:], vecs[1:]) if abs(np.vdot(v, x)) ** 2 / tot > 1e-6])
    log(f"  residues of {nm}: " + ", ".join(
        f"{d_['gap']:.4f}: {d_['fraction']:.4f}" for d_ in res[nm]["levels"][:7]))
OUT["content_residues_Ns16"] = res
del ctxs

# ===================================================================== dhk
log("dhk: the same content test at (m0, g2, eta) = (1.0, 0.6, 1.0)")
dhk = {}
for ns in (12, 16):
    c = Ctx(ns, coup=DHK, sym=True)
    w, vecs = c.sector(0.0, 12)
    lab = c.labels(w, vecs)
    rows = []
    for (g, r, s), v in zip(lab[1:], vecs[1:]):
        dm, dg, dh = c.hf(v, vecs[0])
        rows.append(dict(gap=g, R=int(round(r)), S=int(round(s)), dE_dm0=dm,
                         dE_dg2=dg, dE_deta=dh))
    dhk[str(ns)] = rows
    log(f"  N_s={ns}: gap, (R,S), dE/dm0, dE/dg2")
    for r_ in rows[:8]:
        log(f"     {r_['gap']:.6f} ({r_['R']:+d},{r_['S']:+d}) {r_['dE_dm0']:.4f} {r_['dE_dg2']:.4f}")
    del c
dl, dp0 = {}, {}
for ns in VOLS:
    c = Ctx(ns, coup=DHK, sym=True)
    w0, v0s = c.sector(0.0, 10)
    dp0[ns] = c.labels(w0, v0s)
    dl[ns] = {0: w0 - w0[0]}
    for j in range(1, ns // 4 + 1):
        wk, _ = c.sector(2 * np.pi * j / (ns // 2), 3)
        dl[ns][j] = wk - w0[0]
    del c
xd = np.pi * np.arange(11) / 10
Ed = np.array([(dl[20][j][1] if j == 0 else dl[20][j][0]) if 2 * j <= 10
               else (dl[20][10 - j][2] if 10 - j == 0 else dl[20][10 - j][1])
               for j in range(11)])
a_d = cos_series(xd, Ed)
nd = np.arange(11)
Md, Mpd = float(a_d @ np.cos(nd * 0.0)), float(a_d @ np.cos(nd * np.pi))
dfv = {}
for nm, sel, lo in (("plus_lower", (1, 1), 0), ("plus_upper_EB", (1, 1), 1),
                    ("minus_lower", (-1, -1), 0), ("minus_upper", (-1, -1), 1)):
    E = []
    for ns in VOLS:
        cand = [g for g, r, s_ in dp0[ns]
                if abs(r - sel[0]) < 1e-3 and abs(s_ - sel[1]) < 1e-3 and 3.5 < g < 2 * Md - 1e-3]
        E.append(cand[lo] if len(cand) > lo else np.nan)
    E = np.array(E)
    d = np.diff(E)
    with np.errstate(divide="ignore", invalid="ignore"):
        keff = np.log(d[:-1] / d[1:])
    if sel[0] == 1:
        f = lambda z: 2 * float(a_d @ np.cosh(nd * z)) - E[-1]                       # noqa: E731
    else:
        f = lambda z: float(a_d @ (np.cosh(nd * z) * (1 + (-1.0) ** nd))) - E[-1]    # noqa: E731
    try:
        kap = 2 * brentq(f, 1e-6, 4.0)
    except ValueError:
        kap = float("nan")
    dfv[nm] = dict(E=E.tolist(), kappa_eff_from_ratios=keff.tolist(),
                   kappa_from_dispersion=kap,
                   binding=float((2 * Md if sel[0] == 1 else Md + Mpd) - E[-1]))
    log(f"  DHK {nm}: E {np.round(E, 6)}, kappa_eff {np.round(keff, 3)}, kappa(disp) {kap:.4f}")
OUT["dhk"] = dict(content=dhk, M=Md, Mprime_k0=Mpd, twoM=2 * Md, fv=dfv,
                  meson_cos_coeffs=a_d.tolist(),
                  P0_levels={str(ns): [dict(gap=g, R=round(r, 6), S=round(s_, 6))
                                       for g, r, s_ in dp0[ns]] for ns in VOLS})

json.dump(OUT, open("data/round2_mstar.json", "w"), indent=1)
np.savez("data/round2_mstar.npz", elastic=pts, subthreshold=sub, x=x20,
         meson_band=Em20, mstar_band=Es20, meson_cos=a_m, mstar_cos=a_s,
         thresholds=np.array(thr),
         **{f"levels_ns{ns}_j{j}": v for ns in VOLS for j, v in levels[ns].items()})
log("saved data/round2_mstar.json, data/round2_mstar.npz")
