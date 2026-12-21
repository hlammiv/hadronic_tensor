"""Round 3, companion to scripts/round3_ere_analytic.py (items 11, 14).

Two checks that need new exact diagonalization in the gauge-fixed sector
(N_s <= 20 for the scan; N_s = 22, one momentum sector, for the
out-of-sample test).  Nothing existing is modified.

  scan  : how the features of the elastic phase shift move with the couplings.
          For each coupling point: one-meson band over the doubled zone
          (all T2 sectors, N_s = 10..20), the (R, S) = (+, +) P = 0 levels
          inside the two-meson band [2M, 2M'], the single-channel
          quantization condition, and the AAA rational representation of
          F(x) = sin(q) tan(delta), x = cos(p/2).  Reported: scattering
          length, zero of delta, the point delta = -pi/2, the complex pole
          pair of F, the S-matrix poles, against candidate scales
          (free-fermion zero x = i m0/eta, bound-state momenta).
  ns22  : production couplings at N_s = 22, P = 0 sector, lowest 34 levels;
          the in-band elastic levels are identified by proximity to the
          prediction of the global fit to N_s = 10..20
          (data/round3_ere_analytic.npz) and the prediction error is the
          out-of-sample test.

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_ere_xcheck.py scan
  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_ere_xcheck.py ns22
  PYTHONPATH=. .venv/bin/python scripts/round3_ere_xcheck.py post   (no ED;
          model-independent a, r and the zero of delta at each scan point)
Writes / updates data/round3_ere_xcheck.json.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np                                             # noqa: E402
import scipy.sparse as sp                                      # noqa: E402
import scipy.sparse.linalg as spla                             # noqa: E402
from scipy.interpolate import AAA                              # noqa: E402
from scipy.optimize import brentq                              # noqa: E402
from scipy.sparse.csgraph import breadth_first_order           # noqa: E402

from htensor import Z2Lattice                                  # noqa: E402
from htensor.gaugefixed import PhysicalBasis                   # noqa: E402
from htensor.gf_engine import (GFHamiltonian, GFSpace,         # noqa: E402
                               _bloch_to_sector, _sector_hamiltonian)

T0 = time.time()
PATH = "data/round3_ere_xcheck.json"
NCOS = 12
MM = np.arange(NCOS)


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def wrap(r):
    return (r + np.pi / 2) % np.pi - np.pi / 2


class Ctx:
    """Q = 0 gauge-fixed sector with H, T2, the shift symmetry S = T1 C and
    the reflection R (construction of scripts/round2_mstar.py)."""

    def __init__(self, ns, coup):
        self.ns, self.nx, self.coup = ns, ns // 2, coup
        self.lat = Z2Lattice(ns, pbc=True)
        self.sp = s = GFSpace(self.lat)
        self.H = GFHamiltonian(s, *coup)
        dim = self.dim = s.dim
        Hhop = None
        for b in range(ns):
            I, J, sh, sc = s.bond_pairs(b)
            Mh = sp.coo_matrix((0.5 * sh.astype(float), (I, J)),
                               shape=(dim, dim))
            Mh = (Mh + Mh.T).tocsr()
            Hhop = Mh if Hhop is None else Hhop + Mh
        self.Hhop = Hhop.tocsr()
        self.Hmat = (sp.diags(self.H.diag) + coup[2] * self.Hhop).tocsr()
        t, phi = s.translation()
        self.T2 = sp.coo_matrix((phi.astype(float), (t, np.arange(dim))),
                                shape=(dim, dim)).tocsr()
        self.S = self._build_S()
        self.R = self._build_R()

    def _build_S(self):
        s, ns, dim = self.sp, self.ns, self.dim
        mask = (1 << ns) - 1
        zc = (~s.z) & mask
        z2 = ((zc << 1) | (zc >> (ns - 1))) & mask
        h2 = ((1 - s.es[ns - 1]) // 2).astype(np.int64)
        t = s.lut[(z2 << 1) | h2]
        assert np.all(t >= 0), "S left the sector"
        P = sp.coo_matrix((np.ones(dim), (t, np.arange(dim))),
                          shape=(dim, dim)).tocsr()
        Hh = self.Hhop
        Hp = (P @ Hh @ P.T).tocsr()
        assert abs(abs(Hp) - abs(Hh)).max() < 1e-12
        order, pred = breadth_first_order(abs(Hh), 0, directed=False)
        assert len(order) == dim
        o = order[1:]
        p = pred[o]
        ratio = np.asarray(Hh[o, p]).ravel() / np.asarray(Hp[o, p]).ravel()
        d = np.zeros(dim)
        d[order[0]] = 1.0
        for j, pj, r in zip(o, p, ratio):
            d[j] = d[pj] * r
        S = (sp.diags(d) @ P).tocsr()
        assert abs(S @ self.Hmat - self.Hmat @ S).max() < 1e-10
        return S

    def _build_R(self):
        b = PhysicalBasis(self.lat)
        sel = np.flatnonzero(b.q == 0)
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

    def sector(self, k, nlev, tol=1e-12, vecs=True):
        Hk, _, idx = _sector_hamiltonian(self.sp, self.H, k)
        if Hk.shape[0] <= 2500:
            w, v = np.linalg.eigh(Hk.toarray())
            w, v = w[:nlev], v[:, :nlev]
        else:
            w, v = spla.eigsh(Hk, k=nlev, which="SA", tol=tol,
                              ncv=max(3 * nlev, 40))
            o = np.argsort(w)
            w, v = w[o], v[:, o]
        if not vecs:
            return w, None
        return w, [_bloch_to_sector(self.sp, v[:, i], k, idx)
                   for i in range(len(w))]

    def labels(self, w, vecs):
        v0 = vecs[0]
        r0 = np.vdot(v0, self.R @ v0).real
        s0 = np.vdot(v0, self.S @ v0).real
        return [(float(e - w[0]), float(np.vdot(v, self.R @ v).real / r0),
                 float(np.vdot(v, self.S @ v).real / s0))
                for e, v in zip(w, vecs)]


# ------------------------------------------------------- analysis helpers
def spoles_from_F(zeros, poles, gain):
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


def features(xx, ff, rtol=3e-4):
    r = AAA(xx, ff, rtol=rtol)
    pol, res_, zer = r.poles(), r.residues(), r.roots()
    f = dict(n_support=int(len(r.support_points)),
             max_rel_err=float(np.abs(r(xx) - ff).max() / np.abs(ff).max()))
    f["p_pole"] = sorted(float(2 * np.arccos(t.real))
                         for t, w_ in zip(pol, res_)
                         if abs(t.imag) < 1e-8 and abs(t.real) < 1
                         and abs(w_) > 1e-3)
    f["p_zeros"] = sorted(float(2 * np.arccos(t.real)) for t in zer
                          if abs(t.imag) < 1e-8 and abs(t.real) < 1
                          and min(abs(t - pol)) > 1e-3)
    f["cpoles"] = [[float(t.real), float(t.imag), float(abs(w_))]
                   for t, w_ in zip(pol, res_) if t.imag > 1e-6
                   and abs(t) < 3 and abs(w_) > 1e-3]
    f["real_poles_outside"] = [[float(t.real), float(abs(w_))]
                               for t, w_ in zip(pol, res_)
                               if abs(t.imag) < 1e-8 and 1 <= abs(t.real) < 5]
    f["a"] = float(np.real(1 / (2 * r(1.0))))
    x0 = xx[len(xx) // 2]
    gain = (r(x0) * np.prod(x0 - pol) / np.prod(x0 - zer)).real
    zr = spoles_from_F(zer, pol, gain)
    f["kappa_below"] = sorted(float(-2 * np.log(t.real)) for t in zr
                              if abs(t.imag) < 1e-7 and 0 < t.real < 1)
    f["kappa_above"] = sorted(float(-2 * np.log(-t.real)) for t in zr
                              if abs(t.imag) < 1e-7 and -1 < t.real < 0)
    qc = [-1j * np.log(t) for t in zr if abs(t.imag) >= 1e-7]
    f["S_lower_p"] = [[float(2 * t.real), float(2 * t.imag)] for t in qc
                      if t.imag < -1e-3 and t.real > 0]
    return f, r


def analyse(tag, coup, vols, nlev):
    m0, g2, eta = coup
    log(f"=== {tag}: (m0, g2, eta) = {coup}")
    unf, p0lev = {}, {}
    for ns in vols:
        c = Ctx(ns, coup)
        nx = ns // 2
        w0, v0 = c.sector(0.0, nlev[ns])
        lab = c.labels(w0, v0)
        p0lev[ns] = lab
        one = [g for g, r, s in lab[1:3]]
        assert one[1] < 2 * one[0], "second k = 0 level is not one-meson"
        unf.setdefault(round(0.0, 9), []).append((ns, one[0]))
        unf.setdefault(round(np.pi, 9), []).append((ns, one[1]))
        for j in range(1, nx // 2 + 1):
            wk, _ = c.sector(2 * np.pi * j / nx, 3, vecs=False)
            g = wk - w0[0]
            kq = np.pi * j / nx                       # q = k/2
            unf.setdefault(round(kq, 9), []).append((ns, g[0]))
            unf.setdefault(round(np.pi - kq, 9), []).append((ns, g[1]))
        log(f"  N_s = {ns}: dim {c.dim}, highest P = 0 gap computed "
            f"{lab[-1][0]:.4f}")
        del c
    qq = np.array(sorted(unf))
    eq = np.array([max(unf[q])[1] for q in qq])
    A = np.cos(np.outer(qq, MM))
    cc, *_ = np.linalg.lstsq(A, eq, rcond=None)
    resid = float(np.abs(A @ cc - eq).max())
    Eq = lambda q: float(np.cos(q * MM) @ cc)                  # noqa: E731
    M, Mp = Eq(0.0), Eq(np.pi)
    mono = bool(np.all(np.diff([Eq(t) for t in np.linspace(0, np.pi, 400)])
                       > 0))
    out = dict(coup=list(coup), M=M, Mprime=Mp, twoM=2 * M, band_top=2 * Mp,
               disp_points=len(qq), disp_resid=resid, monotonic=mono,
               threeM=3 * M, m0_over_eta=m0 / eta,
               cos_coeffs=[float(t) for t in cc])
    log(f"  M = {M:.5f}, M' = {Mp:.5f}; band [{2*M:.4f}, {2*Mp:.4f}]; "
        f"dispersion resid {resid:.1e}, monotonic {mono}; 3M = {3*M:.4f}")
    if not mono:
        out["note"] = "dispersion not monotonic on (0, pi): inversion skipped"
        return out
    rows, counts, outside, complete = [], {}, {}, {}
    for ns in vols:
        L = ns // 2
        lab = p0lev[ns]
        complete[ns] = bool(lab[-1][0] > 2 * Mp)
        inb = [g for g, r, s in lab if r > 0.99 and s > 0.99
               and 2 * M + 1e-9 < g < 2 * Mp - 1e-9]
        outside[ns] = [g for g, r, s in lab if r > 0.99 and s > 0.99
                       and g > 1.2 * Mp and not (2 * M < g < 2 * Mp)]
        counts[ns] = len(inb)
        for g in inb:
            q = brentq(lambda t: 2 * Eq(t) - g, 1e-9, np.pi - 1e-9)
            p = 2 * q
            dl = wrap(-p * L / 2)
            rows.append((ns, g, p, dl))
    rows = np.array(sorted(rows, key=lambda r: r[2]))
    out["levels"] = rows.tolist()
    out["inband_counts"] = {str(k): int(v) for k, v in counts.items()}
    out["complete_to_band_top"] = {str(k): v for k, v in complete.items()}
    out["plus_plus_outside_band"] = {str(k): [float(t) for t in v]
                                     for k, v in outside.items()}
    log(f"  in-band (+,+) counts {counts} (N_x - 2: "
        f"{ {ns: ns//2 - 2 for ns in vols} }); complete {complete}")
    log(f"  (+,+) levels outside the band: "
        f"{ {k: np.round(v, 4).tolist() for k, v in outside.items()} }")
    NSv, P, D = rows[:, 0].astype(int), rows[:, 2], rows[:, 3]
    X = np.cos(P / 2)
    F = np.sin(P / 2) * np.tan(D)
    f, r = features(X, F)
    # leave one volume out
    lovo, cp_l = [], []
    for v in vols:
        keep = NSv != v
        try:
            fv, rv = features(X[keep], F[keep])
        except Exception:
            continue
        pe = wrap(np.arctan2(np.real(rv(X[~keep])), np.sin(P[~keep] / 2))
                  - D[~keep])
        lovo.extend(pe)
        if fv["cpoles"]:
            cp_l.append(min(fv["cpoles"], key=lambda t: abs(
                complex(t[0], t[1]) - complex(*(f["cpoles"][0][:2]
                                                if f["cpoles"] else (0, 1))))))
    f["lovo_rms"] = float(np.sqrt(np.mean(np.square(lovo))))
    f["lovo_max"] = float(np.max(np.abs(lovo)))
    f["cpole_lovo"] = cp_l
    out["aaa"] = f
    # energies of the S-matrix poles
    Eim = lambda k: 2 * float(np.cosh(k / 2 * MM) @ cc)        # noqa: E731
    Eab = lambda k: 2 * float(((-1.0) ** MM * np.cosh(k / 2 * MM)) @ cc)  # noqa: E731
    out["E_below_pred"] = [Eim(k) for k in f["kappa_below"]]
    out["E_above_pred"] = [Eab(k) for k in f["kappa_above"] if k < 4]
    log(f"  AAA: {f['n_support']} support points, rel err "
        f"{f['max_rel_err']:.1e}, LOVO rms {f['lovo_rms']:.1e} (max "
        f"{f['lovo_max']:.1e}); a = {f['a']:.4f}; zeros of delta at p = "
        f"{np.round(f['p_zeros'], 4)}; delta = pi/2 mod pi at p = "
        f"{np.round(f['p_pole'], 4)}")
    log(f"  complex poles of F (x, |res|): {np.round(f['cpoles'], 3).tolist()}"
        f"; LOVO: {np.round(cp_l, 3).tolist()}")
    log(f"  free-fermion zero x = i m0/eta = {m0/eta:.3f} i;  real poles "
        f"outside the band (x, |res|): "
        f"{np.round(f['real_poles_outside'], 3).tolist()}")
    log(f"  S-matrix poles: below band E = {np.round(out['E_below_pred'], 4)}"
        f", above band E = {np.round(out['E_above_pred'], 4)}; lower half "
        f"plane p = {np.round(f['S_lower_p'], 3).tolist()}")
    return out


COUPLINGS = [
    ("prod", (0.7, 1.1, 1.3)),
    ("m0=0.5", (0.5, 1.1, 1.3)),
    ("m0=0.9", (0.9, 1.1, 1.3)),
    ("m0=1.1", (1.1, 1.1, 1.3)),
    ("g2=0.7", (0.7, 0.7, 1.3)),
    ("g2=1.6", (0.7, 1.6, 1.3)),
    ("eta=1.0", (0.7, 1.1, 1.0)),
    ("eta=1.6", (0.7, 1.1, 1.6)),
    ("dhk", (1.0, 0.6, 1.0)),
    ("cgkel", (0.1, 2.0, 1.0)),
]
VOLS = (10, 12, 14, 16, 18, 20)
NLEV = {10: 20, 12: 22, 14: 24, 16: 26, 18: 28, 20: 30}

try:
    OUT = json.load(open(PATH))
except FileNotFoundError:
    OUT = {}

mode = sys.argv[1] if len(sys.argv) > 1 else "scan"
if mode == "scan":
    want = sys.argv[2:] or [t for t, _ in COUPLINGS]
    for tag, coup in COUPLINGS:
        if tag not in want:
            continue
        try:
            OUT.setdefault("scan", {})[tag] = analyse(tag, coup, VOLS, NLEV)
        except AssertionError as ex:
            log(f"  {tag}: skipped ({ex})")
            OUT.setdefault("scan", {})[tag] = dict(coup=list(coup),
                                                   skipped=str(ex))
        json.dump(OUT, open(PATH, "w"), indent=1)
elif mode == "ns22":
    d = np.load("data/round3_ere_analytic.npz")
    cc = d["cos_coeffs"]
    Eq = lambda q: float(np.cos(q * np.arange(len(cc))) @ cc)   # noqa: E731
    ok = d["used34"]
    X, P, D = np.cos(d["p"][ok] / 2), d["p"][ok], d["delta"][ok]
    r = AAA(X, np.sin(P / 2) * np.tan(D), rtol=3e-4)
    L = 11
    # predicted levels: p L + 2 delta(p) = 2 pi n on a fine grid
    pg = np.linspace(1e-3, 2 * np.pi - 1e-3, 200001)
    dg = np.unwrap(2 * np.arctan2(np.real(r(np.cos(pg / 2))),
                                  np.sin(pg / 2))) / 2
    dg += np.pi * np.round((np.pi / 2 - dg[0]) / np.pi)
    f = pg * L + 2 * dg
    pred = []
    for n in range(1, L - 1):
        i = np.where((f[:-1] - 2 * np.pi * n) * (f[1:] - 2 * np.pi * n) <= 0)[0]
        for ii in i:
            pp = pg[ii] + (2 * np.pi * n - f[ii]) * (pg[ii + 1] - pg[ii]) \
                / (f[ii + 1] - f[ii])
            pred.append((n, pp, 2 * Eq(pp / 2)))
    log(f"N_s = 22 predictions from the N_s = 10..20 fit: "
        f"{[(n, round(e, 6)) for n, p, e in pred]}")
    space = GFSpace(Z2Lattice(22, pbc=True))
    H = GFHamiltonian(space, 0.7, 1.1, 1.3)
    Hk, _, idx = _sector_hamiltonian(space, H, 0.0)
    log(f"N_s = 22, P = 0 sector dimension {Hk.shape[0]}")
    nlev = int(sys.argv[2]) if len(sys.argv) > 2 else 34
    w = np.sort(spla.eigsh(Hk, k=nlev, which="SA", tol=1e-11,
                           ncv=3 * nlev)[0])
    g = w - w[0]
    log(f"gaps: {np.round(g, 6).tolist()}")
    res = []
    for n, pp, e in pred:
        j = int(np.argmin(np.abs(g - e)))
        others = np.delete(g, j)
        res.append(dict(n=n, p_pred=float(pp), E_pred=float(e),
                        E_ed=float(g[j]), diff=float(e - g[j]),
                        nearest_other_level=float(
                            others[np.argmin(np.abs(others - e))])))
        log(f"  n = {n}: predicted {e:.6f}, nearest ED level {g[j]:.6f}, "
            f"diff {e - g[j]:+.1e}; next nearest level "
            f"{res[-1]['nearest_other_level']:.6f}")
    OUT["ns22"] = dict(gaps=[float(t) for t in g], matches=res,
                       highest_gap=float(g[-1]),
                       note="levels above highest_gap were not computed")
    json.dump(OUT, open(PATH, "w"), indent=1)
elif mode == "post":
    # model-independent threshold and zero parameters at each scan point:
    # a from polynomials of G = p tan(delta) in s = p^2 on p < 1.3 and 1.6,
    # the zero of delta from local interpolation between the bracketing
    # levels.  Reads the levels stored by the scan; no diagonalization.
    post = {}
    print(" tag        a (4 fits: min..max)   r=2G'(0)  p0       p0*a    "
          "r/a     N_x - count  K pole x (AAA)        m0/eta")
    for tag, v in OUT["scan"].items():
        if "levels" not in v:
            continue
        r_ = np.array(v["levels"])
        P, D = r_[:, 2], r_[:, 3]
        G, S = P * np.tan(D), P ** 2
        aa, bb = [], []
        for pmax, deg in ((1.0, 2), (1.3, 2), (1.3, 3), (1.6, 3)):
            k = P < pmax
            if k.sum() < deg + 2:
                continue
            co = np.polyfit(S[k], G[k], deg)
            aa.append(1 / co[-1])
            bb.append(co[-2])
        i = np.where((D[:-1] > 0) & (D[1:] <= 0)
                     & (np.abs(D[:-1] - D[1:]) < 1.0))[0]
        p0 = None
        if len(i):
            ii = i[0]
            sl = slice(max(ii - 1, 0), ii + 3)
            co = np.polyfit(P[sl], D[sl], len(P[sl]) - 1)
            rt = [x.real for x in np.roots(co)
                  if abs(x.imag) < 1e-9 and P[ii] <= x.real <= P[ii + 1]]
            p0 = float(rt[0]) if rt else None
        cnt = v["inband_counts"]
        miss = sorted({int(k) // 2 - c for k, c in cnt.items()})
        if len(miss) > 1:
            p0 = None      # level count irregular: not one elastic channel
        a_med = float(np.median(aa))
        r_med = float(2 * np.median(bb))
        p0_two = (float(np.sqrt(-2 / (a_med * r_med)))
                  if a_med * r_med < 0 else None)
        cp = v["aaa"]["cpoles"]
        post[tag] = dict(
            coup=v["coup"], a=a_med, a_range=[float(min(aa)), float(max(aa))],
            r_eff=float(2 * np.median(bb)), p0=p0,
            p0_times_a=None if p0 is None else p0 * a_med,
            p0_two_term=p0_two,
            p0_over_two_term=(None if p0 is None or p0_two is None
                              else p0 / p0_two),
            r_over_a=float(2 * np.median(bb) * a_med),
            Nx_minus_inband_count=miss, K_poles_x=cp,
            aaa_lovo_rms=v["aaa"]["lovo_rms"], m0_over_eta=v["m0_over_eta"],
            plus_plus_outside_band_ns20=v["plus_plus_outside_band"]["20"],
            band=[v["twoM"], v["band_top"]])
        print(f" {tag:9s}  {min(aa):.4f}..{max(aa):.4f}   "
              f"{2*np.median(bb):+.4f}  "
              f"{p0 if p0 is not None else float('nan'):.4f}   "
              f"{(p0 or float('nan'))*a_med:.4f}  "
              f"{2*np.median(bb)*a_med:+.4f}  {miss}  two-term p0 "
              f"{p0_two if p0_two else float('nan'):.4f} ratio "
              f"{(p0 or float('nan'))/(p0_two or float('nan')):.4f}  "
              f"{np.round(cp, 3).tolist()} (LOVO rms "
              f"{v['aaa']['lovo_rms']:.0e})  {v['m0_over_eta']:.3f}")
    OUT["post"] = post
    # the (+, +) level just above the two-meson band at production:
    # infinite-volume limit, against the pole predicted by the in-band fit
    from scipy.optimize import least_squares
    ms = json.load(open("data/round2_mstar.json"))
    top = OUT["scan"]["prod"]["band_top"]
    lev = {}
    for ns_, v in ms["symmetry"].items():
        c = [t["gap"] for t in v["P0_levels"] if t["R"] > 0 and t["S"] > 0
             and top < t["gap"] < top + 0.03]
        if c:
            lev[int(ns_) // 2] = c[0]
    if "ns22" in OUT:
        g22 = np.array(OUT["ns22"]["gaps"])
        lev[11] = float(g22[(g22 > top) & (g22 < top + 0.03)][0])
    Nv = np.array(sorted(lev))
    Ev = np.array([lev[n] for n in Nv])
    ab = dict(levels={int(n): float(e) for n, e in zip(Nv, Ev)}, band_top=top,
              predicted_by_inband_fit=OUT["scan"]["prod"]["E_above_pred"][:1])
    for nmin in (5, 6, 7):
        m = Nv >= nmin
        sol = least_squares(lambda t: t[0] + t[1] * np.exp(-t[2] * Nv[m])
                            - Ev[m], [top + 0.002, 0.01, 0.3], xtol=1e-14,
                            ftol=1e-14)
        ab[f"fit_Nx_ge_{nmin}"] = dict(E_inf=float(sol.x[0]),
                                       kappa=float(sol.x[2]),
                                       max_resid=float(np.abs(sol.fun).max()))
        print(f" level above the band, N_x >= {nmin}: E_inf = {sol.x[0]:.5f}"
              f" ({sol.x[0]-top:+.5f} above the top), rate {sol.x[2]:.3f}; "
              f"in-band fit predicts {ab['predicted_by_inband_fit']}")
    OUT["post_above_band"] = ab
    json.dump(OUT, open(PATH, "w"), indent=1)
log("done")
