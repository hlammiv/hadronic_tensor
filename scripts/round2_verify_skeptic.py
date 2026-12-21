"""Round-2 verifier (scattering skeptic): independent re-derivation of the
production threshold fit cot(delta) = a p + c p^3.

Independent of scripts/round2_ere.py (not imported, not read for method).

  A. Fit on the stored points data/csv/phase_shifts_6vol.csv (the review's
     number).
  B. One-meson dispersion from data/deep_levels_ns{8..20}.npz (both branches,
     unfolded onto the doubled zone), interpolated three independent ways,
     with leave-volume-out cross-validation; compared with the six-knot
     clamped spline of scripts/phase_shifts_v2.py.
  C. Re-inversion of the 16 elastic levels (raw energies from deep_levels,
     not the 4-digit CSV) and the same fits; window, order and form scans.
  D. (optional, argv "oos") out-of-sample test at N_s = 22: one-meson
     energy at k = 2 pi/11 (inside the gap 0 < k < 2 pi/10 where no fitted
     datum exists) and the lowest elastic level at N_x = 11, against the
     predictions of each dispersion and each fit.

  E. cot(delta)/p intercepts from the lowest levels (is the two-term window
     fit centred?).
  G. kappa from 2E(i kappa) = M*_+ and polynomial fits of p tan(delta) in
     p^2 continued to p^2 = -kappa^2; the same fits give 1/a at p = 0.
  F. Single-channel test above E_MM' = 6.030: the (R,S) = (+,+) levels of
     data/round2_mstar.json up to the top of the unfolded band, inverted
     with the same quantization condition, leave-one-volume-out collapse.
  H. Chai et al. elastic point: 2E at k-bar = 8 x 2 pi/30 against the
     -pi/2 crossing.

  PYTHONPATH=. .venv/bin/python scripts/round2_verify_skeptic.py [oos]
Writes data/round2_verify_skeptic.json
"""
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline, BarycentricInterpolator
from scipy.optimize import brentq

OUT = {}
VOLS = (8, 10, 12, 14, 16, 18, 20)
E_INEL = 6.0304


def fit_lin(X, y):
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ c
    return c, float(np.sqrt(np.mean(r**2)))


def ere_scan(p, d, label):
    """cot(delta) = a p + c p^3 (and variants) on growing windows."""
    o = np.argsort(p)
    p, d = p[o], d[o]
    res = {}
    print(f"\n[{label}] cot(delta) = a p + c p^3")
    print("  npts  p_max     a        c      rms(cot)")
    for n in range(3, len(p) + 1):
        pp, cc = p[:n], 1 / np.tan(d[:n])
        (a, c), rms = fit_lin(np.column_stack([pp, pp**3]), cc)
        res[f"n{n}"] = dict(p_max=float(pp[-1]), a=float(a), c=float(c), rms=rms)
        print(f"  {n:3d}  {pp[-1]:.4f}  {a:+.4f}  {c:+.4f}  {rms:.2e}")
    # variants on the three near-threshold windows
    var = {}
    for n in (3, 4, 5):
        pp, dd = p[:n], d[:n]
        cc = 1 / np.tan(dd)
        (a2, _), _ = fit_lin(np.column_stack([pp, pp**3]), cc)
        var[f"two_term_n{n}"] = float(a2)
        if n >= 4:
            (a3, _, _), _ = fit_lin(np.column_stack([pp, pp**3, pp**5]), cc)
            var[f"three_term_n{n}"] = float(a3)
        # reciprocal: p tan(delta) = 1/a + s p^2
        (ia, _), _ = fit_lin(np.column_stack([np.ones(n), pp**2]), pp * np.tan(dd))
        var[f"recip_n{n}"] = float(1 / ia)
        # free threshold value: delta = d0 - a p + b p^3  (not an ERE; only
        # to test delta(0) = pi/2)
        if n >= 4:
            (d0, a1, _), _ = fit_lin(np.column_stack([np.ones(n), -pp, pp**3]), dd)
            var[f"delta0_free_n{n}"] = float(d0)
            # free constant in cot(delta): cot = b0 + a p + c p^3
            (b0, a4, _), _ = fit_lin(np.column_stack([np.ones(n), pp, pp**3]), cc)
            var[f"cot_const_n{n}"] = float(b0)
            var[f"a_with_const_n{n}"] = float(a4)
    res["variants"] = var
    print("  variants:", {k: round(v, 4) for k, v in var.items()})
    return res


# ---------------------------------------------------------------- A. CSV
csv = np.loadtxt("data/csv/phase_shifts_6vol.csv", delimiter=",", comments="#",
                 skiprows=4)
OUT["A_csv"] = ere_scan(csv[:, 2], csv[:, 4], "A: stored CSV points")

# ------------------------------------------------- B. one-meson dispersion
# unfolded fine-zone variable q = k/2 (lower branch) or pi - k/2 (folded
# branch); a level belongs to the one-meson set if gap < 3.4
pts = {}
for ns in VOLS:
    d = np.load(f"data/deep_levels_ns{ns}.npz")
    L = ns // 2
    g, ph = d["gaps"], d["phases"]
    j = np.round(np.angle(np.exp(1j * ph)) * L / (2 * np.pi)).astype(int)
    one = (g > 1.0) & (g < 3.4)
    per_k = {}
    for gg, jj in zip(g[one], np.abs(j[one])):
        per_k.setdefault(int(jj), []).append(float(gg))
    q, e = [], []
    for jj, lev in per_k.items():
        lev = sorted(set(np.round(lev, 10)))
        k = 2 * np.pi * jj / L
        # lowest = lower branch, highest = folded branch (equal at k = pi)
        q.append(k / 2); e.append(lev[0])
        if len(lev) > 1:
            q.append(np.pi - k / 2); e.append(lev[-1])
    pts[ns] = (np.array(q), np.array(e))


def cos_fit(q, e, nterm):
    X = np.column_stack([np.cos(m * q) for m in range(nterm)])
    c, *_ = np.linalg.lstsq(X, e, rcond=None)
    return c


def cos_eval(c, q):
    q = np.atleast_1d(q)
    return np.column_stack([np.cos(m * q) for m in range(len(c))]) @ c


def pooled(vols):
    q = np.concatenate([pts[v][0] for v in vols])
    e = np.concatenate([pts[v][1] for v in vols])
    # dedupe (use the largest volume's value for repeated q)
    out = {}
    for v in sorted(vols):
        for qq, ee in zip(*pts[v]):
            out[round(float(qq), 9)] = float(ee)
    qs = np.array(sorted(out))
    return qs, np.array([out[x] for x in qs])


# volumes with one-meson energies converged (N_s >= 12, review HF-8)
conv = (12, 14, 16, 18, 20)
qa, ea = pooled(conv)
print(f"\n[B] one-meson points pooled over N_s = {conv}: {len(qa)} distinct q")

disp = {}
# (i) cosine series in q, several orders
for nt in (9, 10, 11, 12, 13, 14):
    c = cos_fit(qa, ea, nt)
    disp[f"cos{nt}"] = (lambda qq, c=c: cos_eval(c, qq))
    print(f"  cos series {nt:2d} terms: max resid {np.abs(cos_eval(c, qa) - ea).max():.1e}"
          f"  |c_last| = {abs(c[-1]):.1e}")
# (ii) cosine series for E^2 (relativistic-like form)
for nt in (10, 12):
    c = cos_fit(qa, ea**2, nt)
    disp[f"sqcos{nt}"] = (lambda qq, c=c: np.sqrt(cos_eval(c, qq)))
# (iii) N_s = 20 points only (11 points), exact trigonometric interpolant
q20, e20 = pts[20]
o = np.argsort(q20); q20, e20 = q20[o], e20[o]
c20 = np.linalg.solve(np.column_stack([np.cos(m * q20) for m in range(len(q20))]), e20)
disp["trig_ns20_only"] = (lambda qq, c=c20: cos_eval(c, qq))
# (iv) polynomial in x = cos q through the N_s = 20 points (barycentric)
bary = BarycentricInterpolator(np.cos(q20), e20)
disp["bary_ns20_only"] = (lambda qq: bary(np.cos(np.atleast_1d(qq))))
# old six-knot clamped spline of phase_shifts_v2.py (in k)
k_ed = np.array([0.0, 1.2566, 1.5708, 2.0944, 2.5133, np.pi])
e_ed = np.array([2.7451, 2.8188, 2.8560, 2.9275, 2.9886, 3.0778])
SPL = CubicSpline(k_ed, e_ed, bc_type=((1, 0.0), (1, 0.0)))

# cross-validation: N_s = 20-only interpolant against other volumes
cv = {}
for v in (12, 14, 16, 18):
    dv = np.abs(disp["trig_ns20_only"](pts[v][0]) - pts[v][1]).max()
    cv[f"ns{v}"] = float(dv)
print("  N_s=20-only trig interpolant vs other volumes (max dev):",
      {k: f"{x:.1e}" for k, x in cv.items()})
OUT["B_crossval_ns20only"] = cv
# leave-one-volume-out for cos12
lovo = {}
for v in conv:
    q_, e_ = pooled(tuple(x for x in conv if x != v))
    c = cos_fit(q_, e_, 12)
    lovo[f"ns{v}"] = float(np.abs(cos_eval(c, pts[v][0]) - pts[v][1]).max())
print("  cos12 leave-one-volume-out (max dev):", {k: f"{x:.1e}" for k, x in lovo.items()})
OUT["B_lovo_cos12"] = lovo

# spline against actual one-meson energies (lower branch, k = 2q <= pi)
print("  six-knot spline minus ED one-meson energy:")
spl_err = {}
for qq, ee in zip(qa, ea):
    k = 2 * qq
    if 0 < k <= np.pi + 1e-9:
        spl_err[f"{k:.4f}"] = float(SPL(k) - ee)
for k in list(spl_err)[:8]:
    print(f"    k = {k}: {spl_err[k]:+.2e}")
OUT["B_spline_minus_ed"] = spl_err
# spread among independent interpolants inside the data gap 0 < k < 0.628
kk = np.linspace(0.05, 0.62, 40)
ref = disp["cos12"](kk / 2)
gap_spread = {n: float(np.abs(f(kk / 2) - ref).max()) for n, f in disp.items()}
print("  max |E_interp - E_cos12| on 0.05 < k < 0.62:",
      {k: f"{x:.1e}" for k, x in gap_spread.items()})
print(f"  spline - cos12 on the same range: max {np.abs(SPL(kk) - ref).max():.2e}")
OUT["B_gap_spread_vs_cos12"] = gap_spread
m_kin = {n: float(1 / ((f(np.array([0.01]))[0] - f(np.array([0.0]))[0]) * 2 / 0.02**2))
         for n, f in disp.items()}   # E = M + k^2/(2 m), k = 2q
print("  kinetic mass:", {k: round(x, 3) for k, x in m_kin.items()},
      " spline:", round(float(1 / SPL(0.0, 2)), 3))
OUT["B_kinetic_mass"] = m_kin
OUT["B_kinetic_mass_spline"] = float(1 / SPL(0.0, 2))


# ---------------------------------------------------- C. re-inversion
def levels():
    """(ns, E2, n) for P = 0, R = +1 (vacuum-normalized) levels in the
    elastic window, counted up from n = 0; raw energies."""
    rows = []
    for ns in VOLS:
        d = np.load(f"data/deep_levels_ns{ns}.npz")
        g, ph = d["gaps"], d["phases"]
        r = d["refl"] * d["refl"][0]
        sel = [gg for gg, pp, rr in zip(g, ph, r)
               if abs(np.angle(np.exp(1j * pp))) < 1e-4 and rr > 0.99
               and 2 * 2.7451902 < gg < E_INEL]
        for n, E2 in enumerate(sorted(sel)):
            rows.append((ns, float(E2), n))
    return rows


LEV = levels()
assert len(LEV) == 16, len(LEV)
# raw levels against the CSV energies
dE = max(abs(E2 - c) for (_, E2, _), c in zip(sorted(LEV), csv[np.lexsort((csv[:, 1], csv[:, 0])), 1]))
print(f"\n[C] 16 levels recovered; max |E2 - CSV E2| = {dE:.1e} (CSV is 4-digit)")


def invert(Efun, lev=LEV):
    """Efun(k): one-meson energy at physical momentum k."""
    P, D = [], []
    for ns, E2, n in lev:
        L = ns // 2
        p = brentq(lambda k: 2 * float(Efun(k)) - E2, 1e-9, np.pi)
        dl = (2 * np.pi * n - p * L) / 2
        dl = (dl + np.pi / 2) % np.pi - np.pi / 2
        P.append(p); D.append(dl)
    return np.array(P), np.array(D)


C = {}
p_s, d_s = invert(lambda k: SPL(k))
o = np.lexsort((csv[:, 1], csv[:, 0]))
print(f"  spline re-inversion vs CSV: max |dp| = {np.abs(np.sort(p_s) - np.sort(csv[:, 2])).max():.1e}")
C["spline_raw_levels"] = ere_scan(p_s, d_s, "C: raw levels, six-knot spline (old conversion)")
a_all = {}
for name, f in disp.items():
    p_r, d_r = invert(lambda k, f=f: f(np.array([k / 2]))[0])
    if name == "cos12":
        C["cos12"] = ere_scan(p_r, d_r, "C: raw levels, cos12 dispersion")
        P_REF, D_REF = p_r, d_r
        sh = d_s - d_r
        oo = np.argsort(p_r)
        print("  delta(spline) - delta(cos12), by increasing p:", np.round(sh[oo], 4))
        C["delta_shift_spline_minus_cos12"] = [float(x) for x in sh[oo]]
        C["points_cos12"] = [[int(l[0]), l[1], float(pp), int(l[2]), float(dd)]
                             for l, pp, dd in zip(LEV, p_r, d_r)]
    o = np.argsort(p_r)
    pp, cc = p_r[o][:4], 1 / np.tan(d_r[o][:4])
    (a, c), rms = fit_lin(np.column_stack([pp, pp**3]), cc)
    a_all[name] = dict(a=float(a), c=float(c), rms=rms, p_max=float(pp[-1]))
print("\n  four-lowest-level two-term fit, by dispersion interpolant:")
for k, v in a_all.items():
    print(f"    {k:16s} a = {v['a']:.5f}  c = {v['c']:+.4f}  rms = {v['rms']:.1e}  p_max = {v['p_max']:.4f}")
C["a_by_dispersion"] = a_all

# sensitivity of a to an error in the dispersion: shift E(k) by eps k^2 (a
# kinetic-mass error) and by a constant relative error in E - M
sens = {}
f0 = disp["cos12"]
M0_ = float(f0(np.array([0.0]))[0])
for rel in (-0.023, -0.01, -0.001, 0.001, 0.01, 0.023):
    p_r, d_r = invert(lambda k: M0_ + (1 + rel) * (f0(np.array([k / 2]))[0] - M0_))
    o = np.argsort(p_r)
    pp, cc = p_r[o][:4], 1 / np.tan(d_r[o][:4])
    (a, c), rms = fit_lin(np.column_stack([pp, pp**3]), cc)
    sens[f"{rel:+.3f}"] = float(a)
print("  a under a relative error in E(k) - M:", {k: round(v, 4) for k, v in sens.items()})
C["a_vs_relative_dispersion_error"] = sens

# zero crossing of delta, local interpolation in p (no ERE)
o = np.argsort(P_REF)
pr, dr = P_REF[o], D_REF[o]
i = np.where((dr[:-1] > 0) & (dr[1:] < 0))[0][0]
cross = {}
for w in (1, 2, 3):
    sl = slice(max(i - w + 1, 0), i + w + 1)
    co = np.polyfit(pr[sl], dr[sl], min(len(pr[sl]) - 1, 3))
    rts = np.roots(co)
    rt = [x.real for x in rts if abs(x.imag) < 1e-9 and pr[i] < x.real < pr[i + 1]][0]
    cross[f"w{w}"] = dict(p0=float(rt), E0=float(2 * f0(np.array([rt / 2]))[0]))
print("  zero crossing (local polynomial through 2, 4, 6 nearest levels):", cross)
C["zero_crossing"] = cross
OUT["C"] = C

# ---------------------------------------------- D. out-of-sample, N_s = 22
if len(sys.argv) > 1 and sys.argv[1] == "oos":
    import time
    from htensor import Z2Lattice
    from htensor.gf_engine import GFSpace, GFHamiltonian, _sector_hamiltonian
    import scipy.sparse.linalg as spla
    ns = int(sys.argv[2]) if len(sys.argv) > 2 else 22
    L = ns // 2
    t0 = time.time()
    space = GFSpace(Z2Lattice(ns, pbc=True))
    H = GFHamiltonian(space, 0.7, 1.1, 1.3)
    D = {"ns": ns}
    # k = 0 sector: vacuum, M, M'(0), M*+, M*-, lowest elastic level, ...
    Hk, R, idx = _sector_hamiltonian(space, H, 0.0)
    w = np.sort(spla.eigsh(Hk, k=8, which="SA", tol=1e-11, ncv=40)[0])
    g0 = w - w[0]
    print(f"\n[D] N_s = {ns}: k = 0 gaps {np.round(g0, 7)}  [{time.time()-t0:.0f}s]")
    D["k0_gaps"] = [float(x) for x in g0]
    k1 = 2 * np.pi / L
    Hk, R, idx = _sector_hamiltonian(space, H, k1)
    w1 = np.sort(spla.eigsh(Hk, k=3, which="SA", tol=1e-11, ncv=30)[0])
    e1 = float(w1[0] - w[0])
    print(f"    one-meson energy at k = 2 pi/{L} = {k1:.4f}: {e1:.7f}  [{time.time()-t0:.0f}s]")
    D["k1"], D["E_k1"] = float(k1), e1
    D["pred_E_k1"] = {n: float(f(np.array([k1 / 2]))[0]) for n, f in disp.items()}
    D["pred_E_k1"]["six_knot_spline"] = float(SPL(k1))
    print("    predicted minus computed:",
          {n: f"{v - e1:+.1e}" for n, v in D["pred_E_k1"].items()})
    # lowest elastic level: first k = 0 gap above 2M (R is not computed
    # here; M*- at 5.0079 is below 2M and the next R-odd level is above 6)
    E2 = float(min(x for x in g0 if x > 2 * g0[1]))
    D["E2_n0"] = E2
    out = {}
    for name, Efun in (("cos12", lambda k: f0(np.array([k / 2]))[0]),
                       ("six_knot_spline", lambda k: float(SPL(k)))):
        p = brentq(lambda k: 2 * Efun(k) - E2, 1e-9, np.pi)
        dl = ((0 - p * L) / 2 + np.pi / 2) % np.pi - np.pi / 2
        out[name] = dict(p=float(p), delta=float(dl), cot_over_p=float(1 / np.tan(dl) / p))
    D["new_point"] = out
    # prediction of the four-level fits for this level
    for name, (a, c) in (("fit_cos12", (a_all["cos12"]["a"], a_all["cos12"]["c"])),
                         ("fit_csv", (OUT["A_csv"]["n5"]["a"], OUT["A_csv"]["n5"]["c"]))):
        Efun = (lambda k: f0(np.array([k / 2]))[0]) if name == "fit_cos12" else (lambda k: float(SPL(k)))
        # solve p L + 2 delta(p) = 2 pi with delta = arccot(a p + c p^3) in (0, pi/2)
        fq = lambda p: p * L + 2 * (np.pi / 2 - np.arctan(a * p + c * p**3)) - 2 * np.pi
        ps = brentq(fq, 1e-6, 1.0)
        out[name] = dict(p_pred=float(ps), E2_pred=float(2 * Efun(ps)), E2_minus_ED=float(2 * Efun(ps) - E2))
    print("    lowest elastic level E2 =", round(E2, 7), json.dumps(out, indent=1))
    # refit with the new point added (five lowest levels incl. N_x = 11)
    o = np.argsort(P_REF)
    pp = np.concatenate([[out["cos12"]["p"]], P_REF[o][:4]])
    dd = np.concatenate([[out["cos12"]["delta"]], D_REF[o][:4]])
    (a, c), rms = fit_lin(np.column_stack([pp, pp**3]), 1 / np.tan(dd))
    D["refit_with_new_point"] = dict(a=float(a), c=float(c), rms=rms)
    print(f"    refit with N_x = {L} level added: a = {a:.5f}, c = {c:+.4f}, rms = {rms:.1e}")
    OUT[f"D_oos_ns{ns}"] = D
    try:
        old = json.load(open("data/round2_verify_skeptic.json"))
        for k, v in old.items():
            if k.startswith("D_oos") and k not in OUT:
                OUT[k] = v
    except FileNotFoundError:
        pass


# ------------------------------------------- E. model-light look at a
# cot(delta)/p against p^2 for the lowest levels: the scattering length is
# the p -> 0 intercept.  Pairwise and three-point extrapolations linear and
# quadratic in p^2, to see whether the two-term window fit is centred.
o = np.argsort(P_REF)
pr, dr = P_REF[o], D_REF[o]
y = 1 / np.tan(dr) / pr
Esec = {"p": [float(x) for x in pr[:6]], "cot_over_p": [float(x) for x in y[:6]]}
print("\n[E] cot(delta)/p at the six lowest levels:")
for a_, b_ in zip(pr[:6], y[:6]):
    print(f"    p = {a_:.4f}  cot/p = {b_:.5f}")
ex = {}
for n in (2, 3, 4, 5):
    for deg in (1, 2):
        if n <= deg:
            continue
        co = np.polyfit(pr[:n] ** 2, y[:n], deg)
        ex[f"n{n}_deg{deg}"] = float(np.polyval(co, 0.0))
print("    intercepts a (n lowest points, polynomial degree in p^2):",
      {k: round(v, 4) for k, v in ex.items()})
Esec["intercepts"] = ex
OUT["E_intercepts"] = Esec

# ------------------------------------- G. sub-threshold continuation
# kappa from 2 E(i kappa) = M*_+ with the cosine series continued to
# imaginary momentum; p tan(delta) polynomial in p^2 from elastic levels
# only, evaluated at p^2 = -kappa^2 (pole condition: value = kappa).
MSTAR_P = 5.0002922      # data/round2_mstar.json fv.plus.E_inf
G = {}
kap = {}
for nt in (10, 11, 12, 13):
    c = cos_fit(qa, ea, nt)
    f = lambda kk, c=c: 2 * sum(c[m] * np.cosh(m * kk / 2) for m in range(len(c))) - MSTAR_P
    kap[f"cos{nt}"] = float(brentq(f, 0.5, 3.5))
print("\n[G] kappa from 2E(i kappa) = M*_+:", {k: round(v, 5) for k, v in kap.items()})
G["kappa"] = kap
kappa = kap["cos12"]
gt = pr * np.tan(dr)
cont = {}
for pmax in (0.8, 1.2, 1.6, 2.0, 2.7):
    m = pr < pmax
    for deg in (1, 2, 3, 4):
        if m.sum() < deg + 2:
            continue
        co = np.polyfit(pr[m] ** 2, gt[m], deg)
        rms = float(np.sqrt(np.mean((np.polyval(co, pr[m] ** 2) - gt[m]) ** 2)))
        cont[f"pmax{pmax}_deg{deg}"] = dict(n=int(m.sum()), rms=rms,
                                            G_at_pole=float(np.polyval(co, -kappa**2)),
                                            a=float(1 / np.polyval(co, 0.0)))
print(f"    required p tan(delta) at p^2 = -kappa^2: {kappa:.4f}")
for k, v in cont.items():
    print(f"    {k:16s} n={v['n']:2d} rms={v['rms']:.1e}  G(-kappa^2)={v['G_at_pole']:.3f}  a={v['a']:.4f}")
G["continuation"] = cont
vals = [v["G_at_pole"] for v in cont.values()]
G["range_all"] = [float(min(vals)), float(max(vals))]
OUT["G_subthreshold"] = G

# ------------------- F. is the (R,S) = (+,+) channel single-channel past
# E_MM' = 6.030?  Levels labelled (+,+) in data/round2_mstar.json
# (symmetry.P0_levels; S built there, [H,S] = 0) between 2M and the top of
# the unfolded two-meson band 2*calE(pi) are inverted with the SAME
# single-channel condition on the unfolded zone, p = 2q in (0, 2 pi).  If
# the points above 6.030 fall on one curve across volumes, MM does not mix
# with MM' there and the '2x2 S-matrix' sentence cannot stand.
try:
    ms = json.load(open("data/round2_mstar.json"))["symmetry"]
except FileNotFoundError:
    ms = None
if ms is not None:
    f12 = disp["cos12"]
    Etop = 2 * float(f12(np.array([np.pi]))[0])
    Eedge = 2 * float(f12(np.array([np.pi / 2]))[0])
    rows = []
    for ns_s, v in ms.items():
        ns = int(ns_s); L = ns // 2
        for x in v["P0_levels"]:
            if x["R"] > 0 and x["S"] > 0 and 2 * 2.7451902 < x["gap"] < Etop:
                q = brentq(lambda q: 2 * float(f12(np.array([q]))[0]) - x["gap"], 1e-9, np.pi)
                p = 2 * q
                dl = (-p * L / 2 + np.pi / 2) % np.pi - np.pi / 2
                rows.append((p, dl, ns, x["gap"]))
    rows.sort()
    P_ = np.array([r[0] for r in rows]); D_ = np.array([r[1] for r in rows])
    NS_ = np.array([r[2] for r in rows]); E_ = np.array([r[3] for r in rows])
    # unwrap along p
    U = D_.copy()
    for i in range(1, len(U)):
        while U[i] - U[i - 1] > np.pi / 2: U[i] -= np.pi
        while U[i] - U[i - 1] < -np.pi / 2: U[i] += np.pi
    F = {"E_MMprime": E_INEL, "band_edge_2E_pi": Eedge, "band_top_unfolded": Etop,
         "n_levels": len(rows), "n_above_6p03": int((E_ > E_INEL).sum()),
         "points": [[int(n), float(e), float(p), float(d)] for p, d, n, e in zip(P_, U, NS_, E_)]}
    print(f"\n[F] (+,+) levels in (2M, {Etop:.4f}): {len(rows)}; above E_MM' = 6.030: {(E_ > E_INEL).sum()}")
    for p, d, n, e in zip(P_, U, NS_, E_):
        print(f"    N_s={n:2d} E={e:.4f} p={p:.4f} delta(unwrapped)={d:+.4f}" + ("   *" if e > E_INEL else ""))
    # leave-one-volume-out: spline through the other volumes, deviation at this volume
    lovo2 = {}
    for v in sorted(set(NS_)):
        m = NS_ != v
        cs = CubicSpline(P_[m], U[m])
        inside = (~m) & (P_ > P_[m].min()) & (P_ < P_[m].max())
        dev = np.abs(cs(P_[inside]) - U[inside])
        lo = dev[E_[inside] <= E_INEL]; hi = dev[E_[inside] > E_INEL]
        lovo2[f"ns{v}"] = dict(max_below=float(lo.max()) if len(lo) else None,
                               max_above=float(hi.max()) if len(hi) else None)
    print("    leave-one-volume-out spline deviation (rad), below / above 6.030:")
    for k, v in lovo2.items():
        print(f"      {k}: {v}")
    F["lovo_spline_dev"] = lovo2
    # same test without N_x = 4 (its M*_+ level is already shifted by 6.6e-3)
    # and without the last point below the band top
    keep = (NS_ >= 10) & (P_ < 5.9)
    P2, U2, N2, E2_ = P_[keep], U[keep], NS_[keep], E_[keep]
    lovo3 = {}
    for v in sorted(set(N2)):
        m = N2 != v
        cs = CubicSpline(P2[m], U2[m])
        inside = (~m) & (P2 > P2[m].min()) & (P2 < P2[m].max())
        dev = np.abs(cs(P2[inside]) - U2[inside])
        lo = dev[E2_[inside] <= E_INEL]; hi = dev[E2_[inside] > E_INEL]
        lovo3[f"ns{v}"] = dict(max_below=float(lo.max()) if len(lo) else None,
                               max_above=float(hi.max()) if len(hi) else None)
    print("    same, N_s >= 10 only:")
    for k, v in lovo3.items():
        print(f"      {k}: {v}")
    F["lovo_spline_dev_ns_ge_10"] = lovo3
    F["n_levels_ns_ge_10_above_6p03"] = int((E2_ > E_INEL).sum())
    F["max_dev_above_ns_ge_10"] = float(max(v["max_above"] for v in lovo3.values() if v["max_above"] is not None))
    F["max_dev_below_ns_ge_10"] = float(max(v["max_below"] for v in lovo3.values() if v["max_below"] is not None))
    F["delta_range_above"] = [float(U2[E2_ > E_INEL].max()), float(U2[E2_ > E_INEL].min())]
    F["p_max_ns_ge_10"] = float(P2.max())
    OUT["F_single_channel_above_EMMprime"] = F

# ------------------- H. elastic point of Chai et al.: where is the -pi/2
# crossing in units of 2 pi/30?  (manuscript: 'A boost to k-bar = 8 x
# 2 pi/30 would put a collision on the crossing itself')
qs, es = [], []
for ns in (12, 14, 16, 18, 20):
    d = np.load(f"data/deep_levels_cgkel_ns{ns}.npz")
    L = ns // 2
    g, ph = d["gaps"], d["phases"]
    j = np.abs(np.round(np.angle(np.exp(1j * ph)) * L / (2 * np.pi)).astype(int))
    one = (g > 1.0) & (g < 2.80)
    per = {}
    for gg, jj in zip(g[one], j[one]):
        per.setdefault(int(jj), []).append(float(gg))
    for jj, lev in per.items():
        lev = sorted(set(np.round(lev, 10)))
        k = 2 * np.pi * jj / L
        qs.append(k / 2); es.append(lev[0])
        if len(lev) > 1:
            qs.append(np.pi - k / 2); es.append(lev[-1])
qs, es = np.array(qs), np.array(es)
_, iu = np.unique(np.round(qs, 9), return_index=True)
qs, es = qs[iu], es[iu]
Hs = {}
for nt in (10, 12):
    c = cos_fit(qs, es, nt)
    res = float(np.abs(cos_eval(c, qs) - es).max())
    Ek = lambda k, c=c: float(cos_eval(c, np.array([k / 2]))[0])
    k8 = 8 * 2 * np.pi / 30
    E_cross = 5.011      # data/round2_ere.json cgkel.figure_fit.crossing_pooled
    pc = brentq(lambda k: 2 * Ek(k) - E_cross, 1e-6, np.pi)
    Hs[f"cos{nt}"] = dict(fit_resid=res, M=Ek(0.0), twoE_kbar8=2 * Ek(k8),
                          twoE_kbar6=2 * Ek(6 * 2 * np.pi / 30),
                          p_cross=float(pc), kbar_cross=float(pc * 30 / (2 * np.pi)))
print("\n[H] Chai elastic point:", json.dumps(Hs, indent=1))
OUT["H_cgkel_kbar"] = Hs

# keep earlier out-of-sample results (section D is expensive)
try:
    old = json.load(open("data/round2_verify_skeptic.json"))
    for k, v in old.items():
        if k.startswith("D_oos") and k not in OUT:
            OUT[k] = v
except FileNotFoundError:
    pass
json.dump(OUT, open("data/round2_verify_skeptic.json", "w"), indent=1)
print("\nwrote data/round2_verify_skeptic.json")
