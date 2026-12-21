"""Round-2 reanalysis of the elastic phase shift (REVIEW_ROUND2 items RW-1,
RW-2, RW-8, TF-6).  Reads only existing level files; writes
data/round2_ere.json and data/round2_ere.npz.

What it does, for the production point and for the Chai et al. elastic point
(cgkel):

  1. Single-meson dispersion.  The one-meson energies of all seven volumes
     (data/deep_levels[_cgkel]_ns*.npz), unfolded through k = pi into the
     second band (E_unf(k) = E_1(k) for k <= pi, E_2(2pi - k) above), are
     fitted with a cosine series in k/2.  This is compared with the
     six-knot clamped spline that scripts/phase_shifts_v2.py and
     scripts/predict_tables.py used to convert levels into (p, delta).
  2. Levels -> (p, delta) with the same quantization condition and branch
     as the existing scripts, once with the stored p (the CSV / npz points)
     and once with the refined dispersion.
  3. Window scan of cot(delta) = a p + c p^3 (and the three-term and
     reciprocal p tan(delta) forms as cross-checks) over the n lowest
     points.
  4. Threshold extrapolation of delta against pi/2.
  5. Zero crossing delta = 0 (production) by local interpolation, no
     effective-range form involved; slope 2 d(delta)/dE there.

  PYTHONPATH=. python scripts/round2_ere.py
"""
import json

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

VOLS = (8, 10, 12, 14, 16, 18, 20)
NCOS = 12
out = {}


# ---------------------------------------------------------------- dispersion
def unfolded_band(prefix):
    """(k, E) of the unfolded one-meson band on [0, 2pi], largest volume
    available at each k, plus the volume spread where a k repeats."""
    unf = {}
    for ns in VOLS:
        d = np.load(f"data/{prefix}_ns{ns}.npz")
        g, ph = d["gaps"], d["phases"]
        L = ns // 2
        for j in range(L // 2 + 1):
            k = 2 * np.pi * j / L
            sec = sorted(x for x, q in zip(g, ph)
                         if abs(np.angle(np.exp(1j * (q - k)))) < 1e-4
                         and x > 0.1)
            unf.setdefault(round(k, 9), []).append((ns, sec[0]))
            unf.setdefault(round(2 * np.pi - k, 9), []).append((ns, sec[1]))
    kk = np.array(sorted(unf))
    ee = np.array([max(unf[k])[1] for k in kk])
    spread = max(np.ptp([e for n, e in unf[k] if n >= 10] or [0.0])
                 for k in kk)
    return kk, ee, float(spread)


def cos_series(kk, ee, m=NCOS):
    A = np.cos(np.outer(kk / 2, np.arange(m)))
    c, *_ = np.linalg.lstsq(A, ee, rcond=None)
    res = float(np.max(np.abs(A @ c - ee)))
    return (lambda k: float(np.cos(float(k) / 2 * np.arange(m)) @ c)), res


def dispersion_report(tag, prefix, old_spline):
    kk, ee, spread = unfolded_band(prefix)
    E, res = cos_series(kk, ee)
    # stability against the number of terms, at the lowest momenta used
    stab = max(abs(cos_series(kk, ee, m)[0](q) - E(q))
               for m in (8, 10, 16, 20) for q in (0.15, 0.3, 0.4, 0.5, 2.6))
    # leave-one-out at the lowest nonzero k
    k1 = kk[1]
    msk = np.abs(kk - k1) > 1e-6
    loo = cos_series(kk[msk], ee[msk])[0](k1) - ee[1]
    low = [(float(k), float(old_spline(k) - e)) for k, e in zip(kk, ee)
           if 0 < k <= np.pi + 1e-9]
    worst_low = max((abs(d) for k, d in low if k < 1.1), default=0.0)
    worst_all = max(abs(d) for k, d in low)
    rel = [(k, d / (E(k) - E(0))) for k, d in low if k < 1.1]
    print(f"[{tag}] dispersion: {len(kk)} unfolded one-meson energies, "
          f"cosine series ({NCOS} terms) max residual {res:.1e}, "
          f"term-count stability {stab:.1e}, leave-one-out at k={k1:.3f}: "
          f"{loo:+.1e}, volume spread (ns>=10) {spread:.1e}")
    print(f"[{tag}] old six-knot clamped spline minus one-meson energies: "
          f"max {worst_low:.2e} for k < 1.1, max {worst_all:.2e} overall")
    for k, d in low:
        print(f"      k = {k:.4f}: spline - exact = {d:+.2e}")
    out[tag + "_dispersion"] = dict(
        n_points=len(kk), cos_terms=NCOS, max_residual=res,
        term_stability=float(stab), loo_lowest_k=float(loo),
        volume_spread=spread, M=E(0.0), E_pi=E(np.pi),
        old_spline_minus_exact=low, old_spline_max_lowk=worst_low,
        old_spline_max=worst_all,
        old_spline_rel_err_in_E_minus_M_lowk=[(k, float(r)) for k, r in rel])
    return E, kk, ee


def reinvert(levels, E):
    """levels: rows (ns, E2, p_old, n, delta_old).  Same condition and
    branch as phase_shifts_v2.py: delta = (2 pi n - p L)/2 in (-pi/2, pi/2]."""
    new = []
    for ns, E2, p_old, n, d_old in levels:
        L = ns / 2
        p = brentq(lambda q: 2 * E(q) - E2, 1e-9, np.pi)
        dl = ((2 * np.pi * n - p * L) / 2 + np.pi / 2) % np.pi - np.pi / 2
        new.append((ns, E2, p, n, dl))
    return np.array(new)


# ------------------------------------------------------------------- fits
def scan(P, D, label, nmax=10, sign=+1):
    """Window scan over the n lowest-p points.  cot2: cot d = a p + c p^3;
    cot3: + d p^5; tan2: p tan d = 1/a + s p^2 (reciprocal series)."""
    o = np.argsort(P)
    P, D = P[o], D[o]
    y = 1 / np.tan(D)
    rows = []
    print(f"  [{label}] n  p_max   a(cot2)  c(cot2)  rms_cot  rms_delta |"
          f" a(cot3)  | a(tan2)  | a(cot2, free intercept b)")
    for n in range(2, min(nmax, len(P)) + 1):
        p, yy = P[:n], y[:n]
        X = np.vstack([p, p ** 3]).T
        cf, *_ = np.linalg.lstsq(X, yy, rcond=None)
        rms = float(np.sqrt(np.mean((X @ cf - yy) ** 2)))
        dfit = np.arctan2(1.0, X @ cf)           # arccot in (0, pi)
        dfit = (dfit + np.pi / 2) % np.pi - np.pi / 2
        rmsd = float(np.sqrt(np.mean((dfit - D[:n]) ** 2)))
        a3 = np.nan
        if n >= 3:
            X3 = np.vstack([p, p ** 3, p ** 5]).T
            a3 = float(np.linalg.lstsq(X3, yy, rcond=None)[0][0])
        Xt = np.vstack([np.ones(n), p ** 2]).T
        ct, *_ = np.linalg.lstsq(Xt, p * np.tan(D[:n]), rcond=None)
        at = float(1 / ct[0])
        b = ab = np.nan
        if n >= 3:
            Xb = np.vstack([np.ones(n), p, p ** 3]).T
            cb, *_ = np.linalg.lstsq(Xb, yy, rcond=None)
            b, ab = float(cb[0]), float(cb[1])
        rows.append(dict(n=n, p_max=float(p[-1]), a=float(cf[0]),
                         c=float(cf[1]), rms_cot=rms, rms_delta=rmsd,
                         a_cot3=a3, a_tan2=at, b_free=b, a_free=ab))
        print(f"  [{label}] {n:2d} {p[-1]:.3f}  {cf[0]:+.4f}  {cf[1]:+.4f}  "
              f"{rms:.5f}  {rmsd:.5f}  | {a3:+.4f}  | {at:+.4f}  | "
              f"{ab:+.4f} (b = {b:+.4f})")
    return rows


# ============================================================ production
print("=" * 72, "\nPRODUCTION (m0, g2, eta) = (0.7, 1.1, 1.3)")
k_ed = np.array([0.0, 1.2566, 1.5708, 2.0944, 2.5133, np.pi])
e_ed = np.array([2.7451, 2.8188, 2.8560, 2.9275, 2.9886, 3.0778])
E_old = CubicSpline(k_ed, e_ed, bc_type=((1, 0.0), (1, 0.0)))
E, kk, ee = dispersion_report("prod", "deep_levels", E_old)
E_prod = E
csv = np.load("data/phase_shifts_6vol.npz")["rows"]   # ns, E2, p, n, delta
ref = reinvert(csv, E)
o = np.argsort(ref[:, 2])
print("  ns  E2        p(csv)   d(csv)   | p(ref)   d(ref)   d(ref)-d(csv)")
for r0, r1 in zip(csv[o], ref[o]):
    print(f"  {int(r0[0]):2d}  {r0[1]:.6f}  {r0[2]:.5f} {r0[4]:+.5f} | "
          f"{r1[2]:.5f} {r1[4]:+.5f}  {r1[4]-r0[4]:+.5f}")
shift = ref[:, 4] - csv[:, 4]
print(f"  max |delta shift| {np.max(np.abs(shift)):.4f} rad; "
      f"five lowest-p points: {np.round(shift[o][:5], 4)}")

print("\n window scan, CSV points (stored p from the six-knot spline):")
scan_csv = scan(csv[:, 2], csv[:, 4], "csv")
print("\n window scan, refined dispersion:")
scan_ref = scan(ref[:, 2], ref[:, 4], "ref")

# the paper's old fit, for the record (delta = pi/2 - a p + r p^3, all 16)
for lab, R in (("csv", csv), ("ref", ref)):
    X = np.vstack([R[:, 2], R[:, 2] ** 3]).T
    cf, *_ = np.linalg.lstsq(X, np.pi / 2 - R[:, 4], rcond=None)
    rs = (np.pi / 2 - X @ cf) - R[:, 4]
    print(f"  old delta-polynomial fit on all 16 ({lab}): a = {cf[0]:.4f}, "
          f"rms {np.sqrt(np.mean(rs**2)):.4f} rad")
    out[f"prod_old_delta_fit_{lab}"] = dict(
        a=float(cf[0]), r=float(-cf[1]), rms=float(np.sqrt(np.mean(rs**2))))

# adopted window and scattering length ---------------------------------
# Stable windows: the n = 3, 4, 5 lowest levels (all n = 0 levels,
# N_x = 6..10), on which the two-term fit moves a by about 1% and the rms
# stays at or below 2e-3; the sixth level moves a by 5% and raises the rms
# to 1.3e-2.  Central value: the middle window (four levels).
# Uncertainty: the largest deviation from the central value among (i) the
# two-term fits on the three stable windows, (ii) the three-term fits
# (+ d p^5) on the same windows, (iii) the reciprocal-series fits
# p tan(delta) = 1/a + s p^2 on the same windows.  It is a spread over
# windows and truncation orders, not a statistical error.
by_n = {r["n"]: r for r in scan_ref}
N_ADOPT = 4
stable = [3, 4, 5]
cands = ([by_n[n]["a"] for n in stable]
         + [by_n[n]["a_cot3"] for n in stable]
         + [by_n[n]["a_tan2"] for n in stable])
a0, c0 = by_n[N_ADOPT]["a"], by_n[N_ADOPT]["c"]
a_err = max(abs(x - a0) for x in cands)
p_win = by_n[N_ADOPT]["p_max"]
print(f"\n ADOPTED: cot(delta) = a p + c p^3 on the {N_ADOPT} lowest levels "
      f"(p <= {p_win:.3f}): a = {a0:.4f}, c = {c0:.4f}, rms(cot) = "
      f"{by_n[N_ADOPT]['rms_cot']:.5f}, rms(delta) = "
      f"{by_n[N_ADOPT]['rms_delta']:.5f} rad")
print(f"   stable-window candidates {np.round(cands, 4)} -> spread (max "
      f"deviation from central) {a_err:.4f}; range [{min(cands):.4f}, "
      f"{max(cands):.4f}]")
print(f"   two-term fits alone on n = 3, 4, 5: "
      f"{[round(by_n[n]['a'], 4) for n in stable]}; next window (n = 6, "
      f"p <= {by_n[6]['p_max']:.3f}): a = {by_n[6]['a']:.4f}, rms "
      f"{by_n[6]['rms_cot']:.4f}")
by_c = {r["n"]: r for r in scan_csv}
print(f"   same window on the CSV points: a = {by_c[N_ADOPT]['a']:.4f} "
      f"(n = 5: {by_c[5]['a']:.4f}, the value in REVIEW_ROUND2)")

# threshold extrapolation of delta against pi/2 -------------------------
# All five extrapolations leave the threshold value free.
thr = {}
for lab, R, sc in (("csv", csv, scan_csv), ("ref", ref, scan_ref)):
    s_ = R[np.argsort(R[:, 2])]
    p, dl = s_[:, 2], s_[:, 4]
    lin2 = dl[0] - p[0] * (dl[1] - dl[0]) / (p[1] - p[0])
    quad3 = float(np.polyval(np.polyfit(p[:3], dl[:3], 2), 0.0))
    odd, cotb = {}, {}
    for n in (3, 4):
        X = np.vstack([np.ones(n), p[:n], p[:n] ** 3]).T
        odd[n] = float(np.linalg.lstsq(X, dl[:n], rcond=None)[0][0])
        b = {r["n"]: r for r in sc}[n]["b_free"]
        cotb[n] = float(np.pi / 2 - np.arctan(b))
    allv = [lin2, quad3] + list(odd.values()) + list(cotb.values())
    thr[lab] = dict(linear_two_lowest=float(lin2), quadratic_three=quad3,
                    odd_cubic_free_intercept=odd,
                    cot_free_intercept=cotb, lo=float(min(allv)),
                    hi=float(max(allv)))
    print(f" threshold extrapolation ({lab}): two lowest, linear: "
          f"{lin2:.4f}; three lowest, quadratic: {quad3:.4f}; "
          f"delta0 - a p + r p^3 with free delta0 on n = 3, 4: "
          f"{[round(v, 4) for v in odd.values()]}; cot(delta) = b + a p + "
          f"c p^3 on n = 3, 4: {[round(v, 4) for v in cotb.values()]}; "
          f"range [{min(allv):.4f}, {max(allv):.4f}]; pi/2 = {np.pi/2:.4f}")

# zero crossing, no effective-range form -------------------------------
def crossing(R, lab, E=None, target=0.0, dvals=None, old_est=True):
    """Crossing of delta through `target` by local interpolation of the
    pooled levels (no effective-range form).  dvals: optional unwrapped
    delta replacing column 4."""
    E = E_prod if E is None else E
    dv = (R[:, 4] if dvals is None else dvals) - target
    o_ = np.argsort(R[:, 1])
    s = R[o_]
    Ex, px, dx = s[:, 1], s[:, 2], dv[o_]
    i = int(np.where(dx > 0)[0].max())          # last positive point
    res = {}

    def root(f, lo, hi):
        return brentq(f, lo, hi)
    # (1) linear between the two bracketing levels, in E
    res["linear_E"] = (
        Ex[i] - dx[i] * (Ex[i + 1] - Ex[i]) / (dx[i + 1] - dx[i]),
        2 * (dx[i + 1] - dx[i]) / (Ex[i + 1] - Ex[i]))
    # (2)-(4) Lagrange polynomials through the 3 / 4 / 6 nearest, in E
    for name, sl in (("quad_E_lower", slice(i - 1, i + 2)),
                     ("quad_E_upper", slice(i, i + 3)),
                     ("cubic_E", slice(i - 1, i + 3)),
                     ("quintic_E", slice(i - 2, i + 4))):
        xs, ys = Ex[sl], dx[sl]
        co = np.polyfit(xs - Ex[i], ys, len(xs) - 1)
        e0 = root(lambda e: np.polyval(co, e - Ex[i]), Ex[i], Ex[i + 1])
        res[name] = (e0, 2 * float(np.polyval(np.polyder(co), e0 - Ex[i])))
    # (5) cubic in p through the 4 nearest, mapped to E by E2 = 2E(p)
    co = np.polyfit(px[i - 1:i + 3] - px[i], dx[i - 1:i + 3], 3)
    p0 = root(lambda q: np.polyval(co, q - px[i]), px[i], px[i + 1])
    dEdp = (2 * E(p0 + 1e-4) - 2 * E(p0 - 1e-4)) / 2e-4
    res["cubic_p"] = (2 * E(p0),
                      2 * float(np.polyval(np.polyder(co), p0 - px[i])) / dEdp)
    # (6) monotone (PCHIP) and (7) natural cubic spline through all points
    for name, f in (("pchip_E", PchipInterpolator(Ex, dx)),
                    ("spline_E", CubicSpline(Ex, dx))):
        e0 = root(lambda e: float(f(e)), Ex[i], Ex[i + 1])
        res[name] = (e0, 2 * float(f(e0, 1)))
    # (8) cubic through the 4 nearest in tan(delta) vs E
    co = np.polyfit(Ex[i - 1:i + 3] - Ex[i], np.tan(dx[i - 1:i + 3]), 3)
    e0 = root(lambda e: np.polyval(co, e - Ex[i]), Ex[i], Ex[i + 1])
    res["cubic_tan_E"] = (e0, 2 * float(np.polyval(np.polyder(co),
                                                   e0 - Ex[i])))
    e_all = np.array([v[0] for v in res.values()])
    s_all = np.array([v[1] for v in res.values()])
    ec = res["cubic_E"][0]
    err = float(np.max(np.abs(e_all - ec)))
    sc = res["cubic_E"][1]
    serr = float(np.max(np.abs(s_all - sc)))
    pc = brentq(lambda q: 2 * E(q) - ec, 1e-9, np.pi)
    plo = brentq(lambda q: 2 * E(q) - (ec - err), 1e-9, np.pi)
    phi = brentq(lambda q: 2 * E(q) - (ec + err), 1e-9, np.pi)
    print(f" crossing of delta = {target:+.4f} ({lab}): bracket E = {Ex[i]:.6f} (delta "
          f"{dx[i]:+.5f}) .. {Ex[i+1]:.6f} (delta {dx[i+1]:+.5f})")
    for k, v in res.items():
        print(f"     {k:14s} E0 = {v[0]:.5f}   2 ddelta/dE = {v[1]:+.3f}")
    print(f"   -> E0 = {ec:.4f} +- {err:.4f} (central: 4-point cubic in E; "
          f"error: max deviation over the interpolants), p0 = {pc:.4f} "
          f"[{plo:.4f}, {phi:.4f}]; 2 ddelta/dE = {sc:.2f} +- {serr:.2f}")
    ret = dict(E0=ec, E0_err=err, p0=pc, p0_lo=plo, p0_hi=phi,
               slope_2ddelta_dE=sc, slope_err=serr,
               interpolants={k: (float(v[0]), float(v[1]))
                             for k, v in res.items()},
               bracket=[(float(Ex[i]), float(px[i]), float(dx[i])),
                        (float(Ex[i + 1]), float(px[i + 1]),
                         float(dx[i + 1]))])
    if not old_est:
        return ret
    # the paper's old estimator: per-volume linear interpolation
    cE = []
    for ns in sorted(set(R[:, 0].astype(int))):
        sv = R[R[:, 0] == ns]
        sv = sv[np.argsort(sv[:, 2])]
        for j in range(len(sv) - 1):
            if sv[j, 4] * sv[j + 1, 4] < 0:
                t0 = -sv[j, 4] / (sv[j + 1, 4] - sv[j, 4])
                cE.append((ns, sv[j, 1] + t0 * (sv[j + 1, 1] - sv[j, 1]),
                           sv[j + 1, 1] - sv[j, 1]))
    print(f"   old estimator (same-volume linear, mean +- std): "
          f"{np.mean([c[1] for c in cE]):.4f} +- "
          f"{np.std([c[1] for c in cE]):.4f}; per volume "
          f"{[(n, round(e, 4), round(w, 3)) for n, e, w in cE]}")
    ret["old_estimator"] = dict(
        mean=float(np.mean([c[1] for c in cE])),
        std=float(np.std([c[1] for c in cE])),
        per_volume=[(int(n), float(e), float(w)) for n, e, w in cE])
    return ret


print()
cross_csv = crossing(csv, "csv")
cross_ref = crossing(ref, "ref")

# level ordering against the free tower (TF-6): the fold to (-pi/2, pi/2]
# hides whether a level sits above free level n or below free level n+1
print("\n interacting level vs free tower 2E(2 pi n/L) (n as assigned):")
order = []
for ns, E2, p, n, dl in ref[np.argsort(ref[:, 2])]:
    L = ns / 2
    f_n = 2 * E(2 * np.pi * n / L)
    f_n1 = 2 * E(2 * np.pi * (n + 1) / L)
    order.append(dict(ns=int(ns), n=int(n), p=float(p), E2=float(E2),
                      free_n=f_n, free_n1=f_n1, above_n=bool(E2 > f_n),
                      below_n1=bool(E2 < f_n1), delta=float(dl)))
    print(f"   ns={int(ns):2d} n={int(n)} p={p:.3f} E2={E2:.4f}  free_n="
          f"{f_n:.4f}  free_n+1={f_n1:.4f}  above free_n: {E2 > f_n}  "
          f"below free_n+1: {E2 < f_n1}  delta={dl:+.3f}")
print(f"   all above free_n: {all(o['above_n'] for o in order)}; below "
      f"free_n+1 exactly when delta > 0: "
      f"{all(o['below_n1'] == (o['delta'] > 0) for o in order)}")

out["prod"] = dict(level_ordering=order, 
    twoM=2 * E(0.0), scan_csv=scan_csv, scan_ref=scan_ref,
    adopted=dict(n_points=N_ADOPT, p_max=p_win, a=a0, c=c0,
                 a_err_spread=a_err, candidates=cands,
                 rms_cot=by_n[N_ADOPT]["rms_cot"],
                 rms_delta=by_n[N_ADOPT]["rms_delta"],
                 a_same_window_csv=by_c[N_ADOPT]["a"],
                 definition="central: two-term fit cot(delta) = a p + c p^3 "
                 "on the 4 lowest levels; error: max deviation among the "
                 "two-term, three-term (+ d p^5) and reciprocal "
                 "(p tan delta = 1/a + s p^2) fits on the n = 3, 4, 5 "
                 "lowest levels"),
    threshold=thr, crossing_csv=cross_csv, crossing_ref=cross_ref,
    max_delta_shift=float(np.max(np.abs(shift))),
    points_ref=ref.tolist(), points_csv=csv.tolist())

# ================================================================= cgkel
print("\n" + "=" * 72, "\nCGKEL (m0, g2, eta) = (0.1, 2.0, 1.0)")
d20 = np.load("data/deep_levels_cgkel_ns20.npz")
g, ph = d20["gaps"], d20["phases"]
b1 = np.array(sorted((kq, g[np.isclose(np.abs(ph), kq) & (g > 0.1)].min())
                     for kq in np.unique(np.round(np.abs(ph), 6))))
b1 = b1[b1[:, 1] < 2 * b1[0, 1] - 1e-6]
E1_old = CubicSpline(b1[:, 0], b1[:, 1], bc_type=((1, 0.0), (1, 0.0)))
Ec, kkc, eec = dispersion_report("cgkel", "deep_levels_cgkel", E1_old)
pt = np.load("data/predict_tables.npz", allow_pickle=True)
cg = pt["cgkel_points"]                      # ns, E2, p, delta
thr_inel = float(pt["cgkel_thr"])
# recover n (level index per volume) as predict_tables.py assigned it
lev = []
for ns in sorted(set(cg[:, 0].astype(int))):
    sv = cg[cg[:, 0] == ns]
    sv = sv[np.argsort(sv[:, 1])]
    for n, r in enumerate(sv):
        lev.append((ns, r[1], r[2], n, r[3]))
cg_old = np.array(lev)
cg_ref = reinvert(cg_old, Ec)
o = np.argsort(cg_ref[:, 2])
print("  ns  E2        p(old)   d(old)   | p(ref)   d(ref)   d(ref)-d(old)")
for r0, r1 in zip(cg_old[o], cg_ref[o]):
    print(f"  {int(r0[0]):2d}  {r0[1]:.6f}  {r0[2]:.5f} {r0[4]:+.5f} | "
          f"{r1[2]:.5f} {r1[4]:+.5f}  {r1[4]-r0[4]:+.5f}")


def unwrap_cg(R):
    """the figure's branch: continuous through -pi/2 above E = 4.95"""
    return np.where((R[:, 1] > 4.95) & (R[:, 4] > 0), R[:, 4] - np.pi,
                    R[:, 4])


for lab, R in (("old", cg_old), ("ref", cg_ref)):
    du = unwrap_cg(R)
    s = np.argsort(R[:, 2])
    print(f"  [{lab}] delta range for p <= 1.0: "
          f"[{du[R[:, 2] <= 1.0].min():+.4f}, {du[R[:, 2] <= 1.0].max():+.4f}]"
          f" (no zero, no -pi/2 in the window); first point beyond -pi/2: "
          f"p = {R[s][du[s] < -np.pi/2][0, 2]:.3f}")
print("\n window scan, stored points:")
scan_cg_old = scan(cg_old[:, 2], cg_old[:, 4], "cgkel old", nmax=12)
print("\n window scan, refined dispersion:")
scan_cg_ref = scan(cg_ref[:, 2], cg_ref[:, 4], "cgkel ref", nmax=12)
# the existing figure's fit: p cot(delta + pi/2) = 1/a + r p^2/2, p <= 1.0
cgfit = {}
for lab, R in (("old", cg_old), ("ref", cg_ref)):
    for pm in (0.35, 0.80, 0.90, 1.0, 1.2, 1.5):
        m = R[:, 2] <= pm
        y = -R[m, 2] * np.tan(R[m, 4])
        X = np.vstack([np.ones(m.sum()), R[m, 2] ** 2 / 2]).T
        cf, *_ = np.linalg.lstsq(X, y, rcond=None)
        rms = float(np.sqrt(np.mean((X @ cf - y) ** 2)))
        phi = np.arctan(R[m, 2] / (X @ cf)) - np.pi / 2
        rmsd = float(np.sqrt(np.mean((phi - R[m, 4]) ** 2)))
        cgfit[f"{lab}_pmax{pm}"] = dict(n=int(m.sum()), inv_a=float(cf[0]),
                                        a=float(1 / cf[0]), r=float(cf[1]),
                                        rms=rms, rms_delta=rmsd)
        print(f"  [{lab}] -p tan(delta) = 1/a + r p^2/2, p <= {pm}: "
              f"n = {m.sum()}, 1/a = {cf[0]:.4f}, a = {1/cf[0]:.2f}, "
              f"r = {cf[1]:.3f}, rms = {rms:.4f}, rms(delta) = {rmsd:.4f}")
# -pi/2 crossing with the figure's estimator, both point sets
for lab, R in (("old", cg_old), ("ref", cg_ref)):
    cE = []
    for v in sorted(set(R[:, 0].astype(int))):
        sel = R[R[:, 0] == v]
        sel = sel[np.argsort(sel[:, 1])]
        dl = unwrap_cg(sel)
        for i in range(len(dl) - 1):
            if (dl[i] + np.pi / 2) * (dl[i + 1] + np.pi / 2) < 0:
                t = (-np.pi / 2 - dl[i]) / (dl[i + 1] - dl[i])
                cE.append(sel[i, 1] + t * (sel[i + 1, 1] - sel[i, 1]))
    print(f"  [{lab}] -pi/2 crossing, figure's estimator: "
          f"{np.mean(cE):.4f} +- {np.std(cE):.4f}")
    cgfit[f"{lab}_crossing"] = (float(np.mean(cE)), float(np.std(cE)))
# -pi/2 crossing by pooled local interpolation (as at production)
cg_cross = {}
for lab, R in (("old", cg_old), ("ref", cg_ref)):
    cg_cross[lab] = crossing(R, f"cgkel {lab}", E=Ec, target=-np.pi / 2,
                             dvals=unwrap_cg(R), old_est=False)
# uncertainty on the cgkel crossing: the pooled interpolants agree to 1e-4,
# so take the larger of that spread and the distance to the same-volume
# linear estimator the paper used
cg_E0 = cg_cross["ref"]["E0"]
cg_E0_err = max(cg_cross["ref"]["E0_err"],
                abs(cgfit["ref_crossing"][0] - cg_E0))
print(f"  cgkel -pi/2 crossing (refined): {cg_E0:.4f} +- {cg_E0_err:.4f} "
      f"(pooled 4-point cubic; error: distance to the same-volume linear "
      f"estimate {cgfit['ref_crossing'][0]:.4f})")
cg_cross["adopted"] = dict(E0=cg_E0, E0_err=cg_E0_err)
cgfit["crossing_pooled"] = cg_cross
kb8 = 8 * 2 * np.pi / 30
print(f"  check: 2E(p) at p = 6, 8 x 2pi/30: {2*Ec(6*2*np.pi/30):.4f}, "
      f"{2*Ec(kb8):.4f}; crossing p0 = {cg_cross['ref']['p0']:.4f} = "
      f"{cg_cross['ref']['p0']/(2*np.pi/30):.2f} x 2pi/30")
cgfit["E_at_kbar6"] = 2 * Ec(6 * 2 * np.pi / 30)
cgfit["E_at_kbar8"] = 2 * Ec(kb8)
cgfit["crossing_p_in_units_2pi_over_30"] = \
    cg_cross["ref"]["p0"] / (2 * np.pi / 30)
p_inel = brentq(lambda q: 2 * Ec(q) - thr_inel, 1e-9, np.pi) \
    if 2 * Ec(np.pi) > thr_inel else float("nan")
print(f"  inelastic threshold {thr_inel:.4f} -> p = {p_inel:.4f} "
      f"(2 E(pi) = {2*Ec(np.pi):.4f})")
cgfit["p_inel"] = p_inel
# adopted cgkel threshold fit: reciprocal series on the seven n = 0 levels
# (p <= 0.30).  In the common convention cot(delta) = a p the scattering
# length there is negative.  Uncertainty: largest deviation among the
# reciprocal fits on n = 3..8 lowest levels and the three-term cot fits on
# n = 5, 6, 7 (the two-term cot series is not converged on these points:
# its radius is p ~ sqrt(2/(|a| r))).
bc = {r["n"]: r for r in scan_cg_ref}
a_cg = bc[7]["a_tan2"]
cg_cands = ([bc[n]["a_tan2"] for n in range(3, 9)]
            + [bc[n]["a_cot3"] for n in (5, 6, 7)])
a_cg_err = max(abs(x - a_cg) for x in cg_cands)
r_cg = cgfit["ref_pmax0.35"]["r"]
print(f"\n ADOPTED (cgkel): p tan(delta) = 1/a + s p^2 on the 7 n = 0 "
      f"levels (p <= {bc[7]['p_max']:.3f}): a = {a_cg:.3f}, candidates "
      f"{np.round(cg_cands, 3)}, spread {a_cg_err:.3f}; radius of the "
      f"cot series p ~ {np.sqrt(2/(abs(a_cg)*r_cg)):.3f}; stored points, "
      f"same window: a = {-cgfit['old_pmax0.35']['a']:.3f}; existing "
      f"figure fit (stored points, p <= 1.0): |a| = "
      f"{cgfit['old_pmax1.0']['a']:.2f}")
# slope prediction at the Chai et al. collision energy, estimator of
# scripts/chai_elastic_delay.py (linear fit of delta(E), 4.78 < E < 4.95)
for lab, R in (("old", cg_old), ("ref", cg_ref)):
    du = unwrap_cg(R)
    sel = (R[:, 1] > 4.78) & (R[:, 1] < 4.95)
    sl = np.polyfit(R[sel, 1], du[sel], 1)[0]
    print(f"  [{lab}] 2 ddelta/dE over 4.78 < E < 4.95 ({sel.sum()} levels): "
          f"{2*sl:+.2f}")
    cgfit[f"{lab}_slope_4.86"] = float(2 * sl)
cgfit["adopted"] = dict(a=a_cg, a_err_spread=a_cg_err, r=r_cg,
                        p_max=bc[7]["p_max"], n_points=7,
                        candidates=cg_cands)
out["cgkel"] = dict(scan_old=scan_cg_old, scan_ref=scan_cg_ref,
                    figure_fit=cgfit, thr_inel=thr_inel,
                    points_ref=cg_ref.tolist(), points_old=cg_old.tolist())

np.savez("data/round2_ere.npz", prod_ref=ref, prod_csv=csv,
         prod_disp_k=kk, prod_disp_E=ee, cgkel_ref=cg_ref, cgkel_old=cg_old,
         cgkel_disp_k=kkc, cgkel_disp_E=eec, cgkel_thr=thr_inel,
         columns="ns,E2,p,n,delta",
         a=a0, c=c0, a_err=a_err, p_window=p_win,
         cg_inv_a=cgfit["ref_pmax0.35"]["inv_a"], cg_r=r_cg,
         cg_p_window=bc[7]["p_max"],
         cg_cross=cg_cross["ref"]["E0"],
         cg_cross_err=cg_E0_err,
         cg_cross_p=[brentq(lambda q: 2 * Ec(q) - (cg_E0 + s_ * cg_E0_err),
                            1e-9, np.pi) for s_ in (-1, 0, 1)],
         cg_p_inel=p_inel, prod_cross_p=[cross_ref["p0_lo"],
                                         cross_ref["p0"],
                                         cross_ref["p0_hi"]],
         E0_slope=cross_ref["slope_2ddelta_dE"],
         E0=cross_ref["E0"], E0_err=cross_ref["E0_err"])
with open("data/round2_ere.json", "w") as f:
    json.dump(out, f, indent=1)
print("\nwrote data/round2_ere.json, data/round2_ere.npz")
