"""Round-2 fix pass: Wigner-delay entries of tab:delays for the published
collisions of Chai et al. (arXiv:2505.21240).

Kinematics.  Their packets are phi(k) ~ exp(-(k - kbar)^2 / 4 sigma_k^2)
with kbar = j x 2pi/30 and sigma_k = 2pi/30, k the momentum per STAGGERED
site on 30 staggered sites (notes/couplings_translation.txt, items 6-7).
The momentum per physical site, which is the argument of our dispersion
and the relative momentum p of eq:luscher, is K = 2k (the convention fixed
by the spectrum comparison, scripts/cgk_spectrum_compare.py, and used for
the eps = 0.2 rows of the table: 2E(K = 2 x 4 x 2pi/30) = 2.25).

Part A, (m0, g2, eta) = (0.1, 0.4, 1.0), kbar = 4.  The phase is the
K-matrix fit of scripts/round2_resonance.py (data/round2_resonance.json,
fits_B, the eight accepted forms).  Computes
  * the unfolded 2 d(delta)/dE at E_cm for each form;
  * the same quantity averaged over the pair-energy distribution of two
    independent packets, E = E(K1) + E(K2), K_i = 2 k_i, k_i Gaussian with
    rms sigma_k about +-kbar (total momentum of the pair neglected);
  * how much of that distribution lies above the highest fitted level.
The old table entry +3.3 came from the Breit-Wigner-plus-linear phase that
round 2 replaced; it is reproduced here for the record with the stored
BWlin parameters and a Gaussian of rms sigma_E in energy.

Part B, elastic point (0.1, 2.0, 1.0), kbar = 6.  Computes 2E at K = kbar
x 2pi/30 (the value 4.86 used by scripts/cgkel_phase_figure.py and
scripts/chai_elastic_delay.py) and at K = 2 kbar x 2pi/30, the group
velocity in each case, and the free crossing time of packets launched 15
staggered sites apart, to compare with the observed crossing at t ~ 36-37
(TC0 = 36.0 in scripts/chai_elastic_delay.py; free-model lines of
data/chai_dwell_diagnostics.png).  Then the slope 2 d(delta)/dE of the
elastic-point levels (data/round2_ere.npz, cgkel_ref) around each energy.

  PYTHONPATH=. python scripts/round2_delays.py
Writes data/round2_delays.json.  Reads only.
"""
import json

import numpy as np
from scipy.optimize import brentq

out = {}
KUNIT = 2 * np.pi / 30
SIGK = 2 * np.pi / 30          # rms of |phi(k)|^2 in staggered-site units

# =========================================================== Part A
R = json.load(open("data/round2_resonance.json"))
band = []
for ns in (14, 16, 18, 20):
    d = np.load(f"data/deep_levels_cgkinA_ns{ns}.npz")
    g, ph = d["gaps"], d["phases"]
    for kq in np.unique(np.round(np.abs(ph), 6)):
        m = np.isclose(np.abs(ph), kq, atol=1e-5) & (g > 0.1) & (g < 1.5)
        if m.any():
            band.append((kq, g[m].min(), ns))
band = np.array(band)
J = 6
Ab = np.cos(np.outer(band[:, 0], np.arange(J + 1)) / 2)
cb, *_ = np.linalg.lstsq(Ab, band[:, 1] ** 2, rcond=None)


def E1(k):
    k = np.asarray(k, float)
    return np.sqrt(np.tensordot(
        np.cos(np.multiply.outer(k, np.arange(J + 1)) / 2), cb, axes=1))


M = float(E1(0.0))
STH = 4 * M * M
E2 = lambda p: 2 * E1(p)
assert abs(M - R["M"]) < 1e-9, (M, R["M"])


def K2s(p, t):
    s = E2(p) ** 2
    return p * (t[0] - s), t[1] + (t[2] + t[3] * (s - STH)) * (t[0] - s)


def K3s(p, t):
    s = E2(p) ** 2
    x = s - STH
    return p * (t[0] - s), t[1] + (t[2] + t[3] * x + t[4] * x * x) * (t[0] - s)


def K2sr(p, t):
    s = E2(p) ** 2
    return (p * E2(p) * (t[0] - s),
            t[1] + (t[2] + t[3] * (s - STH)) * (t[0] - s))


def K3sr(p, t):
    s = E2(p) ** 2
    x = s - STH
    return (p * E2(p) * (t[0] - s),
            t[1] + (t[2] + t[3] * x + t[4] * x * x) * (t[0] - s))


def K2p(p, t):
    q = p * p
    return p * (t[0] - q), t[1] + (t[2] + t[3] * q) * (t[0] - q)


def K3p(p, t):
    q = p * p
    return p * (t[0] - q), t[1] + (t[2] + t[3] * q + t[4] * q * q) * (t[0] - q)


def ERE3(p, t):
    q = p * p
    return p * (t[0] + t[1] * q + t[2] * q * q + t[3] * q ** 3), 1.0 + 0 * p


def ERE4(p, t):
    q = p * p
    return (p * (t[0] + t[1] * q + t[2] * q * q + t[3] * q ** 3
                 + t[4] * q ** 4), 1.0 + 0 * p)


MODELS = dict(K2s=K2s, K3s=K3s, K2sr=K2sr, K3sr=K3sr, K2p=K2p, K3p=K3p,
              ERE3=ERE3, ERE4=ERE4)
assert sorted(R["accepted"]) == sorted(MODELS)

PG = np.linspace(1e-4, np.pi - 1e-4, 60001)
EG = E2(PG)                               # monotone on (0, pi)
assert np.all(np.diff(EG) > 0)
E_TOP = float(EG[-1])


def tau_curve(name):
    """2 d(delta)/dE on the grid EG."""
    t = np.array(R["fits_B"][name]["theta"])
    N, D = MODELS[name](PG, t)
    dl = np.unwrap(2 * (np.arctan2(D, N) % np.pi)) / 2
    return 2 * np.gradient(dl, EG)


lev = np.load("data/round2_resonance.npz", allow_pickle=True)
sel = lev["ns"] >= 14
E_LO, E_HI = float(lev["E"][sel].min()), float(lev["E"][sel].max())
KB = 4
Kbar = 2 * KB * KUNIT
E_cm = float(E2(Kbar))
# check of the fits: crossing slope of the primary form
tp = tau_curve(R["primary"])
i_cross = int(np.argmin(np.abs(EG - R["summary"]["E_cross"]["primary"])))
assert abs(tp[i_cross] - R["wigner"]["twice_slope_cross"]) < 2e-3, \
    (tp[i_cross], R["wigner"]["twice_slope_cross"])

# pair-energy distribution of two independent Gaussian packets
kg = np.linspace(-6, 6, 481)
w1 = np.exp(-kg ** 2 / 2)
w1 /= w1.sum()
K1 = 2 * (KB * KUNIT + SIGK * kg)
Epair = (E1(K1)[:, None] + E1(K1)[None, :]).ravel()
W = (w1[:, None] * w1[None, :]).ravel()
ok = (K1.min() > 0) and (K1.max() < 2 * np.pi)
inside = (Epair > 2 * M) & (Epair < E_TOP)
Emean = float((W * Epair).sum())
sigE = float(np.sqrt((W * (Epair - Emean) ** 2).sum()))
A = dict(
    couplings=[0.1, 0.4, 1.0], kbar=KB, K_physical=float(Kbar), E_cm=E_cm,
    fitted_level_range=[E_LO, E_HI], pair_energy_mean=Emean,
    pair_energy_rms=sigE,
    weight_above_highest_level=float(W[Epair > E_HI].sum()),
    weight_below_lowest_level=float(W[Epair < E_LO].sum()),
    weight_above_2p80=float(W[Epair > 2.80].sum()),
    weight_K_beyond_pi=float(w1[K1 > np.pi].sum()),
    weight_outside_band=float(W[~inside].sum()), forms={})
print(f"[A] kbar = {KB}: K = {Kbar:.4f}, E_cm = {E_cm:.4f}; fitted levels "
      f"{E_LO:.4f} .. {E_HI:.4f}; pair energy {Emean:.4f} +- {sigE:.4f}; "
      f"weight above the highest fitted level "
      f"{A['weight_above_highest_level']:.3f}, above 2.80 "
      f"{A['weight_above_2p80']:.4f}")
print("    form    2dd/dE(E_cm)  folded(momentum)  folded(Gauss E)  "
      "folded, E<=E_hi only")
ge = np.exp(-(EG - E_cm) ** 2 / (2 * sigE ** 2))
for name in R["accepted"]:
    tc = tau_curve(name)
    unf = float(np.interp(E_cm, EG, tc))
    fm = float((W[inside] * np.interp(Epair[inside], EG, tc)).sum()
               / W[inside].sum())
    fg = float(np.trapezoid(ge * tc, EG) / np.trapezoid(ge, EG))
    lo = inside & (Epair <= E_HI)
    fl = float((W[lo] * np.interp(Epair[lo], EG, tc)).sum() / W[lo].sum())
    A["forms"][name] = dict(unfolded=unf, folded_momentum=fm,
                            folded_gauss_E=fg, folded_below_E_hi=fl,
                            at_E_hi=float(np.interp(E_HI, EG, tc)),
                            at_2p50=float(np.interp(2.50, EG, tc)))
    print(f"    {name:6s}  {unf:+8.3f}     {fm:+8.3f}        {fg:+8.3f}"
          f"        {fl:+8.3f}")
for key in ("unfolded", "folded_momentum", "folded_gauss_E",
            "folded_below_E_hi", "at_E_hi", "at_2p50"):
    v = [f[key] for f in A["forms"].values()]
    A[key + "_range"] = [min(v), max(v)]
    A[key + "_primary"] = A["forms"][R["primary"]][key]
print(f"    unfolded at E_cm: primary {A['unfolded_primary']:+.2f}, range "
      f"{A['unfolded_range'][0]:+.2f} .. {A['unfolded_range'][1]:+.2f}")
print(f"    folded over the packets: primary {A['folded_momentum_primary']:+.2f},"
      f" range {A['folded_momentum_range'][0]:+.2f} .. "
      f"{A['folded_momentum_range'][1]:+.2f}")

# the superseded Breit-Wigner-plus-linear phase, for the record
bw = R["BWlin_A_ns12to22"]
tbw = 2 * (bw["b"] + (2 / bw["Gamma"])
           / (1 + (2 * (EG - bw["E_R"]) / bw["Gamma"]) ** 2))
A["old_BWlin"] = dict(
    params=bw, unfolded=float(np.interp(E_cm, EG, tbw)),
    unfolded_at_2p25=float(np.interp(2.25, EG, tbw)),
    folded_gauss_sigma_0p14=float(
        np.trapezoid(np.exp(-(EG - 2.25) ** 2 / (2 * 0.14 ** 2)) * tbw, EG)
        / np.trapezoid(np.exp(-(EG - 2.25) ** 2 / (2 * 0.14 ** 2)), EG)),
    folded_momentum=float((W[inside] * np.interp(Epair[inside], EG, tbw)).sum()
                          / W[inside].sum()))
print(f"    old BW+linear phase: unfolded {A['old_BWlin']['unfolded']:+.2f}, "
      f"Gaussian fold (sigma_E = 0.14 about 2.25) "
      f"{A['old_BWlin']['folded_gauss_sigma_0p14']:+.2f}, momentum fold "
      f"{A['old_BWlin']['folded_momentum']:+.2f}")
A["observed"] = dict(tau_obs="+3.9(14)", tau_dwell="+4.2(6)",
                     source="manuscript tab:delays (scripts/chai_dwell_time.py)")
out["A_cgkA_kbar4"] = A

# =========================================================== Part B
ere = np.load("data/round2_ere.npz")
kk, ee = ere["cgkel_disp_k"], ere["cgkel_disp_E"]
NC = 12
Ac = np.cos(np.outer(kk / 2, np.arange(NC)))
ccg, *_ = np.linalg.lstsq(Ac, ee, rcond=None)
Ec = lambda k: np.cos(np.multiply.outer(np.asarray(k, float) / 2,
                                        np.arange(NC))) @ ccg
pts = ere["cgkel_ref"]
pts = pts[np.argsort(pts[:, 1])]
dl = np.where((pts[:, 1] > 4.95) & (pts[:, 4] > 0), pts[:, 4] - np.pi,
              pts[:, 4])                          # unwrapped, falling
B = dict(couplings=[0.1, 2.0, 1.0], kbar=6, separation_staggered_sites=15,
         observed_crossing_time="36-37 (TC0 = 36.0 in "
         "scripts/chai_elastic_delay.py; data/chai_dwell_diagnostics.png)",
         thr_MMprime=float(ere["cgkel_thr"]),
         crossing_minus_pi_over_2=float(ere["cg_cross"]),
         crossing_p=float(ere["cg_cross_p"][1]), conventions={})
h = 1e-4
for lab, fac in (("K_equals_k", 1), ("K_equals_2k", 2)):
    K = fac * 6 * KUNIT
    v = float((Ec(K + h) - Ec(K - h)) / (2 * h))      # physical sites / time
    vs = 2 * v                                        # staggered sites / time
    Kq = fac * (6 * KUNIT + SIGK * kg)
    Ep = (Ec(Kq)[:, None] + Ec(Kq)[None, :]).ravel()
    Em = float((W * Ep).sum())
    sE = float(np.sqrt((W * (Ep - Em) ** 2).sum()))
    B["conventions"][lab] = dict(
        K=float(K), E_cm=float(2 * Ec(K)), dE_dK=v,
        speed_staggered_sites_per_time=vs,
        free_crossing_time=float(15 / (2 * vs)),
        pair_energy_mean=Em, pair_energy_rms=sE)
    print(f"[B] {lab}: K = {K:.4f}, 2E = {2*Ec(K):.4f}, speed {vs:.4f} "
          f"staggered sites per unit time, free crossing at t = "
          f"{15/(2*vs):.1f}; pair energy {Em:.4f} +- {sE:.4f}")
slopes = {}
for lo, hi in ((4.78, 4.95), (5.00, 5.15), (5.02, 5.14)):
    s = (pts[:, 1] > lo) & (pts[:, 1] < hi)
    c = np.polyfit(pts[s, 1], dl[s], 1)
    slopes[f"{lo:.2f}-{hi:.2f}"] = dict(n=int(s.sum()), two_ddelta_dE=float(2 * c[0]),
                                        E=[float(x) for x in pts[s, 1]])
    print(f"    levels with {lo} < E < {hi}: n = {s.sum()}, "
          f"2 d(delta)/dE = {2*c[0]:+.3f}")
for E0 in (4.859, 5.079):
    j = int(np.where(pts[:, 1] < E0)[0].max())
    sl = 2 * (dl[j + 1] - dl[j]) / (pts[j + 1, 1] - pts[j, 1])
    slopes[f"bracket_{E0}"] = dict(E=[float(pts[j, 1]), float(pts[j + 1, 1])],
                                   ns=[int(pts[j, 0]), int(pts[j + 1, 0])],
                                   two_ddelta_dE=float(sl))
    print(f"    two levels bracketing {E0}: {pts[j,1]:.4f}, {pts[j+1,1]:.4f} "
          f"-> {sl:+.3f}")
B["slopes"] = slopes
B["levels_above_crossing"] = [dict(ns=int(r[0]), E=float(r[1]), p=float(r[2]),
                                   delta_unwrapped=float(x))
                              for r, x in zip(pts, dl) if r[1] > 4.99]
B["crossing_kbar_units"] = dict(
    K_equals_k=float(B["crossing_p"] / KUNIT),
    K_equals_2k=float(B["crossing_p"] / (2 * KUNIT)))
B["observed"] = dict(tau_obs="-9.5(2.8)", tau_dwell="-8.3(4)",
                     source="manuscript tab:delays")
print(f"    -pi/2 crossing at p = {B['crossing_p']:.4f} = "
      f"{B['crossing_kbar_units']['K_equals_2k']:.2f} x 2pi/30 per staggered "
      f"site (K = 2k), {B['crossing_kbar_units']['K_equals_k']:.2f} if K = k")
out["B_elastic_kbar6"] = B

# same check of the convention on the eps = 0.2 collisions of Part A
chk = {}
for kb, tobs in ((4, 13.0), (8, 28.0)):
    row = {}
    for lab, fac in (("K_equals_k", 1), ("K_equals_2k", 2)):
        K = fac * kb * KUNIT
        v = float((E1(K + h) - E1(K - h)) / (2 * h))
        row[lab] = dict(E_cm=float(E2(K)), speed_staggered=2 * abs(v),
                        free_crossing_time=float(15 / (4 * abs(v))))
    row["read_from_diagnostic_figure"] = tobs
    chk[str(kb)] = row
    print(f"[A] kbar = {kb}: free crossing K=k {row['K_equals_k']['free_crossing_time']:.1f}, "
          f"K=2k {row['K_equals_2k']['free_crossing_time']:.1f}; read from "
          f"data/chai_dwell_diagnostics.png: about {tobs:.0f}")
out["A_convention_check"] = chk
out["A_convention_check"]["note"] = (
    "crossing times in read_from_diagnostic_figure are read by eye from the "
    "free-model lines of data/chai_dwell_diagnostics.png (about +-2)")

# kbar = 8 row of tab:delays (E_cm = 2.84 in the manuscript, not changed):
# k = 8 x 2pi/30 > pi/2, so K = 2k = 3.351 lies beyond the zone boundary.
# Lower branch at the folded momentum 2pi - K, and the folded branch M'
# (second level of the same momentum sector at N_s = 20, 16) for comparison.
Kf = 2 * np.pi - 2 * 8 * KUNIT
row8 = dict(K=float(2 * 8 * KUNIT), folded=float(Kf),
            twoE_lower_branch_at_folded=float(E2(Kf)))
b2 = []
for ns in (14, 16, 18, 20):
    d = np.load(f"data/deep_levels_cgkinA_ns{ns}.npz")
    g, ph = d["gaps"], d["phases"]
    for j in range(ns // 4 + 1):
        kq = 2 * np.pi * j / (ns // 2)
        m = (np.abs(np.angle(np.exp(1j * (ph - kq)))) < 1e-4) & (g > 0.1)
        lv = np.sort(g[m])            # one momentum sector: M, then M'
        b2.append((kq, lv[1]))
b2 = np.array(sorted(b2))
row8["twoE_upper_branch_interp"] = float(2 * np.interp(Kf, b2[:, 0], b2[:, 1]))
out["A_kbar8_row"] = row8
print(f"[A] kbar = 8: K = {row8['K']:.3f} -> folded {Kf:.3f}; 2E on the "
      f"lower branch {row8['twoE_lower_branch_at_folded']:.3f}, on the "
      f"folded branch M' {row8['twoE_upper_branch_interp']:.3f} "
      f"(manuscript: 2.84)")

json.dump(out, open("data/round2_delays.json", "w"), indent=1)
print("wrote data/round2_delays.json")
