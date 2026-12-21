"""Robustness of the hardware boost-asymmetry amplitude A (kingston, t <= 3).

Checks asked for by the December 2026 referee reads (paper/audit_board/
referee_2026-12/R2_hardware.md, findings R2-01, 02, 04, 05, 06, 08, and
R1_physics.md, findings R1-02, 03).  The assembly is the one of
scripts/hw_w00_coarse.py (same slice files, same transform, same matched
filter), re-implemented here so that nothing is written next to the
published tensor.  This script writes no file; redirect its output:

  PYTHONPATH=. .venv/bin/python scripts/asymmetry_robustness.py \
      > data/hw/analysis_2026-12-18/asymmetry_robustness.txt

Sections of the output
  1  A under four ways of imposing charge conservation, with the shot error
     as published (independent sites, not propagated through the projection)
     and propagated through the projection
  2  per-slice decomposition: template weight, contribution, slice amplitude
  3  mask: positions, a mask symmetrized about the insertion, kappa thresholds
  4  window scan, template fixed (published) and re-windowed with the data
  5  reference at the hardware Trotter step (the noiseless dt = 0.5 circuit)
  6  calibration scale: kappa rescaled by the measured central-site ratio
  7  shot bootstrap of the four fractional-gate slices (bit strings exist),
     which keeps the same-shot covariance between sites
  8  nulls from stored data: emulated rest packet, no-evolution maps, mirrors
 10  hardware amplitude against the emulated rest packet for each charge-conservation step
  9  the real-part map is the symmetrized tensor; fixed-q1 cuts of the stored
     tensor against the reference
"""
import json
import sys

import numpy as np

sys.path.insert(0, "scripts")
from htensor import Z2Lattice, analysis, asymmetry
from htensor.measure import split_current
from htensor import currents as cur

NS, VC = 50, 24
KAP_MIN, BETA_MIN = 0.05, 0.01
PS_WIN = 2
SIG_T = 1.5
MODES = ("none", "uniform", "weighted0", "paper")
LABEL = {"none": "no charge-conservation step",
         "uniform": "uniform shift, target zero",
         "weighted0": "error-weighted shift, target zero",
         "paper": "error-weighted shift, MPS at masked sites (published)"}

lat = Z2Lattice(NS, pbc=True)
tru = np.load("data/w_meson_ns50_k1.26_v3.npz")
idl = np.load("data/hw_t3_ideal50_k1.26.npz")
TIER3 = {0.5: "data/hw/job_tier3k_T05MERGED.npz",
         1.0: "data/hw/job_tier3i_T10RZZ.npz",
         1.5: "data/hw/job_tier3h_T15RZZ.npz",
         2.0: "data/hw/job_tier3f_T20RZZ.npz",
         3.0: "data/hw/job_tier3g_T30RZZ.npz"}
RZZ_JOBS = {1.0: ("d9nra4ssfqic73arckc0",), 1.5: ("d9nqeq8qs0bc73e3od9g",),
            2.0: ("d9nq7as60llc73cadh2g", "d9nqtfeij12s73fu7fbg"),
            3.0: ("d9nq7as60llc73cadh2g",)}
SHOTS = {}

meta = json.load(open("data/hw/job_tier3a_d9d3emkinv1c73aoguc0.json"))["circ_meta"][0]
id_a, c_a = float(meta["id_c"]), float(meta["ins_coeff"])
id_b = np.array([split_current(cur.charge_density(lat, v))[0] for v in range(NS)]).real


def connected(d):
    gv = analysis.subtract(d["corr_vac"], None, d["one_pt_vac"],
                           complex(d["insert_1pt_vac"]))[:, :NS]
    gw = analysis.subtract(d["corr_wp"], None, d["one_pt_wp"],
                           complex(d["insert_1pt_wp"]))[:, :NS]
    return gw - gv, gv


G_mps, g_vac = connected(tru)
A0 = float(tru["insert_1pt_wp"].real)


def ti_of(t):
    return int(np.argmin(np.abs(tru["times"] - t)))


# ---------------------------------------------------------------- t = 0 slice
def t0_slice():
    bits = np.load("data/hw/sq_bits_kingston.npz")["bits"].astype(np.int8)
    sq = np.array([lat.site_qubit(v) for v in range(NS)])
    sgn = np.array([(-1) ** v for v in range(NS)])

    def gauss_col(b, n):
        return ((-1) ** n * (1 - 2 * b[:, lat.site_qubit(n)])
                * (1 - 2 * b[:, lat.link_qubit(n - 1)])
                * (1 - 2 * b[:, lat.link_qubit(n)]))
    sel = np.ones(len(bits), bool)
    for n in range(VC - PS_WIN, VC + PS_WIN + 1):
        sel &= gauss_col(bits, n) > 0
    z = 1 - 2 * bits[sel][:, sq]
    j0 = (sgn[None, :] - z) / 2
    one0 = j0.mean(0)
    g0 = (j0 * j0[:, [VC]]).mean(0) - one0 * one0[VC]
    prod = j0 * j0[:, [VC]] - one0[None, :] * one0[VC]
    return g0 - g_vac[0].real, prod.std(0) / np.sqrt(len(j0)), np.ones(NS, bool)


# ------------------------------------------------------------ evolved slices
def load_slices(kap_min=KAP_MIN, files=TIER3):
    """-> times, G (pre-projection), G_err, mask, G_ref, kappa, anc.
    anc is the mirror-corrected ancilla-correlated part of G (what kappa
    divides); it is used only by the kappa-rescaling test."""
    rows = {0.0: t0_slice() + (np.ones(NS), np.zeros(NS))}
    for t, path in sorted(files.items()):
        d = np.load(path)
        C, Ce = d["C_cal"][0], np.asarray(d["C_err"][0]).real
        bet, kap = np.asarray(d["beta_v"][0]).real, np.asarray(d["kappa_v"][0]).real
        b_cal = d["b_cal"][0]
        b_err = np.asarray(d["b_err"][0]).real
        G = ((C - b_cal * A0) - g_vac[ti_of(t)]).real
        Ge = analysis.g_error(Ce, b_err, float(d["id_a"]), A0)
        ok = (kap > kap_min) & (np.abs(bet) > BETA_MIN)
        anc = (C - (id_a * (b_cal - id_b) + id_b * (A0 - id_a) + id_a * id_b)).real
        rows[t] = (G, Ge, ok, kap, anc)
        SHOTS[t] = int(d["nshot"])
    times = np.array(sorted(rows))
    out = [np.array([rows[t][k] for t in times]) for k in range(5)]
    G_ref = G_mps[[ti_of(t) for t in times]].real
    return times, out[0].real, out[1], out[2].astype(bool), G_ref, out[3], out[4]


def project(G, G_err, mask, G_ref, mode):
    G = G.copy()
    if mode == "none":
        return G
    for i in range(len(G)):
        m = mask[i]
        target = -G_ref[i][~m].sum() if mode == "paper" else 0.0
        viol = G[i][m].sum() - target
        w2 = G_err[i][m] ** 2 if mode in ("paper", "weighted0") else np.ones(int(m.sum()))
        G[i][m] -= viol * w2 / w2.sum()
    return G


# --------------------------------------------------------------- transform
x0 = analysis.ring_fold((np.arange(NS) - VC) / 2, lat.nx)
q0 = np.arange(-1.0, 6.001, 0.04)
q1 = 2 * np.pi * np.arange(-(lat.nx // 2), lat.nx // 2 + 1) / lat.nx
DT = DX = 0.5
sig_x = lat.nx / 2.0
reg = asymmetry.region_mask(q0)
odd = asymmetry.odd


def onesided(G, msk, times, sig_t=SIG_T, q0v=q0):
    wt = analysis.time_window(times, sig_t, "gauss").copy()
    wt[0] *= 0.5
    wx = np.exp(-x0 ** 2 / (2 * sig_x ** 2))[None, :] * msk
    et = np.exp(1j * np.outer(q0v, times))
    ex = np.exp(-1j * np.outer(x0, q1))
    return 2 * np.real(DT * DX * (et @ ((wt[:, None] * wx) * G) @ ex))


def kernel(mask, times, G_ref, sig_t=SIG_T, sig_t_template=None):
    """K[i, x] with A = sum K G on unmasked points, for the template of G_ref."""
    T = odd(onesided(G_ref, mask, times, sig_t_template or sig_t))[reg]
    den = float((T * T).sum())
    K = np.zeros((len(times), NS))
    for i in range(len(times)):
        for x in range(NS):
            if mask[i][x]:
                b = np.zeros((len(times), NS))
                b[i, x] = 1.0
                K[i, x] = float((T * odd(onesided(b, mask, times, sig_t))[reg]).sum()) / den
    return K


def proj_jacobian_err(K, G_err, mask, mode):
    """Shot error on A with the per-site errors pushed through the (linear)
    projection as well as the filter, sites independent.  Weights held fixed."""
    var = 0.0
    for i in range(len(K)):
        m = mask[i]
        k, s2 = K[i][m], G_err[i][m] ** 2
        if mode != "none":
            w = s2 if mode in ("paper", "weighted0") else np.ones(len(s2))
            w = w / w.sum()
            k = k - float((k * w).sum())   # A = K.G - (K.w)(1.G): each site gets k - K.w
        var += float((k ** 2 * s2).sum())
    return np.sqrt(var)


def amp(G, K):
    return float((K * G).sum())


def ideal_G(times):
    """Noiseless dt = 0.5 circuit, assembled like a hardware slice."""
    G_id, cen, anc_c = np.zeros((len(times), NS)), {}, {}
    for i, t in enumerate(times):
        r = int(np.argmin(np.abs(idl["times"] - t)))
        assert abs(idl["times"][r] - t) < 1e-9
        sx = np.array([idl[f"XB_{v}"][r] for v in range(NS)]) - id_b * idl["X"][r]
        B = np.array([idl[f"B_{v}"][r] for v in range(NS)])
        C = c_a * sx + id_a * (B - id_b) + id_b * (A0 - id_a) + id_a * id_b
        G_id[i] = (C - B * A0) - g_vac[ti_of(t)].real
        cen[t], anc_c[t] = float(C[VC]), float(c_a * sx[VC])
    return G_id, cen, anc_c


def main():
    np.set_printoptions(linewidth=140)
    times, G, G_err, mask, G_ref, kap, anc = load_slices()
    K = kernel(mask, times, G_ref)
    assert abs(amp(G_ref, K) - 1) < 1e-9

    stored = np.load("data/hw_w00_coarse_t3.npz")
    print("Robustness of the hardware asymmetry amplitude A  (scripts/asymmetry_robustness.py)")
    print(f"stored: A_hat {float(stored['A_hat']):.4f}  A_err {float(stored['A_err']):.4f}  "
          f"A_sys {float(stored['A_sys']):.4f}  sig_t {float(stored['sig_t'])}  "
          f"sigma_x' = N_x/2 = {sig_x} sites  time weights DT = {DT} on t = {times.tolist()}")
    Wp = onesided(project(G, G_err, mask, G_ref, "paper"), mask, times)
    Wr = onesided(G_ref, mask, times)
    print(f"reproduced map: max |W_hw - stored| = {np.abs(Wp - stored['W_hw']).max():.2e}; "
          f"corr(hw, MPS) on the stored q0 grid = {np.corrcoef(Wp.ravel(), Wr.ravel())[0, 1]:.3f}")

    # ---- 1
    print("\n== 1. A against the way charge conservation is imposed")
    print("sum over unmasked sites of G before any step (target zero): "
          + "  ".join(f"t={t:g}: {G[i][mask[i]].sum():+.3f}" for i, t in enumerate(times)))
    print("paper target (minus the MPS values at masked sites):         "
          + "  ".join(f"t={t:g}: {-G_ref[i][~mask[i]].sum():+.3f}" for i, t in enumerate(times)))
    e_ind = float(np.sqrt((K ** 2 * G_err ** 2 * mask).sum()))
    print(f"{'step':56s} {'A':>7s} {'shot, as published':>19s} {'shot, through step':>19s}")
    for mode in MODES:
        print(f"{LABEL[mode]:56s} {amp(project(G, G_err, mask, G_ref, mode), K):7.3f} {e_ind:19.3f} "
              f"{proj_jacobian_err(K, G_err, mask, mode):19.3f}")
    print("A of the shift alone (what each step adds), slice by slice:")
    for mode in MODES[1:]:
        dG = project(G, G_err, mask, G_ref, mode) - G
        print(f"  {mode:10s} " + "  ".join(f"t={t:g}: {float((K[i] * dG[i]).sum()):+.3f}"
                                          for i, t in enumerate(times)))
    print("summed variance right / left of the insertion (unmasked sites):")
    for i, t in enumerate(times[1:], 1):
        v = np.where(mask[i], G_err[i] ** 2, 0.0)
        r = sum(v[(VC + k) % NS] for k in range(1, 25))
        l = sum(v[(VC - k) % NS] for k in range(1, 25))
        print(f"  t={t:g}: right/left = {r / l:.2f}")

    # ---- 2
    print("\n== 2. Per-slice decomposition  A = sum_t c_t,  c_t = w_t a_t")
    print("w_t: template weight (sums to 1).  a_t: amplitude of the slice against its own template.")
    print("err: per-site errors of that slice through the filter, sites independent "
          "(for the projected tables, through the projection too).")
    w = np.array([float((K[i] * G_ref[i]).sum()) for i in range(len(times))])
    for mode in ("none", "uniform", "paper"):
        Gp = project(G, G_err, mask, G_ref, mode)
        c = np.array([float((K[i] * Gp[i]).sum()) for i in range(len(times))])
        e = []
        for i in range(len(times)):
            Ki = np.zeros_like(K)
            Ki[i] = K[i]
            e.append(proj_jacobian_err(Ki, G_err, mask, mode))
        e = np.array(e)
        print(f"-- {LABEL[mode]}")
        print(f"{'t':>4s} {'shots':>8s} {'w_t':>7s} {'c_t':>8s} {'err(c_t)':>9s} {'a_t':>8s} {'err(a_t)':>9s}")
        for i, t in enumerate(times):
            if i == 0:
                print(f"{t:4.1f} {'6415':>8s} {w[i]:7.3f} {c[i]:8.3f}   (the t = 0 slice drops out of the odd projection)")
                continue
            print(f"{t:4.1f} {SHOTS[t]:8d} {w[i]:7.3f} {c[i]:8.3f} {e[i]:9.3f} "
                  f"{c[i] / w[i]:8.2f} {e[i] / w[i]:9.2f}")
        a, ea = c[1:] / w[1:], e[1:] / w[1:]
        iv = 1 / ea ** 2
        mean = float((iv * a).sum() / iv.sum())
        chi1 = float((((a - 1) / ea) ** 2).sum())
        chim = float((((a - mean) / ea) ** 2).sum())
        print(f"   sum c_t = {c.sum():.3f};  chi2 of the five a_t against a common A = 1: {chi1:.1f} / 5;  "
              f"inverse-variance mean {mean:.2f} +- {1 / np.sqrt(iv.sum()):.2f} (chi2 {chim:.1f} / 4)")

    # ---- 3
    print("\n== 3. Mask")
    for i, t in enumerate(times[1:], 1):
        off = [int(n) - VC for n in np.where(~mask[i])[0]]
        ks = ", ".join(f"{o:+d} (kappa {kap[i][VC + o]:+.3f})" for o in off)
        print(f"  t={t:g}: masked at site offsets n - n0 = {ks}")
    it0 = int(np.argmin(np.abs(idl["times"])))
    sx0 = np.array([idl[f"XB_{v}"][it0] for v in range(NS)]) - id_b * idl["X"][it0]
    print("  ideal equal-time ancilla-correlated signal (the denominator of kappa_n) at offsets -5..+5:")
    print("   " + "  ".join(f"{o:+d}: {sx0[VC + o]:+.3f}" for o in range(-5, 6)))

    def run(mask_v, G_v=None, Ge_v=None, Gr_v=None):
        G_v = G if G_v is None else G_v
        Ge_v = G_err if Ge_v is None else Ge_v
        Gr_v = G_ref if Gr_v is None else Gr_v
        Kv = kernel(mask_v, times, Gr_v)
        return ({m: amp(project(G_v, Ge_v, mask_v, Gr_v, m), Kv) for m in MODES},
                float(np.sqrt((Kv ** 2 * Ge_v ** 2 * mask_v).sum())))

    msym = mask.copy()
    for i in range(1, len(times)):
        for n in np.where(~mask[i])[0]:
            msym[i][(2 * VC - n) % NS] = False
    rows = [("published mask (kappa > 0.05)", mask, None), ("symmetrized about the insertion", msym, None)]
    for km in (0.03, 0.10):
        _, G2, Ge2, m2, Gr2, _, _ = load_slices(kap_min=km)
        rows.append((f"kappa > {km:.2f}", m2, (G2, Ge2, Gr2)))
    alt = dict(TIER3)
    alt[1.0] = "data/hw/job_tier3b_POOLED.npz"
    _, G3, Ge3, m3, Gr3, _, _ = load_slices(files=alt)
    load_slices()                      # restore the SHOTS table of the published slices
    rows.append(("t=1.0 from the 290k-shot CZ repeat", m3, (G3, Ge3, Gr3)))
    print("  (last row: the t = 1.0 slice replaced by data/hw/job_tier3b_POOLED.npz, the CZ-basis repeat that")
    print("   the published tensor does not use; it has four masked sites at t = 1.0 instead of two)")
    print(f"  {'mask':34s} {'masked':>6s} " + " ".join(f"{m:>10s}" for m in MODES) + f" {'shot':>6s}")
    for name, mv, extra in rows:
        res, e = run(mv) if extra is None else run(mv, *extra)
        print(f"  {name:34s} {int((~mv[1:]).sum()):6d} " + " ".join(f"{res[m]:10.3f}" for m in MODES)
              + f" {e:6.3f}")

    # ---- 4
    print("\n== 4. Window scan (sigma_t = f x 1.5)")
    print(f"  {'':34s} " + " ".join(f"{'f=' + str(f):>8s}" for f in (0.75, 1.0, 1.5)) + f" {'half-range':>11s}")
    for mode in MODES:
        Gp = project(G, G_err, mask, G_ref, mode)
        fixed = [amp(Gp, kernel(mask, times, G_ref, sig_t=f * SIG_T, sig_t_template=SIG_T))
                 for f in (0.75, 1.0, 1.5)]
        both = [amp(Gp, kernel(mask, times, G_ref, sig_t=f * SIG_T)) for f in (0.75, 1.0, 1.5)]
        print(f"  {mode + ', template fixed':34s} " + " ".join(f"{a:8.3f}" for a in fixed)
              + f" {0.5 * np.ptp(fixed):11.3f}")
        print(f"  {mode + ', template re-windowed':34s} " + " ".join(f"{a:8.3f}" for a in both)
              + f" {0.5 * np.ptp(both):11.3f}")

    # ---- 5
    print("\n== 5. Reference at the hardware step (noiseless dt = 0.5 circuit, data/hw_t3_ideal50_k1.26.npz)")
    G_id, cen, anc_c = ideal_G(times)
    print(f"  {'t':>4s} {'hw C(t,x0)':>11s} {'err':>7s} {'MPS dt=0.1':>11s} {'ideal dt=0.5':>13s} "
          f"{'hw/MPS-1':>9s} {'hw/ideal-1':>11s} {'vs MPS/err':>11s} {'vs ideal/err':>13s}")
    for i, t in enumerate(times[1:], 1):
        d = np.load(TIER3[t])
        ch, ce = float(d["C_cal"][0][VC].real), float(d["C_err"][0][VC])
        cm = float(tru["corr_wp"][ti_of(t), VC].real)
        print(f"  {t:4.1f} {ch:11.4f} {ce:7.4f} {cm:11.4f} {cen[t]:13.4f} {100 * (ch / cm - 1):8.1f}% "
              f"{100 * (ch / cen[t] - 1):10.1f}% {(cm - ch) / ce:11.1f} {(cen[t] - ch) / ce:13.1f}")
    print("  rms over unmasked sites of (calibrated - reference) C(t,x), and of the stored error:")
    for i, t in enumerate(times[1:], 1):
        d = np.load(TIER3[t])
        m = mask[i]
        r = int(np.argmin(np.abs(idl["times"] - t)))
        sx = np.array([idl[f"XB_{v}"][r] for v in range(NS)]) - id_b * idl["X"][r]
        B = np.array([idl[f"B_{v}"][r] for v in range(NS)])
        Cid = c_a * sx + id_a * (B - id_b) + id_b * (A0 - id_a) + id_a * id_b
        Cm = tru["corr_wp"][ti_of(t), :NS].real
        Ch = d["C_cal"][0].real
        print(f"   t={t:g}: vs MPS dt=0.1 {np.sqrt(np.mean((Ch - Cm)[m] ** 2)):.4f}, vs ideal dt=0.5 "
              f"{np.sqrt(np.mean((Ch - Cid)[m] ** 2)):.4f}, rms stored error {np.sqrt(np.mean(d['C_err'][0][m] ** 2)):.4f}")
    K_id = kernel(mask, times, G_id)
    print("  noiseless dt = 0.5 circuit through the pipeline, against the dt = 0.1 template: "
          + ", ".join(f"{m} {amp(project(G_id, G_err, mask, G_ref, m), K):.3f}" for m in MODES))
    print("  hardware against a dt = 0.5 template (vacuum term still dt = 0.1): "
          + ", ".join(f"{m} {amp(project(G, G_err, mask, G_id, m), K_id):.3f}" for m in MODES))

    # ---- 6
    print("\n== 6. Calibration scale: every kappa_n of a slice multiplied by rho_t, the measured ratio of")
    print("   the calibrated to the ideal dt = 0.5 ancilla signal at the insertion site (anc -> anc / rho_t)")
    rho = np.ones(len(times))
    for i, t in enumerate(times[1:], 1):
        rho[i] = anc[i][VC] / anc_c[t]
    print("   rho_t: " + "  ".join(f"t={t:g}: {rho[i]:.3f}" for i, t in enumerate(times) if i))
    G_k = G + (1 / rho[:, None] - 1) * anc
    for mode in MODES:
        a0, a1 = amp(project(G, G_err, mask, G_ref, mode), K), amp(project(G_k, G_err, mask, G_ref, mode), K)
        print(f"   {mode:10s} A = {a0:.3f} -> {a1:.3f}   shift {a1 - a0:+.3f}")

    # ---- 7
    print("\n== 7. Shot bootstrap of the fractional-gate slices (t = 1.0, 1.5, 2.0, 3.0)")
    reps_m = bootstrap(times, G, G_err, mask, G_ref, K)

    # ---- 8
    print("\n== 8. Nulls from stored data")
    rest = np.load("data/w_meson_ns50_k0.00_v3.npz")
    G_rest = connected(rest)[0][[ti_of(t) for t in times]].real
    full = np.ones_like(mask)
    K_full = kernel(full, times, G_ref)
    print("  (i) emulated maps through the matched filter (template: emulated boosted packet)")
    print(f"      rest packet, hardware mask:      A_null = {amp(G_rest, K):+.3f}"
          f"   (uniform shift: {amp(project(G_rest, G_err, mask, G_rest, 'uniform'), K):+.3f}, "
          f"published projection: {amp(project(G_rest, G_err, mask, G_rest, 'paper'), K):+.3f})")
    print(f"      rest packet, no mask:            A_null = {amp(G_rest, K_full):+.3f}")
    print(f"      boosted packet, hardware mask, against the unmasked template: {amp(G_ref * mask, K_full):+.3f}"
          "   (1 by construction against the masked template)")
    print("  (ii) no-evolution maps: the equal-time integrand placed at every evolved time")
    G_id, _, _ = ideal_G(times)
    G_stat = np.repeat(G_id[[0]], len(times), axis=0)
    for mode in MODES:
        print(f"      ideal equal-time integrand, hardware mask, {mode:10s}: A = "
              f"{amp(project(G_stat, G_err, mask, G_ref if mode == 'paper' else G_stat, mode), K):+.3f}")
    print("      The mirror slice calibrated with its own mirror returns this ideal integrand identically")
    print("      (kappa_n is defined as mirror / ideal equal-time signal), so it carries no device information.")
    print("      Split-half version: half of the mirror shots calibrated with the other half, t = 1.0 to 3.0,")
    print("      t = 0.5 set to the ideal integrand.  Mean and spread over the bootstrap replicates:")
    for mode in MODES:
        vals = []
        for b in range(len(next(iter(reps_m.values())))):
            Gb = G_stat.copy()
            for t in reps_m:
                Gb[int(np.where(np.isclose(times, t))[0][0])] = reps_m[t][b]
            vals.append(amp(project(Gb, G_err, mask, G_ref if mode == 'paper' else G_stat, mode), K))
        lo, hi = np.percentile(vals, [15.87, 84.13])
        print(f"      {mode:10s}: A_null median {np.median(vals):+.3f}, half 68% interval {0.5 * (hi - lo):.3f}")

    # ---- 9
    print("\n== 9. Real-part map and fixed-q1 cuts")
    Gc = G_mps[[ti_of(t) for t in times]]
    qq = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
    full_c = onesided(Gc, full, times, q0v=qq)                 # 2 Re sum e^{i..} G, complex G
    full_m = onesided(Gc, full, times, q0v=-qq)[:, ::-1]       # W(-q0, -q1)
    re_only = onesided(Gc.real, full, times, q0v=qq)
    print(f"  emulated boosted packet, hardware times: max |W[Re C](q) - (W(q) + W(-q))/2| = "
          f"{np.abs(re_only - 0.5 * (full_c + full_m)).max():.1e}  (max |W| {np.abs(full_c).max():.3f})")
    Wh, Wf, We, band = stored["W_hw"], stored["W_ref"], float(stored["W_err"]), stored["band"]
    sel = (q0 >= 0) & (q0 <= 2.5)
    print("  stored tensor, cut at each q1: values at q0 = 0, and the largest |hw - MPS| over 0 <= q0 <= 2.5")
    print("  in units of the plotted half-band (W_err + band/2)")
    print(f"  {'q1':>6s} {'hw(q0=0)':>9s} {'MPS(q0=0)':>10s} {'half-band':>10s} {'max |d|/half-band':>18s} {'at q0':>6s}")
    j0 = int(np.argmin(np.abs(q0)))
    for j in range(len(q1)):
        hb = We + band[:, j] / 2
        r = np.abs(Wh[:, j] - Wf[:, j]) / hb
        jm = int(np.argmax(np.where(sel, r, 0)))
        print(f"  {q1[j]:6.2f} {Wh[j0, j]:9.3f} {Wf[j0, j]:10.3f} {hb[j0]:10.3f} {r[jm]:18.2f} {q0[jm]:6.2f}")

    # ---- 10
    print("\n== 10. Hardware amplitude against the emulated rest packet, for each charge-conservation step")
    print("  A_rest and A_boost: noiseless emulated rest and boosted packets through the same times, windows,")
    print("  mask and step (hardware error weights; 'paper' target = minus the packet's own MPS values at the")
    print("  masked sites, so that step does not move noiseless data).  shot = error of A through the step.")
    print(f"  {'step':12s} {'A':>7s} {'A_rest':>7s} {'A_boost':>8s} {'A-A_rest':>9s} {'shot':>6s} {'(A-A_rest)/shot':>16s}"
          f" {'A_boost-A_rest':>15s} {'(A-A_boost)/shot':>17s}")
    for mode in MODES:
        a = amp(project(G, G_err, mask, G_ref, mode), K)
        ar = amp(project(G_rest, G_err, mask, G_rest, mode), K)
        ab = amp(project(G_ref, G_err, mask, G_ref, mode), K)
        e = proj_jacobian_err(K, G_err, mask, mode)
        print(f"  {mode:12s} {a:7.3f} {ar:7.3f} {ab:8.3f} {a - ar:+9.3f} {e:6.3f} {(a - ar) / e:+16.2f}"
              f" {ab - ar:15.3f} {(a - ab) / e:+17.2f}")
    print(f"  with the published independent-site shot error {e_ind:.3f}: (A - A_rest)/shot = "
          + ", ".join(f"{(amp(project(G, G_err, mask, G_ref, m), K) - amp(project(G_rest, G_err, mask, G_rest, m), K)) / e_ind:+.2f}"
                      for m in MODES))
    print("  window scan, sigma_t = f x 1.5 (f = 0.75, 1, 1.5), data, rest packet and template re-windowed together:")
    for mode in MODES:
        Gp, Gr = project(G, G_err, mask, G_ref, mode), project(G_rest, G_err, mask, G_rest, mode)
        Ks = [kernel(mask, times, G_ref, sig_t=f * SIG_T) for f in (0.75, 1.0, 1.5)]
        ar = [amp(Gr, k) for k in Ks]
        dd = [amp(Gp, k) - amp(Gr, k) for k in Ks]
        print(f"  {mode:12s} A_rest " + " ".join(f"{v:6.3f}" for v in ar) + "   A - A_rest "
              + " ".join(f"{v:+6.3f}" for v in dd) + f"   half-range {0.5 * np.ptp(dd):.3f}")
    print(f"  rest packet without the mask (template unmasked): {amp(G_rest, K_full):.3f}")
    # where the rest-packet odd part comes from: symmetry of the prepared rest packet about the insertion
    rho = (rest["one_pt_wp"][0, :NS] - rest["one_pt_vac"][0, :NS]).real
    k = np.arange(1, 13)
    nrm = float(np.linalg.norm(rho[(VC + np.arange(-12, 14)) % NS]))
    a_site = float(np.linalg.norm(rho[(VC + k) % NS] - rho[(VC - k) % NS])) / nrm
    a_bond_p = float(np.linalg.norm(rho[(VC + 1 + k - 1) % NS] - rho[(VC - k + 1) % NS])) / nrm
    a_bond_m = float(np.linalg.norm(rho[(VC + 1 + k - 1) % NS] + rho[(VC - k + 1) % NS])) / nrm
    print("  prepared rest packet, charge density minus vacuum at t = 0, 12 sites either side:")
    print(f"    asymmetry under reflection about site {VC}:           {a_site:.3f} of its norm")
    print(f"    asymmetry under reflection about bond ({VC},{VC + 1}), even: {a_bond_p:.3f}, odd (with charge conjugation): {a_bond_m:.3f}")
    Gr0 = G_rest[0]
    g_site = float(np.linalg.norm(Gr0[(VC + k) % NS] - Gr0[(VC - k) % NS]) / np.linalg.norm(Gr0))
    print(f"    equal-time correlator G_rest(x, 0): odd part about the insertion site = {g_site:.3f} of its norm")


# -------------------------------------------------------------- bootstrap
def bootstrap(times, G, G_err, mask, G_ref, K, nboot=400, seed=20261218):
    """Resample shots of each evolved circuit and of its mirror (independently,
    Poisson weights), redo the calibration of scripts/losch_t3_pool.py
    (new_session_slice) and push each replicate through projection and filter.
    The t = 0.5 slice has no complete set of bit strings (130,000 of its
    277,000 shots are Estimator output) and keeps its stored errors.
    Returns split-half mirror replicates for the null of section 8."""
    KAP_GUARD = 0.02
    WING = np.abs(np.arange(NS) - VC) >= 6
    NSYS = 100
    it0 = int(np.argmin(np.abs(idl["times"])))
    sx_i0 = np.array([idl[f"XB_{v}"][it0] for v in range(NS)]) - id_b * idl["X"][it0]
    b_i0 = np.array([idl[f"B_{v}"][it0] for v in range(NS)])
    A0i = b_i0[VC]

    idx = {t: int(np.where(np.isclose(times, t))[0][0]) for t in RZZ_JOBS}

    def shots(key, jobs):
        b = np.concatenate([np.load(f"data/hw/losch_bits_{j}.npz")[key][:, ::-1] for j in jobs])
        z = (1.0 - 2.0 * b[:, 0:NSYS:2]).astype(np.float32)
        xa = (1.0 - 2.0 * b[:, NSYS]).astype(np.float32)
        return id_b[None, :].astype(np.float32) - 0.5 * z, xa

    def obs(Bs, xa, wgt):
        n = float(wgt.sum())
        B = (wgt @ Bs) / n
        sx = ((wgt * xa) @ Bs) / n - id_b * float((wgt * xa).sum() / n)
        return sx.astype(float), B.astype(float)

    def slice_G(t, p, m, bit_t=None, vac_t=None):
        row = int(np.argmin(np.abs(idl["times"] - (t if bit_t is None else bit_t))))
        bit = np.array([idl[f"B_{v}"][row] for v in range(NS)])
        kap = np.where(np.abs(sx_i0) > KAP_GUARD, m[0] / sx_i0, np.nan)
        kap = np.where(np.isnan(kap), np.nanmedian(kap), kap)
        bet = np.where(np.abs(b_i0 - 0.5) > KAP_GUARD, (m[1] - 0.5) / (b_i0 - 0.5), 1.0)
        b_cal = 0.5 + (p[1] - 0.5) / bet
        for par in (0, 1):
            s = WING & (np.arange(NS) % 2 == par)
            b_cal[np.arange(NS) % 2 == par] -= np.mean(b_cal[s] - bit[s])
        with np.errstate(divide="ignore", invalid="ignore"):
            ancv = c_a * p[0] / kap
        C = ancv + id_a * (b_cal - id_b) + id_b * (A0i - id_a) + id_a * id_b
        Gs = (C - b_cal * A0) - g_vac[ti_of(t if vac_t is None else vac_t)].real
        # a resampled kappa can vanish exactly at a masked site (integer counts);
        # masked sites are never used, unmasked ones must be finite
        bad = ~np.isfinite(Gs)
        if (bad & mask[idx[t]]).any():
            return None                    # an unmasked kappa resampled to exactly zero: redraw
        return np.where(bad, 0.0, Gs)

    rng = np.random.default_rng(seed)
    reps = {t: [] for t in RZZ_JOBS}
    reps_m = {t: [] for t in RZZ_JOBS}
    for t, jobs in RZZ_JOBS.items():
        Bp, xp = shots(f"t{t:.1f}", jobs)
        Bm, xm = shots(f"m{t:.1f}", jobs)
        one = slice_G(t, obs(Bp, xp, np.ones(len(xp), np.float32)), obs(Bm, xm, np.ones(len(xm), np.float32)))
        dmax = np.abs(one - G[idx[t]])[mask[idx[t]]].max()
        print(f"  t={t:g}: {len(xp)} shots; rebuilt from bit strings, max |G - stored G| on unmasked sites = {dmax:.1e}")
        redrawn = 0
        while len(reps[t]) < nboot:
            wp = rng.poisson(1.0, len(xp)).astype(np.float32)
            wm = rng.poisson(1.0, len(xm)).astype(np.float32)
            g = slice_G(t, obs(Bp, xp, wp), obs(Bm, xm, wm))
            if g is None:
                redrawn += 1
                continue
            reps[t].append(g)
        while len(reps_m[t]) < nboot:
            half = rng.random(len(xm)) < 0.5
            g = slice_G(t, obs(Bm, xm, half.astype(np.float32)),
                        obs(Bm, xm, (~half).astype(np.float32)), bit_t=0.0, vac_t=0.0)
            if g is not None:
                reps_m[t].append(g)
        reps[t] = np.array(reps[t])
        k_un = np.abs(np.asarray(np.load(TIER3[t])["kappa_v"][0]).real)
        print(f"        {redrawn} replicates redrawn; smallest unmasked |kappa| = "
              f"{k_un[mask[idx[t]]].min():.3f} at site offset {int(np.argmin(np.where(mask[idx[t]], k_un, 9))) - VC:+d}")
    i05 = int(np.where(np.isclose(times, 0.5))[0][0])
    def h68(v):
        lo, hi = np.percentile(v, [15.87, 84.13])
        return 0.5 * float(hi - lo)

    print(f"  {nboot} replicates, seed {seed}.  Projection weights are the stored errors, held fixed.")
    print("  'boot68' is half the central 68% interval of the replicates and 'boot sd' their standard")
    print("  deviation.  They differ where a small kappa makes the replicate distribution heavy-tailed.")
    print(f"  {'step':12s} {'A':>7s} {'indep. sites':>13s} {'boot68 (4 slices)':>18s} {'boot sd':>8s} "
          f"{'t=0.5 stored':>13s} {'boot68 (+) t=0.5':>17s}")
    for mode in MODES:
        As = []
        for b in range(nboot):
            Gb = G.copy()
            for t in RZZ_JOBS:
                Gb[idx[t]] = reps[t][b]
            As.append(amp(project(Gb, G_err, mask, G_ref, mode), K))
        sb, sd = h68(As), float(np.std(As, ddof=1))
        K05 = np.zeros_like(K)
        K05[i05] = K[i05]
        s05 = proj_jacobian_err(K05, G_err, mask, mode)
        Krest = K.copy()
        Krest[i05] = 0
        sind = proj_jacobian_err(Krest, G_err, mask, mode)
        print(f"  {mode:12s} {amp(project(G, G_err, mask, G_ref, mode), K):7.3f} {sind:13.3f} {sb:18.3f} {sd:8.3f} "
              f"{s05:13.3f} {np.hypot(sb, s05):17.3f}")
    print("  'indep. sites': the stored per-site errors of the same four slices through projection and filter.")
    print("  Bootstrap error (boot68) of the slice amplitude a_t:")
    w = np.array([float((K[i] * G_ref[i]).sum()) for i in range(len(times))])
    for t in RZZ_JOBS:
        out = []
        for mode in ("none", "uniform", "paper"):
            vals = []
            for b in range(nboot):
                Gb = G.copy()
                Gb[idx[t]] = reps[t][b]
                Gp = project(Gb, G_err, mask, G_ref, mode)
                vals.append(float((K[idx[t]] * Gp[idx[t]]).sum()) / w[idx[t]])
            out.append(f"{mode} {h68(vals):.2f}")
        print(f"   t={t:g}: " + ", ".join(out))
    return reps_m


if __name__ == "__main__":
    main()
