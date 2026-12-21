"""Small exact calculations behind the RP review cards (referee R1, Dec 2026).

Everything runs in the Gauss-law-resolved Q = 0 basis (htensor.gf_engine),
with a dense eigendecomposition of H, so evolution to negative times is exact.

  A  packets: exact target (band-projected, optimized interpolator) and the
     prepared circuit state (vacuum ansatz + L = 3 block), rest and boosted
  B  R1-08: two-sided transform against the one-sided estimator; the three
     residuals (combined symmetry, reflection, preparation) in one norm
  C  R1-05/06: the two-band model of scripts_helpers_ridge.model_correlator,
     split by the band of the intermediate state
  D  R1-13: size of the second term of the commutator, W(-q0, -q1)
  E  R1-14: index order of the negative-time relation
  F  R1-19: continuity residual with a J^1 insertion, exact evolution
  G  R1-15/16: f-sum rule of the vacuum tensor, exact and as sampled in production
  H  R1-04: momentum-off-diagonal terms of the eigenstate correlator

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/rp_exact_checks.py --ns 10
writes data/analysis_2026-12-18/rp_exact_checks_ns<N>.json (refuses to overwrite).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.integrate import cumulative_simpson

sys.path.insert(0, ".")
from htensor import Z2Lattice, analysis  # noqa: E402
from htensor import currents as cur  # noqa: E402
from htensor import gf_engine as gf  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--ns", type=int, default=10)
p.add_argument("--parts", default="BCDEFGH")
p.add_argument("--out", default=None)
args = p.parse_args()

M0, G2, ETA = 0.7, 1.1, 1.3
NS = args.ns
OUT = args.out or f"data/analysis_2026-12-18/rp_exact_checks_ns{NS}.json"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; not overwriting")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


lat = Z2Lattice(NS, pbc=True)
sp = gf.GFSpace(lat)
Hop = gf.GFHamiltonian(sp, M0, G2, ETA)
dim = sp.dim
Hd = np.empty((dim, dim), complex)
eye = np.eye(dim, dtype=complex)
for j in range(dim):
    Hd[:, j] = Hop.apply(eye[:, j])
assert np.abs(Hd - Hd.conj().T).max() < 1e-12
EV, V = np.linalg.eigh(Hd)
E0 = EV[0]
log(f"N_s = {NS}: dim {dim}, E0/N_s = {E0 / NS:.6f}, lowest gaps {np.round(EV[1:8] - E0, 4)}")

CENTER = 4 if NS == 10 else 2 * (NS // 4)       # even site; x0 = CENTER / 2
X0 = CENTER // 2
stag = (-1.0) ** np.arange(NS)
J0 = 0.5 * (stag[:, None] - sp.zs.astype(float))          # (ns, dim), diagonal
x = analysis.ring_fold((np.arange(NS) - CENTER) / 2, lat.nx)
refl = (2 * CENTER - np.arange(NS)) % NS                  # site reflection about CENTER
TIMES = np.arange(0.0, 8.01, 0.5)
res = {"ns": NS, "dim": dim, "center": CENTER, "couplings": [M0, G2, ETA],
       "E0_per_site": float(E0 / NS), "M": float(EV[1] - E0)}


def evolve(vec, t):
    """e^{-iHt} vec, exactly."""
    return V @ (np.exp(-1j * EV * t) * (V.conj().T @ vec))


def corr_grid(psi, times, ins_vec=None):
    """C[i, v] = <psi| J0(v, t_i) O |psi> and P[i, v] = <J0(v, t_i)>, O = J0(CENTER) unless ins_vec = O|psi>."""
    ket0 = J0[CENTER] * psi if ins_vec is None else ins_vec
    a = V.conj().T @ psi
    b = V.conj().T @ ket0
    C = np.empty((len(times), NS), complex)
    P = np.empty((len(times), NS), complex)
    for i, t in enumerate(times):
        ph = np.exp(-1j * EV * t)
        bra, ket = V @ (ph * a), V @ (ph * b)
        C[i] = J0 @ (bra.conj() * ket)
        P[i] = J0 @ (bra.conj() * bra)
    return C, P


def G_of(psi, vac, times):
    """Connected, vacuum-subtracted G(t, v), as in scripts/analyze_w_meson.py."""
    out = []
    for st in (psi, vac):
        C, P = corr_grid(st, times)
        out.append(C - P * complex(np.vdot(st, J0[CENTER] * st)))
    return out[0] - out[1]


# ------------------------------------------------------------------ A: states
TH = np.load("data/w00_vac_ns50.npz")["thetas"]
vac_prep = gf.gf_vacuum_state(sp, TH)
vac_ex = V[:, 0].copy()
res["vacuum"] = {
    "fidelity_prepared": float(abs(np.vdot(vac_ex, vac_prep)) ** 2),
    "rho_exact": float(np.vdot(vac_ex, J0[0] * vac_ex).real),
    "rho_prepared": float(np.vdot(vac_prep, J0[0] * vac_prep).real)}
band = gf.gf_band(sp, M0, G2, ETA)
packets = {}
for tag, k0 in (("rest", 0.0), ("boosted", 2 * np.pi / 5)):
    mix = gf.gf_optimize_interpolator(sp, band, k0=k0, sigma_x=0.75, x0=X0)
    tgt, frac = gf.gf_packet_target(sp, band, k0, 0.75, x0=X0, mix=mix["mix"])
    z = np.load(f"data/wp10reg_params_k{'0.00' if tag == 'rest' else '1.26'}_L3.npz", allow_pickle=True)
    eng = gf.GFEngine(sp, CENTER, int(z["L"]), offsets=[int(o) for o in z["offsets"]])
    prep = eng.state(vac_prep, z["vec"])
    F = float(abs(np.vdot(tgt, prep)) ** 2)
    packets[tag] = dict(k0=k0, target=tgt, prepared=prep)
    res.setdefault("packets", {})[tag] = dict(k0=float(k0), band_fraction=frac, fidelity_prepared=F)
    log(f"{tag}: k0 = {k0:.4f}, f_1M = {frac ** 2:.4f}, F(prepared | target) = {F:.4f}")
log(f"vacuum: {res['vacuum']}")


def l2(a):
    return float(np.sqrt(np.sum(np.abs(a) ** 2)))


# ------------------------------------------------------------------ B: R1-08
if "B" in args.parts:
    Q0 = np.arange(-1.0, 6.001, 0.04)
    ks = np.arange(-(lat.nx // 2), lat.nx // 2 + 1)
    Q1 = 2 * np.pi * ks / lat.nx
    t_full = np.concatenate([-TIMES[:0:-1], TIMES])
    sig_t, sig_x = TIMES[-1] / 3, lat.nx / 6
    ridge = (Q0 >= -0.2) & (Q0 <= 1.0)
    B = {"windows": dict(sigma_t=sig_t, sigma_x=sig_x, dt=0.5, q0=[-1, 6], q1="allowed, |q1| <= pi"),
         "norm": "L2 over all sites and the 17 stored times, relative to the L2 norm of G; "
                 "'max' is the largest entry relative to the largest |G|"}
    Gs = {}
    for tag in ("rest", "boosted"):
        for kind, vac in (("target", vac_ex), ("prepared", vac_prep)):
            psi = packets[tag][kind]
            Gp = G_of(psi, vac, TIMES)
            Gn = G_of(psi, vac, -TIMES)
            Gs[(tag, kind)] = Gp
            G2s = np.concatenate([Gn[:0:-1], Gp])
            W2 = analysis.windowed_ft(t_full, x, G2s, Q0, Q1, sig_t, sig_x)
            W1 = analysis.onesided_ft(TIMES, x, Gp, Q0, Q1, sig_t, sig_x, 0.5, 0.5)
            pk = np.abs(W2.real).max()
            d = W1 - W2.real
            odd = lambda W: 0.5 * (W - W[:, ::-1])
            # the same with no spatial window (allowed momenta), the limit the wide N_s = 50 window approaches
            W2n = analysis.windowed_ft(t_full, x, G2s, Q0, Q1, sig_t, 1e9).real
            W1n = analysis.onesided_ft(TIMES, x, Gp, Q0, Q1, sig_t, 1e9, 0.5, 0.5)
            pkn = np.abs(W2n).max()
            dn = W1n - W2n
            # raw correlator (no subtraction), the norm of the reflection residual quoted in the paper
            Cp = corr_grid(psi, TIMES)[0]
            Cn = corr_grid(psi, -TIMES)[0]
            # combined symmetry: G(x, -t) = conj G(-x, t); reflection: G(x, t) = G(-x, t)
            th = Gn[1:] - np.conj(Gp[1:, refl])
            rf = Gp - Gp[:, refl]
            B[f"{tag}_{kind}"] = dict(
                peak_W_twosided=float(pk),
                imag_twosided_max_over_peak=float(np.abs(W2.imag).max() / pk),
                onesided_minus_twosided_max=float(np.abs(d).max() / pk),
                onesided_minus_twosided_rms=float(np.sqrt(np.mean(d ** 2)) / pk),
                ridge_max=float(np.abs(d[ridge]).max() / pk),
                ridge_rms=float(np.sqrt(np.mean(d[ridge] ** 2)) / pk),
                odd_twosided_max_over_peak=float(np.abs(odd(W2.real)).max() / pk),
                odd_onesided_max_over_peak=float(np.abs(odd(W1)).max() / pk),
                odd_difference_max_over_peak=float(np.abs(odd(d)).max() / pk),
                combined_symmetry_residual_l2=l2(th) / l2(Gp[1:]),
                combined_symmetry_residual_max=float(np.abs(th).max() / np.abs(Gp).max()),
                reflection_residual_l2=l2(rf) / l2(Gp),
                reflection_residual_max=float(np.abs(rf).max() / np.abs(Gp).max()),
                nowindow=dict(
                    peak_W_twosided=float(pkn),
                    onesided_minus_twosided_max=float(np.abs(dn).max() / pkn),
                    onesided_minus_twosided_rms=float(np.sqrt(np.mean(dn ** 2)) / pkn),
                    ridge_max=float(np.abs(dn[ridge]).max() / pkn),
                    odd_twosided_max_over_peak=float(np.abs(odd(W2n)).max() / pkn),
                    odd_onesided_max_over_peak=float(np.abs(odd(W1n)).max() / pkn),
                    odd_difference_max_over_peak=float(np.abs(odd(dn)).max() / pkn)),
                raw_C00_reflection_max=float(np.abs(Cp - Cp[:, refl]).max() / np.abs(Cp).max()),
                raw_C00_reflection_max_t0=float(np.abs(Cp[0] - Cp[0, refl]).max() / np.abs(Cp[0]).max()),
                raw_C00_combined_max=float(np.abs(Cn[1:] - np.conj(Cp[1:, refl])).max() / np.abs(Cp).max()),
                raw_C00_combined_l2=l2(Cn[1:] - np.conj(Cp[1:, refl])) / l2(Cp[1:]),
                raw_C00_reflection_l2=l2(Cp - Cp[:, refl]) / l2(Cp))
            r_ = B[f"{tag}_{kind}"]
            log(f"B {tag:7s} {kind:8s}: no x window: W1-W2 max {r_['nowindow']['onesided_minus_twosided_max']:.4f} "
                f"rms {r_['nowindow']['onesided_minus_twosided_rms']:.4f} odd(W2) {r_['nowindow']['odd_twosided_max_over_peak']:.4f} "
                f"odd(W1) {r_['nowindow']['odd_onesided_max_over_peak']:.4f} odd diff {r_['nowindow']['odd_difference_max_over_peak']:.4f}"
                f" | raw C00: reflection max {r_['raw_C00_reflection_max']:.4f} (t=0 {r_['raw_C00_reflection_max_t0']:.4f}) "
                f"combined max {r_['raw_C00_combined_max']:.4f}")
            log(f"B {tag:7s} {kind:8s}: W1-W2 max {B[f'{tag}_{kind}']['onesided_minus_twosided_max']:.4f} "
                f"rms {B[f'{tag}_{kind}']['onesided_minus_twosided_rms']:.4f} | Theta l2 "
                f"{B[f'{tag}_{kind}']['combined_symmetry_residual_l2']:.4f} max "
                f"{B[f'{tag}_{kind}']['combined_symmetry_residual_max']:.4f} | R l2 "
                f"{B[f'{tag}_{kind}']['reflection_residual_l2']:.4f} max "
                f"{B[f'{tag}_{kind}']['reflection_residual_max']:.4f} | odd(W2) "
                f"{B[f'{tag}_{kind}']['odd_twosided_max_over_peak']:.4f} odd(W1) "
                f"{B[f'{tag}_{kind}']['odd_onesided_max_over_peak']:.4f}")
        dG = Gs[(tag, "prepared")] - Gs[(tag, "target")]
        B[f"{tag}_prepared_minus_target"] = dict(
            l2=l2(dG) / l2(Gs[(tag, "target")]),
            l2_t_le_6=l2(dG[:13]) / l2(Gs[(tag, "target")][:13]),
            max=float(np.abs(dG).max() / np.abs(Gs[(tag, "target")]).max()))
        log(f"B {tag}: prepared - target, l2 {B[f'{tag}_prepared_minus_target']['l2']:.4f} "
            f"max {B[f'{tag}_prepared_minus_target']['max']:.4f}")
    res["B_onesided"] = B

# ------------------------------------------------------------------ C: two-band model
if "C" in args.parts and NS == 10:
    gaps = EV - E0
    keep = np.where((gaps > 2.0) & (gaps < 3.5))[0]
    S = V[:, keep]
    Ek = EV[keep]
    isM = gaps[keep] < 3.0778 + 1e-6                 # E(pi) separates M from the folded branch
    Mv = np.array([S.conj().T @ (J0[v][:, None] * S) for v in range(NS)])
    SIG_T, SIG_X = 8.0 / 3.0, 0.83
    Q1S = np.array([2 * np.pi / 5, -2 * np.pi / 5, 4 * np.pi / 5, -4 * np.pi / 5])
    Q0m = np.arange(-0.6, 1.601, 0.04)
    Cc = {"n_states": int(len(keep)), "n_M": int(isM.sum()), "gaps": [float(g) for g in gaps[keep]],
          "windows": dict(sigma_t=SIG_T, sigma_x=SIG_X), "q1": Q1S.tolist()}
    cache = np.load("data/ridge_overlay_cache.npz") if (NS == 10 and os.path.exists("data/ridge_overlay_cache.npz")) else None
    for tag in ("rest", "boosted"):
        f = S.conj().T @ packets[tag]["target"]
        one0 = np.conj(f) @ Mv[CENTER] @ f
        parts = {k: np.zeros((len(TIMES), NS), complex) for k in ("M", "Mp", "onept")}
        for i, t in enumerate(TIMES):
            ph = np.exp(-1j * Ek * t)
            a = ph * f
            r = Mv[CENTER] @ f
            for v in range(NS):
                parts["M"][i, v] = np.conj(a) @ (Mv[v][:, isM] @ (ph[isM] * r[isM]))
                parts["Mp"][i, v] = np.conj(a) @ (Mv[v][:, ~isM] @ (ph[~isM] * r[~isM]))
                parts["onept"][i, v] = (np.conj(a) @ Mv[v] @ a) * one0
        Gm = parts["M"] + parts["Mp"] - parts["onept"]
        ft = lambda G: analysis.onesided_ft(TIMES, x, G, Q0m, Q1S, SIG_T, SIG_X, 0.5, 0.5)
        Wm, Wintra, Winter = ft(Gm), ft(parts["M"] - parts["onept"]), ft(parts["Mp"])
        ftn = lambda G: analysis.onesided_ft(TIMES, x, G, Q0m, Q1S, SIG_T, 1e9, 0.5, 0.5)
        Wn, Wn_intra, Wn_inter = ftn(Gm), ftn(parts["M"] - parts["onept"]), ftn(parts["Mp"])
        rec = dict(nowindow=dict(
                       peak_total=[float(Wn[:, j].max()) for j in range(4)],
                       peak_q0=[float(Q0m[Wn[:, j].argmax()]) for j in range(4)],
                       intra_at_peak=[float(Wn_intra[Wn[:, j].argmax(), j]) for j in range(4)],
                       inter_at_peak=[float(Wn_inter[Wn[:, j].argmax(), j]) for j in range(4)]),
                   packet_weight_in_M=float(np.sum(np.abs(f[isM]) ** 2)),
                   packet_weight_in_Mp=float(np.sum(np.abs(f[~isM]) ** 2)),
                   peak_total=[float(Wm[:, j].max()) for j in range(4)],
                   peak_q0=[float(Q0m[Wm[:, j].argmax()]) for j in range(4)],
                   intra_at_peak=[float(Wintra[Wm[:, j].argmax(), j]) for j in range(4)],
                   inter_at_peak=[float(Winter[Wm[:, j].argmax(), j]) for j in range(4)],
                   intra_max_abs=[float(np.abs(Wintra[:, j]).max()) for j in range(4)],
                   inter_max=[float(Winter[:, j].max()) for j in range(4)])
        # the exact N_s-site G against the model, same windows
        Gex = G_of(packets[tag]["target"], vac_ex, TIMES)
        Wex = ft(Gex)
        rec["model_vs_exact_rms_over_peak"] = [
            float(np.sqrt(np.mean((Wm[:, j] - Wex[:, j]) ** 2)) / np.abs(Wex[:, j]).max()) for j in range(4)]
        if cache is not None:
            ref = cache["model_rest" if tag == "rest" else "model_boost"]
            rec["max_diff_from_cached_model"] = float(np.abs(Wm - ref).max())
            dat = cache["data_rest" if tag == "rest" else "data_boost"]
            rec["rms_data_minus_model_over_peak"] = [
                float(np.sqrt(np.mean((dat[:, j] - Wm[:, j]) ** 2)) / np.abs(dat[:, j]).max()) for j in range(4)]
        # time-domain comparison with the stored N_s = 50 data on the five sites nearest the insertion
        d50 = np.load(f"data/w_meson_ns50_k{'0.00' if tag == 'rest' else '1.26'}_v3.npz")
        n50, c50 = int(d50["ns"]), int(d50["center"])
        G50 = (d50["corr_wp"][:, :n50] - d50["one_pt_wp"][:, :n50] * complex(d50["insert_1pt_wp"])) \
            - (d50["corr_vac"][:, :n50] - d50["one_pt_vac"][:, :n50] * complex(d50["insert_1pt_vac"]))
        offs = np.arange(-2, 3)
        a50, a10 = G50[:, (c50 + offs) % n50], Gm[:, (CENTER + offs) % NS]
        rec["time_domain_5site_rms_over_max"] = float(np.sqrt(np.mean(np.abs(a50 - a10) ** 2)) / np.abs(a50).max())
        rec["time_domain_5site_max_over_max"] = float(np.abs(a50 - a10).max() / np.abs(a50).max())
        Cc[tag] = rec
        log(f"C {tag}: weights M {rec['packet_weight_in_M']:.4f} M' {rec['packet_weight_in_Mp']:.2e}; peaks "
            f"{np.round(rec['peak_total'], 3)} at q0 {np.round(rec['peak_q0'], 2)}; intra at peak "
            f"{np.round(rec['intra_at_peak'], 3)}; inter at peak {np.round(rec['inter_at_peak'], 3)}; "
            f"cached-model diff {rec.get('max_diff_from_cached_model')}; data-model rms "
            f"{np.round(rec.get('rms_data_minus_model_over_peak', []), 4)}; 5-site time-domain rms "
            f"{rec['time_domain_5site_rms_over_max']:.4f} max {rec['time_domain_5site_max_over_max']:.4f}")
        log(f"C {tag} no x window: peaks {np.round(rec['nowindow']['peak_total'], 3)} at q0 "
            f"{np.round(rec['nowindow']['peak_q0'], 2)}; intra {np.round(rec['nowindow']['intra_at_peak'], 3)}; "
            f"inter {np.round(rec['nowindow']['inter_at_peak'], 3)}")
    res["C_two_band"] = Cc

# ------------------------------------------------------------------ D: R1-13
if "D" in args.parts and NS == 10:
    # (i) which states below a one-meson eigenstate does J0(q) reach?
    D = {"eigenstates": []}
    gaps = EV - E0
    q_all = 2 * np.pi * np.arange(-lat.nx, lat.nx + 1) / lat.nx          # |q1| <= 2 pi
    xs = np.arange(NS) / 2
    for i_k, kk in enumerate(band["k"]):
        if kk < -1e-9:
            continue
        st = band["states"][i_k]
        Ek_ = band["energy"][i_k]
        rows = []
        for q in q_all:
            Jq = (np.exp(-1j * q * xs)[:, None] * J0).sum(0) * st          # J0(q)|k>
            amp = V.conj().T @ Jq
            lower = np.where(gaps < Ek_ - 1e-6)[0]
            for n in lower:
                w = float(abs(amp[n]) ** 2 / NS)
                if w > 1e-10:
                    rows.append(dict(q1=float(q), q0=float(Ek_ - gaps[n]), n_gap=float(gaps[n]), weight=w))
        D["eigenstates"].append(dict(k=float(kk), E=float(Ek_), lower_state_terms=rows))
        inside = [r for r in rows if abs(r["q1"]) <= np.pi + 1e-9]
        log(f"D eigenstate k = {kk:+.3f}, E = {Ek_:.4f}: {len(rows)} terms with E_n < E(k); inside |q1| <= pi: "
            + "; ".join(f"(q1 {r['q1']:+.2f}, q0 {r['q0']:.3f}, n at {r['n_gap']:.3f}, w {r['weight']:.4f})" for r in inside))
    # (ii) packets: W(q) against W(-q) in the ridge region, long time window, no spatial window
    TL = np.arange(0.0, 240.01, 0.5)
    tfl = np.concatenate([-TL[:0:-1], TL])
    q0 = np.arange(-4.0, 4.0001, 0.01)
    Q1 = 2 * np.pi * np.arange(-(lat.nx // 2), lat.nx // 2 + 1) / lat.nx
    for tag in ("rest", "boosted"):
        psi = packets[tag]["target"]
        Gp, Gn = G_of(psi, vac_ex, TL), G_of(psi, vac_ex, -TL)
        W = analysis.windowed_ft(tfl, x, np.concatenate([Gn[:0:-1], Gp]), q0, Q1, 60.0, 1e9).real
        pos = (q0 > 0.03) & (q0 < 1.0)
        neg = (q0 < -0.03) & (q0 > -1.0)
        ip = np.trapezoid(np.abs(W[pos]), q0[pos], axis=0)                 # per q1
        im_ = np.trapezoid(np.abs(W[neg]), q0[neg], axis=0)[::-1]         # W(-q0, -q1) at +q1
        vacl = (q0 < -2.5) & (q0 > -3.4)
        iv = np.trapezoid(np.abs(W[vacl]), q0[vacl], axis=0)[::-1]
        D[f"packet_{tag}"] = dict(q1=Q1.tolist(), ridge_weight_W=ip.tolist(), ridge_weight_W_minus_q=im_.tolist(),
                                  ratio=(im_ / ip).tolist(), total_ratio=float(im_.sum() / ip.sum()),
                                  mass_shell_weight_W_minus_q=iv.tolist())
        log(f"D packet {tag}: int|W(q)| over 0.03<q0<1 per q1 {np.round(ip, 4)}; same for W(-q) {np.round(im_, 4)}; "
            f"total ratio {im_.sum() / ip.sum():.4f}; weight of W(-q) at 2.5<q0<3.4: {np.round(iv, 4)}")
    res["D_commutator"] = D

# ------------------------------------------------------------------ E: R1-14
if "E" in args.parts:
    J1d = []
    for b in range(NS):
        op = cur.bond_current(lat, b, ETA)
        m = np.empty((dim, dim), complex)
        for j in range(dim):
            m[:, j] = sp.apply(op, eye[:, j])
        J1d.append(m)
    # a non-stationary state invariant under (reflection about CENTER) x (time reversal)
    psi = vac_ex + 0.8 * (J0[CENTER] * vac_ex)
    psi /= np.linalg.norm(psi)
    ev = np.vdot(psi, Hd @ psi).real
    spread = float(np.sqrt(np.vdot(Hd @ psi, Hd @ psi).real - ev ** 2))
    ts = np.arange(0.5, 4.01, 0.5)

    def c10(state, t, b):            # <J1_b(t) J0_CENTER(0)>
        return np.vdot(evolve(state, t), J1d[b] @ evolve(J0[CENTER] * state, t))

    def c01(state, t, n, b):         # <J0_n(t) J1_b(0)>
        return np.vdot(evolve(state, t), J0[n] * evolve(J1d[b] @ state, t))

    out = {}
    for name, st in (("theta_invariant_nonstationary", psi), ("vacuum", vac_ex)):
        same, swap, scale = 0.0, 0.0, 0.0
        for t in ts:
            for b in range(NS):
                br = (2 * CENTER - b - 1) % NS              # bond b reflected about site CENTER
                lhs = c10(st, -t, b)
                scale = max(scale, abs(lhs))
                same = max(same, abs(lhs - np.conj(c10(st, t, br))))
                # printed form, C^{01} with its insertion at bond b and the probe at site CENTER
                swap = max(swap, abs(lhs - np.conj(c01(st, t, CENTER, b))))
        out[name] = dict(same_index_order=float(same / scale), exchanged_index_order=float(swap / scale))
    out["energy_spread_of_test_state"] = spread
    res["E_index_order"] = out
    log(f"E index order: {out}")

# ------------------------------------------------------------------ F: J1 insertion continuity
if "F" in args.parts and "E" in args.parts:
    def cont(c00, c10_):
        div = c10_ - np.roll(c10_, 1, axis=1)
        lhs = c00[1:] - c00[:1]
        rhs = -cumulative_simpson(div, dx=0.5, axis=0, initial=0.0)[1:]
        return float(np.abs(lhs - rhs).max() / np.abs(lhs).max())

    Fr = {}
    for tag in ("rest", "boosted"):
        psi = packets[tag]["prepared"]
        for ins_name, ins in (("J0", J0[CENTER] * psi), ("J1", J1d[CENTER] @ psi)):
            a, b_ = V.conj().T @ psi, V.conj().T @ ins
            c00 = np.empty((len(TIMES), NS), complex)
            c10_ = np.empty((len(TIMES), NS), complex)
            for i, t in enumerate(TIMES):
                ph = np.exp(-1j * EV * t)
                bra, ket = V @ (ph * a), V @ (ph * b_)
                c00[i] = J0 @ (bra.conj() * ket)
                c10_[i] = [np.vdot(bra, J1d[b] @ ket) for b in range(NS)]
            Fr[f"{tag}_{ins_name}_insertion_exact_ns{NS}"] = cont(c00, c10_)
        k = "0.00" if tag == "rest" else "1.26"
        for ins_name, fn in (("J0", f"data/w_meson_ns50_k{k}_v3.npz"), ("J1", f"data/w_meson_j1_ns50_k{k}.npz")):
            d = np.load(fn)
            c = d["corr_wp"]
            Fr[f"{tag}_{ins_name}_insertion_stored_ns50"] = cont(c[:, :50], c[:, 50:])
    res["F_continuity_simpson_max"] = Fr
    log(f"F continuity: {json.dumps(Fr)}")

# ------------------------------------------------------------------ G: f-sum rule
if "G" in args.parts:
    Hhop = gf.GFHamiltonian(sp, 0.0, 0.0, ETA)
    qs = 2 * np.pi * np.arange(1, lat.nx // 2 + 1) / lat.nx
    qhat2 = 4 * np.sin(qs / 4) ** 2
    Gr = {"q1": qs.tolist()}
    for name, st in (("exact_vacuum", vac_ex), ("prepared_vacuum", vac_prep)):
        e_hop = float(np.vdot(st, Hhop.apply(st)).real / NS)
        # i d/dt <J0(v, t) J0(c)> at t = 0 is <[J0(v), H] J0(c)>
        kc = J0[CENTER] * st
        Hk = Hd @ kc
        Hs = Hd @ st
        m1x = np.array([np.vdot(st, J0[v] * Hk) - np.vdot(Hs, J0[v] * kc) for v in range(NS)])
        m1 = np.array([np.sum(0.5 * np.exp(-1j * q * x) * m1x) for q in qs])
        rec = dict(e_hop_per_bond=e_hop, rhs_minus_e_hop_over_4=-e_hop / 4,
                   first_moment_over_qhat2=(m1.real / qhat2).tolist(),
                   first_moment_imag_max=float(np.abs(m1.imag).max()))
        # the same moment from a sampled, windowed, completed transform as in production
        for dt_s, T_s in ((0.5, 6.0), (0.5, 8.0), (0.1, 6.0)):
            ts = np.arange(0.0, T_s + 1e-9, dt_s)
            C, P = corr_grid(st, ts)
            c = C - P * complex(np.vdot(st, J0[CENTER] * st))
            cn_ = corr_grid(st, -ts)[0] - corr_grid(st, -ts)[1] * complex(np.vdot(st, J0[CENTER] * st))
            tf = np.concatenate([-ts[:0:-1], ts])
            cf = np.concatenate([cn_[:0:-1], c])
            w = np.arange(-np.pi / dt_s, np.pi / dt_s, 0.002)
            W = analysis.windowed_ft(tf, x, cf, w, qs, T_s / 3, 1e9).real
            mom = (w[:, None] * W).sum(0) * 0.002 / (2 * np.pi)
            rec[f"sampled_dt{dt_s}_T{T_s:g}_over_qhat2"] = (mom / qhat2).tolist()
        Gr[name] = rec
        log(f"G {name}: e_hop {e_hop:.6f}, -e_hop/4 {-e_hop / 4:.6f}, exact first moment / qhat^2 "
            f"{np.round(rec['first_moment_over_qhat2'], 6)}; sampled dt 0.5 T 6: "
            f"{np.round(rec['sampled_dt0.5_T6_over_qhat2'], 6)}; dt 0.1: {np.round(rec['sampled_dt0.1_T6_over_qhat2'], 6)}")
    res["G_fsum"] = Gr

# ------------------------------------------------------------------ H: off-diagonal terms
if "H" in args.parts and NS == 10:
    ks_ = np.array(band["k"])
    Sb = np.array(band["states"]).T                                   # (dim, n_k)
    q = 4 * np.pi / 5
    Jq = (np.exp(-1j * q * x)[:, None] * J0).sum(0)                    # sum_x e^{-iqx} J0(x), diagonal
    Tm = Sb.conj().T @ ((Jq * J0[CENTER])[:, None] * Sb)               # <k'| J0(q) J0(c) |k> at t = 0
    Tv = np.vdot(vac_ex, Jq * J0[CENTER] * vac_ex)
    Tm = Tm - Tv * np.eye(len(ks_))                                    # vacuum term removed
    res["H_offdiagonal"] = dict(k=ks_.tolist(), q1=q, abs_matrix=np.abs(Tm).tolist(),
                                max_diag=float(np.abs(np.diag(Tm)).max()),
                                max_offdiag=float(np.abs(Tm - np.diag(np.diag(Tm))).max()))
    log(f"H <k'|J0(q)J0(c)|k> at q1 = 4pi/5: largest diagonal {res['H_offdiagonal']['max_diag']:.4f}, "
        f"largest off-diagonal {res['H_offdiagonal']['max_offdiag']:.4f}")

json.dump(res, open(OUT, "w"), indent=1)
log(f"wrote {OUT}")
