"""Round-3 code hygiene (REVIEW_ROUND2 "Still open" item 22): quantify the
functional inconsistencies left in the pre-existing code.  Reads existing
data and library code; modifies no pre-existing file.

Stages (default: all except `sv`, which takes about six minutes):

  gf          gf_engine.gf_band: orthonormality of the returned band states at
              N_s = 8..20, run-to-run scatter, and the effect on f_1M, on the
              packet target and on the transfer certificate F
  sv          spectroscopy.meson_band / exact.lowest_physical_states at
              N_s = 6, 8, 10 (full statevector): the same defect in +-k pairs;
              effect on the N_s = 10 training target, on the axial matrix
              elements A(k', k) and on the two-band ridge model
  dispersion  the six-knot clamped dispersion splines of phase_shifts_v2.py,
              rt_levels_luscher.py, predict_tables.py and factorization.py
              against the refined dispersion of round2_ere.py (cosine series
              through the one-meson levels of all volumes), and the shift of
              each number derived from them
  threshold   predict_tables.py: the MM' threshold it computes at each
              coupling point, and why the Davoudi one is 5.731
  kbar        cgkel_phase_figure.py / chai_elastic_delay.py: the elastic
              collision of Chai et al. at K = kbar 2 pi/30 and at twice that
  wpkey       the data key wp_fidelity_ns8

  PYTHONPATH=. .venv/bin/python scripts/round3_code_hygiene.py [stage ...]

Writes data/round3_code_hygiene.json (stages merge into the existing file).
"""
import glob
import json
import os
import sys
import time

import numpy as np
import scipy.linalg
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, curve_fit

from htensor import Z2Lattice, exact, spectroscopy, stateprep, block_engine, analysis
from htensor import gf_engine as gfe
from htensor import currents as cur

M0, G2, ETA = 0.7, 1.1, 1.3
OUT = "data/round3_code_hygiene.json"
VOLS = (8, 10, 12, 14, 16, 18, 20)
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


def fold(d):
    return (np.asarray(d) + np.pi / 2) % np.pi - np.pi / 2


# =============================================================== stage gf
def gram_defect(vectors):
    S = np.array(vectors)
    G = S.conj() @ S.T
    off = np.abs(G - np.eye(len(S)))
    return float(off.max()), float(np.abs(np.diag(G) - 1).max())


def qr_multiplets(band):
    """The proposed fix, applied after the fact: QR inside each multiplet."""
    worst = 0.0
    for i, mult in enumerate(band["multiplets"]):
        if len(mult) > 1:
            S = np.array(mult)
            worst = max(worst, float(np.abs(S.conj() @ S.T - np.eye(len(S))).max()))
            q, _ = np.linalg.qr(S.T)
            band["multiplets"][i] = [np.ascontiguousarray(q[:, j])
                                     for j in range(q.shape[1])]
            band["states"][i] = band["multiplets"][i][0]
    return worst


def gf_numbers(space, band, vac, psi, k0, sigma, x0):
    mix = gfe.gf_optimize_interpolator(space, band, k0=k0, sigma_x=sigma, x0=x0)
    tgt, frac = gfe.gf_packet_target(space, band, k0, sigma, x0, mix["mix"])
    p, pvac = gfe.band_weights(band, psi)
    return dict(f1M=mix["band_fraction"], norm_ratio=frac,
                F=float(abs(np.vdot(tgt, psi)) ** 2), p_band=float(p.sum()),
                p_kpi=float(p[np.argmin(np.abs(np.abs(band["k"]) - np.pi))])
                if np.any(np.abs(np.abs(band["k"]) - np.pi) < 1e-9) else 0.0), tgt


def stage_gf(res):
    th = np.load("data/vac_prod.npz", allow_pickle=True)["thetas"]
    packets = {}
    for name, fn in (("rest", "data/wp10reg_params_k0.00_L3.npz"),
                     ("boosted", "data/wp10reg_params_k1.26_L3.npz")):
        z = np.load(fn, allow_pickle=True)
        packets[name] = dict(vec=np.asarray(z["vec"]), offsets=[int(o) for o in z["offsets"]],
                             L=int(z["L"]), k0=float(z["k0"]), sigma=float(z["sigma"]))
    out = {}
    for ns in VOLS:
        sp_ = gfe.GFSpace(Z2Lattice(ns, pbc=True))
        nx = ns // 2
        x0, center = nx // 2, 2 * (nx // 2)          # train_packets.geometry
        vac = gfe.gf_vacuum_state(sp_, th, "+")
        psis = {n: gfe.GFEngine(sp_, center, p["L"], offsets=p["offsets"]).state(vac, p["vec"])
                for n, p in packets.items()}
        rows = []
        for rep in range(3 if ns >= 14 else 1):
            band = gfe.gf_band(sp_, M0, G2, ETA)
            members = [band["vacuum"]] + [s for ms in band["multiplets"] for s in ms]
            off, diag = gram_defect(members)
            raw = {}
            for n, p in packets.items():
                raw[n], t_raw = gf_numbers(sp_, band, vac, psis[n], p["k0"], p["sigma"], x0)
                raw[n]["_t"] = t_raw
            in_mult = qr_multiplets(band)
            off2, _ = gram_defect([band["vacuum"]] + [s for ms in band["multiplets"] for s in ms])
            row = dict(call=rep, sector_dim_max=int(band["sector_dim"].max()),
                       solver="eigsh" if band["sector_dim"].max() > 400 else "eigh",
                       degeneracy=[int(d) for d in band["degeneracy"]],
                       gram_offdiag_as_returned=off, gram_diag_dev=diag,
                       gram_offdiag_in_multiplet=in_mult, gram_offdiag_after_qr=off2)
            for n, p in packets.items():
                fx, t_fx = gf_numbers(sp_, band, vac, psis[n], p["k0"], p["sigma"], x0)
                t_raw = raw[n].pop("_t")
                row[n] = dict(as_returned=raw[n], after_qr=fx,
                              target_infidelity_raw_vs_qr=float(1 - abs(np.vdot(t_raw, t_fx)) ** 2))
            rows.append(row)
            log(f"gf ns={ns} call {rep} [{row['solver']}]: Gram off-diag {off:.2e} "
                f"(in multiplet {in_mult:.2e}, after QR {off2:.1e}); boosted f_1M "
                f"{row['boosted']['as_returned']['f1M']:.6f} -> {row['boosted']['after_qr']['f1M']:.6f}, "
                f"F {row['boosted']['as_returned']['F']:.6f} -> {row['boosted']['after_qr']['F']:.6f}, "
                f"p_band {row['boosted']['as_returned']['p_band']:.6f} -> "
                f"{row['boosted']['after_qr']['p_band']:.6f}; rest F "
                f"{row['rest']['as_returned']['F']:.6f} -> {row['rest']['after_qr']['F']:.6f}")
        out[ns] = rows
    # where the defect arises: the sector eigenvectors themselves
    sp_ = gfe.GFSpace(Z2Lattice(16, pbc=True))
    H = gfe.GFHamiltonian(sp_, M0, G2, ETA)
    Hk, R, idx = gfe._sector_hamiltonian(sp_, H, np.pi)
    import scipy.sparse.linalg as spla
    w, v = spla.eigsh(Hk, k=3, which="SA", tol=1e-9, ncv=20)
    o = np.argsort(w)
    w, v = w[o], v[:, o]
    gv = abs(np.vdot(v[:, 0], v[:, 1]))
    resid = [float(np.linalg.norm(Hk @ v[:, i] - w[i] * v[:, i])) for i in range(2)]
    wr, vr = np.linalg.eigh(Hk.toarray())
    out["root_cause_ns16_kpi"] = dict(
        dtype=str(Hk.dtype), is_real=bool(abs(Hk.imag).max() < 1e-14),
        eigsh_doublet_split=float(w[1] - w[0]), eigsh_doublet_overlap=float(gv),
        eigsh_residuals=resid, eigh_doublet_overlap=float(abs(np.vdot(vr[:, 0], vr[:, 1]))),
        note="scipy eigsh on a complex Hermitian operator runs ARPACK's general complex "
             "driver (znaupd/zneupd); Ritz vectors of an exactly degenerate eigenvalue come "
             "back as exact eigenvectors that are not mutually orthogonal")
    log(f"root cause, ns=16 k=pi sector ({Hk.dtype}): eigsh doublet overlap {gv:.3e}, residuals "
        f"{resid}, dense eigh overlap {out['root_cause_ns16_kpi']['eigh_doublet_overlap']:.1e}")
    res["gf"] = out


# =============================================================== stage sv
_MEMO = {}
_orig_lps = exact.lowest_physical_states
_orig_t2 = spectroscopy._t2_phases


def _lps_memo(lat, m0, g2=1.0, eta=1.0, k=4, matrix_free=False, ncv=None, maxiter=None):
    key = (lat.ns, m0, g2, eta, k, matrix_free)
    if key not in _MEMO:
        # optional disk cache of the raw eigsh output (R3_SV_CACHE=<dir>), so a
        # restart of the N_s = 10 part does not repeat the 6.5-minute solve
        cdir = os.environ.get("R3_SV_CACHE")
        fn = cdir and os.path.join(cdir, f"lps_ns{lat.ns}_k{k}_mf{int(matrix_free)}.npz")
        if fn and os.path.exists(fn):
            z = np.load(fn)
            _MEMO[key] = (z["e"], z["v"])
        else:
            _MEMO[key] = _orig_lps(lat, m0, g2, eta, k=k, matrix_free=matrix_free, ncv=ncv,
                                   maxiter=maxiter)
            if fn:
                np.savez(fn, e=_MEMO[key][0], v=_MEMO[key][1])
    e, v = _MEMO[key]
    return e.copy(), v.copy()


def cluster_qr(energies, vecs, tol=1e-5):
    """Proposed patch for exact.lowest_physical_states: orthonormalize inside
    each degenerate cluster (QR in energy order)."""
    vecs = vecs.copy()
    i = 0
    while i < len(energies):
        j = i + 1
        while j < len(energies) and abs(energies[j] - energies[i]) < tol:
            j += 1
        if j - i > 1:
            q, _ = np.linalg.qr(vecs[:, i:j])
            vecs[:, i:j] = q
        i = j
    return vecs


def _lps_fixed(lat, m0, g2=1.0, eta=1.0, k=4, matrix_free=False, ncv=None, maxiter=None):
    e, v = _lps_memo(lat, m0, g2, eta, k=k, matrix_free=matrix_free, ncv=ncv, maxiter=maxiter)
    return e, cluster_qr(e, v)


def _t2_fixed(states, energies, lat, degeneracy_tol=1e-5):
    """Proposed patch for spectroscopy._t2_phases: orthonormalize the cluster,
    then take the Schur vectors of the (unitary) T2 block, which are
    orthonormal even when T2 eigenvalues repeat (the k = pi doublet)."""
    resolved, phases = [], []
    i = 0
    while i < len(states):
        j = i + 1
        while j < len(states) and abs(energies[j] - energies[i]) < degeneracy_tol:
            j += 1
        q, _ = np.linalg.qr(np.array(states[i:j]).T)
        block = [np.ascontiguousarray(q[:, c]) for c in range(q.shape[1])]
        tblock = [spectroscopy.translate(s, lat) for s in block]
        m = np.array([[np.vdot(a, tb) for tb in tblock] for a in block])
        T, Z = scipy.linalg.schur(m, output="complex")
        for col in range(len(block)):
            s_new = sum(Z[k, col] * block[k] for k in range(len(block)))
            resolved.append(s_new / np.linalg.norm(s_new))
            phases.append(np.angle(T[col, col]))
        i = j
    return resolved, np.array(phases)


def a_structure(lat, band, vc, x0):
    """scripts/ridge_model.py 'structural checks': A(k', k) and its scatter
    over sites (the manuscript's 'departures from eq:staggeredME')."""
    sts, ks = band["states"], band["k"]
    Mv = np.array([[[np.vdot(sp, exact.apply_pauli_sum(cur.charge_density(lat, v), s))
                     for s in sts] for sp in sts] for v in range(lat.ns)])
    mix0 = spectroscopy.optimize_interpolator(lat, band, k0=0.0, sigma_x=0.75, x0=x0)
    wp0, _ = spectroscopy.meson_wavepacket(lat, band, k0=0.0, sigma_x=0.75, x0=x0,
                                           mix=mix0["mix"])
    f0 = np.array([np.vdot(s, wp0) for s in sts])
    U = np.exp(1j * np.angle(f0))
    x_v = (np.arange(lat.ns) - vc) / 2
    Am = []
    for v in range(lat.ns):
        ph = np.exp(-1j * (ks[None, :] - ks[:, None]) * x_v[v])
        Am.append((-1) ** v * ph * (np.conj(U)[:, None] * Mv[v] * U[None, :]))
    Am = np.array(Am)
    Amean = Am.mean(axis=0)
    return dict(scatter=float(np.abs(Am - Amean).max() / np.abs(Amean).max()),
                A_diag_times_nx=[float(x) for x in (np.real(np.diag(Amean)) * lat.nx)],
                im_over_re=float(np.abs(Amean.imag).max() / np.abs(Amean.real).max()),
                asym=float(np.abs(Amean - Amean.T).max() / np.abs(Amean).max())), Amean


def sv_case(ns, n_states, matrix_free, fixed):
    exact.lowest_physical_states = _lps_fixed if fixed else _lps_memo
    spectroscopy._t2_phases = _t2_fixed if fixed else _orig_t2
    try:
        lat = Z2Lattice(ns, pbc=True)
        if n_states is None:
            n_states = 2 * lat.nx + 4               # meson_band's default
        band = spectroscopy.meson_band(lat, M0, G2, ETA, n_states=n_states,
                                       matrix_free=matrix_free)
        e_all, v_all = exact.lowest_physical_states(lat, M0, G2, ETA, k=n_states,
                                                    matrix_free=matrix_free)
    finally:
        exact.lowest_physical_states = _orig_lps
        spectroscopy._t2_phases = _orig_t2
    return lat, band, e_all, v_all


def stage_sv(res):
    out = {}
    for ns, n_states, mf in ((6, None, False), (8, None, False), (10, 14, True)):
        row = {}
        keep = {}
        for label, fixed in (("as_returned", False), ("patched", True)):
            lat, band, e_all, v_all = sv_case(ns, n_states, mf, fixed)
            off_eig, _ = gram_defect(list(v_all.T))
            off_band, _ = gram_defect([band["vacuum"]] + band["states"])
            T2 = [spectroscopy.translate(s, lat) for s in band["states"]]
            t2res = max(float(np.linalg.norm(t - np.vdot(s, t) * s)) for s, t in zip(band["states"], T2))
            row[label] = dict(k=[float(x) for x in band["k"]],
                              gram_offdiag_eigsh_vectors=off_eig,
                              gram_offdiag_band=off_band,
                              t2_eigen_residual_max=t2res)
            keep[label] = (lat, band, e_all, v_all)
            log(f"sv ns={ns} {label}: eigsh-vector Gram off-diag {off_eig:.2e}, band Gram "
                f"off-diag {off_band:.2e}, max |T2 s - <T2> s| {t2res:.2e}")
        out[ns] = row
        if ns != 10:
            continue
        # ---- N_s = 10: training target, A(k', k), two-band ridge model
        th = np.load("data/vac_prod.npz", allow_pickle=True)["thetas"]
        vac10 = stateprep.ansatz_state(lat, th)
        cache = np.load("data/ridge_overlay_cache.npz")
        Q0, Q1S = cache["Q0"], cache["Q1S"]
        TIMES = np.arange(0.0, 8.01, 0.5)
        x10 = analysis.ring_fold((np.arange(lat.ns) - 4) / 2, lat.nx)
        from scripts_helpers_ridge import model_correlator, onesided_ft
        stored_ridge = np.load("data/ridge_model_ns10.npz")
        models = {}
        for label in ("as_returned", "patched"):
            lat, band, e_all, v_all = keep[label]
            r = row[label]
            for name, fn in (("rest", "data/wp10reg_params_k0.00_L3.npz"),
                             ("boosted", "data/wp10reg_params_k1.26_L3.npz")):
                z = np.load(fn, allow_pickle=True)
                vec, offsets, L = np.asarray(z["vec"]), [int(o) for o in z["offsets"]], int(z["L"])
                k0, sig = float(z["k0"]), float(z["sigma"])
                mix = spectroscopy.optimize_interpolator(lat, band, k0=k0, sigma_x=sig, x0=2)
                target, _ = spectroscopy.meson_wavepacket(lat, band, k0=k0, sigma_x=sig, x0=2,
                                                          mix=mix["mix"])
                psi = block_engine.BlockEngine(lat, 4, L, offsets=offsets).state(vac10, vec)
                r[name] = dict(F=float(abs(np.vdot(target, psi)) ** 2),
                               f1M=float(mix["band_fraction"]),
                               F_stored_objective=float(z["F"]),
                               l2_penalty=5e-6 * float(vec @ vec))
                keep[label + name] = target
                log(f"   {label} {name}: F(ns=10 sv target) {r[name]['F']:.6f}, f_1M "
                    f"{r[name]['f1M']:.6f} (stored objective {float(z['F']):.6f})")
            st, Amean = a_structure(lat, band, 4, 2)
            r["A_structure"] = st
            log(f"   {label}: A(k,k) N_x = {np.round(st['A_diag_times_nx'], 4)}, site scatter "
                f"{st['scatter']:.5f} (stored {float(stored_ridge['scatter']):.5f})")
            # two-band ridge model exactly as scripts/final_ridge_overlay.py
            gaps = e_all - e_all[0]
            keepi = [i for i in range(len(e_all)) if 2.0 < gaps[i] < 3.5]
            sts, Ek = [v_all[:, i] for i in keepi], e_all[keepi]
            mW = {}
            for name, k0 in (("rest", 0.0), ("boosted", 2 * np.pi / 5)):
                mix = spectroscopy.optimize_interpolator(lat, band, k0=k0, sigma_x=0.75, x0=2)
                wp, _ = spectroscopy.meson_wavepacket(lat, band, k0=k0, sigma_x=0.75, x0=2,
                                                      mix=mix["mix"])
                f = np.array([np.vdot(s, wp) for s in sts])
                Gm, _ = model_correlator(lat, sts, Ek, f, 4, TIMES, M0, G2, ETA)
                mW[name] = onesided_ft(TIMES, x10, Gm, Q0, Q1S, 8.0 / 3.0, 0.83, 0.5, 0.5)
            models[label] = mW
            rr = {}
            for name in ("rest", "boosted"):
                dW = cache["data_" + ("rest" if name == "rest" else "boost")]
                cW = cache["model_" + ("rest" if name == "rest" else "boost")]
                rr[name] = dict(
                    rms_over_peak=[float(np.sqrt(np.mean((dW[:, j] - mW[name][:, j]) ** 2))
                                         / np.abs(dW[:, j]).max()) for j in range(len(Q1S))],
                    rms_over_peak_cached_model=[
                        float(np.sqrt(np.mean((dW[:, j] - cW[:, j]) ** 2)) / np.abs(dW[:, j]).max())
                        for j in range(len(Q1S))],
                    max_dev_from_cached_model_over_peak=float(
                        np.abs(mW[name] - cW).max() / np.abs(cW).max()),
                    n_model_states=len(sts),
                    model_basis_gram_offdiag=gram_defect(sts)[0])
                log(f"   {label} {name}: ridge rms(data - model)/peak at q1 = +-2pi/5, +-4pi/5: "
                    f"{np.round(rr[name]['rms_over_peak'], 4)} (cached model: "
                    f"{np.round(rr[name]['rms_over_peak_cached_model'], 4)}); max |model - cached|"
                    f"/peak {rr[name]['max_dev_from_cached_model_over_peak']:.4f}")
            r["ridge"] = rr
        row["compare"] = dict(
            target_infidelity_rest=float(1 - abs(np.vdot(keep["as_returnedrest"], keep["patchedrest"])) ** 2),
            target_infidelity_boosted=float(
                1 - abs(np.vdot(keep["as_returnedboosted"], keep["patchedboosted"])) ** 2),
            ridge_model_max_change_over_peak={
                n: float(np.abs(models["as_returned"][n] - models["patched"][n]).max()
                         / np.abs(models["patched"][n]).max()) for n in ("rest", "boosted")})
        log(f"   target infidelity as-returned vs patched: rest "
            f"{row['compare']['target_infidelity_rest']:.2e}, boosted "
            f"{row['compare']['target_infidelity_boosted']:.2e}; ridge model max change/peak "
            f"{row['compare']['ridge_model_max_change_over_peak']}")
    res["sv"] = out


# ========================================================= stage dispersion
NCOS = 12


def unfolded_band(prefix):
    """round2_ere.py: one-meson energies of all volumes, unfolded through
    k = pi into the folded branch (largest volume at each k)."""
    unf = {}
    for ns in VOLS:
        d = np.load(f"data/{prefix}_ns{ns}.npz")
        g, ph = d["gaps"], d["phases"]
        L = ns // 2
        for j in range(L // 2 + 1):
            k = 2 * np.pi * j / L
            sec = sorted(x for x, q in zip(g, ph)
                         if abs(np.angle(np.exp(1j * (q - k)))) < 1e-4 and x > 0.1)
            unf.setdefault(round(k, 9), []).append((ns, sec[0]))
            unf.setdefault(round(2 * np.pi - k, 9), []).append((ns, sec[1]))
    kk = np.array(sorted(unf))
    ee = np.array([max(unf[k])[1] for k in kk])
    return kk, ee, unf


def cos_series(kk, ee, m=NCOS):
    A = np.cos(np.outer(kk / 2, np.arange(m)))
    c, *_ = np.linalg.lstsq(A, ee, rcond=None)
    return (lambda k: float(np.cos(float(k) / 2 * np.arange(m)) @ c)), float(np.max(np.abs(A @ c - ee)))


def ns20_spline(prefix, emax=None):
    """The clamped spline of predict_tables.py / factorization.py: band 1 at
    the six N_s = 20 momenta, E'(0) = E'(pi) = 0."""
    d20 = np.load(f"data/{prefix}_ns20.npz")
    g, ph = d20["gaps"], d20["phases"]
    b1 = np.array(sorted((kq, g[np.isclose(np.abs(ph), kq) & (g > 0.1)].min())
                         for kq in np.unique(np.round(np.abs(ph), 6))))
    b1 = b1[b1[:, 1] < 2 * b1[0, 1] - 1e-6]
    return CubicSpline(b1[:, 0], b1[:, 1], bc_type=((1, 0.0), (1, 0.0))), b1


def band1_series(prefix, vols=(14, 16, 18, 20), J=6):
    """round2_resonance.py 'dispersion B': E(k)^2 = sum_{j<=J} c_j cos(j k/2)
    through the band-1 levels of the larger volumes only.  Used where the
    folded branch still moves with the volume (the light-meson points)."""
    band = []
    for ns in vols:
        d = np.load(f"data/{prefix}_ns{ns}.npz")
        g, ph = d["gaps"], d["phases"]
        M = g[(np.abs(ph) < 1e-6) & (g > 0.1)].min()
        for kq in np.unique(np.round(np.abs(ph), 6)):
            m = np.isclose(np.abs(ph), kq, atol=1e-5) & (g > 0.1) & (g < 2 * M - 1e-6)
            if m.any():
                band.append((kq, g[m].min(), ns))
    band = np.array(band)
    A = np.cos(np.outer(band[:, 0], np.arange(J + 1)) / 2)
    cc, *_ = np.linalg.lstsq(A, band[:, 1] ** 2, rcond=None)
    res = float(np.abs(np.sqrt(A @ cc) - band[:, 1]).max())
    return (lambda k: float(np.sqrt(np.cos(float(k) * np.arange(J + 1) / 2) @ cc))), res, band


def reinvert(levels, E):
    new = []
    for ns, E2, p_old, n, d_old in levels:
        L = ns / 2
        p = brentq(lambda q: 2 * E(q) - E2, 1e-9, np.pi)
        new.append((ns, E2, p, n, float(fold((2 * np.pi * n - p * L) / 2))))
    return np.array(new)


def spline_vs_levels(E_spl, kk, ee):
    dev = [(float(k), float(E_spl(k)) - float(e)) for k, e in zip(kk, ee) if 0 < k <= np.pi + 1e-9]
    worst = max(dev, key=lambda x: abs(x[1]))
    low = max((abs(d) for k, d in dev if k < 1.1), default=0.0)
    return dict(max_abs=abs(worst[1]), k_at_max=worst[0], max_abs_k_lt_1p1=low, table=dev)


def ptan_fit(R, pmax, deg):
    m = R[:, 2] < pmax
    q, G = R[m, 2] ** 2, R[m, 2] * np.tan(R[m, 4])
    co = np.polyfit(q, G, deg)
    return dict(a=float(1 / co[-1]), rms=float(np.sqrt(np.mean((np.polyval(co, q) - G) ** 2))),
                n=int(m.sum()))


def cot_two_term(R, n):
    s = R[np.argsort(R[:, 2])][:n]
    X = np.vstack([s[:, 2], s[:, 2] ** 3]).T
    cf, *_ = np.linalg.lstsq(X, 1 / np.tan(s[:, 4]), rcond=None)
    return float(cf[0])


def cubic_crossing(Ex, dx):
    """4-point cubic in E through the levels nearest the sign change of dx."""
    o = np.argsort(Ex)
    Ex, dx = Ex[o], dx[o]
    i = int(np.where(dx > 0)[0].max())
    co = np.polyfit(Ex[i - 1:i + 3] - Ex[i], dx[i - 1:i + 3], 3)
    e0 = brentq(lambda e: np.polyval(co, e - Ex[i]), Ex[i], Ex[i + 1])
    return float(e0), float(2 * np.polyval(np.polyder(co), e0 - Ex[i]))


def stage_dispersion(res):
    out = {}
    # ------------------------------------------------ production
    k_ed = np.array([0.0, 1.2566, 1.5708, 2.0944, 2.5133, np.pi])
    e_ed = np.array([2.7451, 2.8188, 2.8560, 2.9275, 2.9886, 3.0778])
    E_old = CubicSpline(k_ed, e_ed, bc_type=((1, 0.0), (1, 0.0)))
    kk, ee, _ = unfolded_band("deep_levels")
    E, resid = cos_series(kk, ee)
    csv = np.load("data/phase_shifts_6vol.npz")["rows"]
    ref = reinvert(csv, E)
    r2 = np.load("data/round2_ere.npz")["prod_ref"]
    shift = ref[:, 4] - csv[:, 4]
    o = np.argsort(ref[:, 2])
    prod = dict(script="scripts/phase_shifts_v2.py (and scripts/rt_levels_luscher.py, "
                       "scripts/exact_me_prediction.py: same hard-coded knots)",
                cos_series_max_residual=resid,
                spline_minus_levels=spline_vs_levels(E_old, kk, ee),
                agrees_with_round2_ere_npz=float(np.abs(ref - r2).max()),
                delta_shift_per_level=[dict(ns=int(a[0]), E=float(a[1]), p_old=float(a[2]),
                                            p_new=float(b[2]), delta_old=float(a[4]),
                                            delta_new=float(b[4]), shift=float(b[4] - a[4]))
                                       for a, b in zip(csv[o], ref[o])],
                delta_shift_max_abs=float(np.abs(shift).max()),
                delta_shift_rms=float(np.sqrt(np.mean(shift ** 2))))
    for lab, R, Edisp in (("six_knot", csv, E_old), ("refined", ref, E)):
        e0, sl = cubic_crossing(R[:, 1], R[:, 4])
        prod[lab] = dict(
            a_ptan_cubic_p_lt_1p6=ptan_fit(R, 1.6, 3),
            a_ptan_all={f"pmax{pm}_deg{dg}": ptan_fit(R, pm, dg)["a"]
                        for pm in (0.8, 1.2, 1.6) for dg in (2, 3, 4)},
            a_ptan_linear_p_lt_0p8=ptan_fit(R, 0.8, 1)["a"],
            a_cot_two_term={n: cot_two_term(R, n) for n in (3, 4, 5)},
            E_zero=e0, slope_2ddelta_dE_at_zero=sl,
            p_zero=float(brentq(lambda q: 2 * float(Edisp(q)) - e0, 1e-9, np.pi)),
            ptan_cubic_p_lt_2p0_rms=ptan_fit(R, 2.0, 3)["rms"])
        log(f"prod [{lab}]: a(p tan, cubic, p<1.6) = {prod[lab]['a_ptan_cubic_p_lt_1p6']['a']:.4f} "
            f"(rms {prod[lab]['a_ptan_cubic_p_lt_1p6']['rms']:.1e}); deg 2-4 x windows "
            f"[{min(prod[lab]['a_ptan_all'].values()):.4f}, {max(prod[lab]['a_ptan_all'].values()):.4f}]; "
            f"cot two-term n=3,4,5 {np.round(list(prod[lab]['a_cot_two_term'].values()), 4)}; "
            f"E(delta=0) = {e0:.4f}, p = {prod[lab]['p_zero']:.4f}, 2 ddelta/dE = {sl:.2f}")
    log(f"prod: spline - levels max {prod['spline_minus_levels']['max_abs']:.2e} at k = "
        f"{prod['spline_minus_levels']['k_at_max']:.3f} ({prod['spline_minus_levels']['max_abs_k_lt_1p1']:.1e} "
        f"for k < 1.1); delta shift max {prod['delta_shift_max_abs']:.4f}, rms "
        f"{prod['delta_shift_rms']:.4f} rad; re-inversion agrees with round2_ere.npz to "
        f"{prod['agrees_with_round2_ere_npz']:.1e}")
    # rt_levels_luscher.py: same spline, real-time levels
    old = json.load(open("data/rt_levels_luscher.json"))
    new = json.load(open("data/round2_rtlevels.json"))
    rows = []
    for pt in old["points_p0"]:
        L = pt["ns"] / 2
        prt = brentq(lambda q: 2 * E(q) - pt["E2_rt"], 1e-9, np.pi)
        ped = brentq(lambda q: 2 * E(q) - pt["E2_ed"], 1e-9, np.pi)
        d_rt = float(fold((2 * np.pi * pt["n"] - prt * L) / 2))
        d_ed = float(fold((2 * np.pi * pt["n"] - ped * L) / 2))
        rows.append(dict(ns=pt["ns"], n=pt["n"], dE=pt["dE"], weight_rel=pt["weight_rel"],
                         ddelta_old=pt["ddelta"], ddelta_new=float(fold(d_rt - d_ed)),
                         delta_ed_old=pt["delta_ed"], delta_ed_new=d_ed,
                         point_shift=float(fold(d_ed - pt["delta_ed"]))))
    dn = np.array([r["ddelta_new"] for r in rows])
    do = np.array([r["ddelta_old"] for r in rows])
    worst = int(np.argmax(np.abs(dn)))
    out["rt_levels"] = dict(
        script="scripts/rt_levels_luscher.py",
        rms_old_json=old["rms_delta_diff_p0"], rms_old_recomputed=float(np.sqrt(np.mean(do ** 2))),
        rms_new=float(np.sqrt(np.mean(dn ** 2))), rms_round2_json=new["rms_delta_diff_p0"],
        rms_new_without_worst=float(np.sqrt(np.mean(np.delete(dn, worst) ** 2))),
        rms_old_without_worst=float(np.sqrt(np.mean(np.delete(do, worst) ** 2))),
        max_point_shift=float(max(abs(r["point_shift"]) for r in rows)), rows=rows,
        ere_a_in_old_json=old["ere_a"])
    log(f"rt levels: rms(delta_rt - delta_ed) six-knot {out['rt_levels']['rms_old_recomputed']:.2e} "
        f"(json {old['rms_delta_diff_p0']:.2e}), refined {out['rt_levels']['rms_new']:.2e} (round2 json "
        f"{new['rms_delta_diff_p0']:.2e}); without the worst level {out['rt_levels']['rms_old_without_worst']:.1e}"
        f" -> {out['rt_levels']['rms_new_without_worst']:.1e}; largest shift of an ED point "
        f"{out['rt_levels']['max_point_shift']:.4f} rad")
    out["production"] = prod

    # ------------------------------------------------ predict_tables.py
    pt = np.load("data/predict_tables.npz", allow_pickle=True)
    tabs = {}
    for tag in ("dhk", "cgkel", "cgkinA", "cgkinB"):
        prefix = f"deep_levels_{tag}"
        E1_old, b1 = ns20_spline(prefix)
        kk, ee, _ = unfolded_band(prefix)
        Et, resid = cos_series(kk, ee)
        pts = pt[f"{tag}_points"]
        lev = []
        for ns in sorted(set(pts[:, 0].astype(int))):
            sv = pts[pts[:, 0] == ns]
            sv = sv[np.argsort(sv[:, 1])]
            lev += [(ns, r[1], r[2], n, r[3]) for n, r in enumerate(sv)]
        old_pts = np.array(lev)
        chk = reinvert(old_pts, E1_old)          # must reproduce the stored points
        new_pts = reinvert(old_pts, Et)
        sh = fold(new_pts[:, 4] - old_pts[:, 4])
        i = int(np.argmax(np.abs(sh)))
        t = dict(n_points=len(old_pts), knots=len(b1), cos_series_max_residual=resid,
                 spline_minus_levels=spline_vs_levels(E1_old, kk, ee),
                 stored_points_reproduced_to=float(np.abs(fold(chk[:, 4] - old_pts[:, 4])).max()),
                 delta_shift_max_abs=float(np.abs(sh).max()),
                 delta_shift_rms=float(np.sqrt(np.mean(sh ** 2))),
                 worst=dict(ns=int(old_pts[i, 0]), E=float(old_pts[i, 1]), p_old=float(old_pts[i, 2]),
                            p_new=float(new_pts[i, 2]), shift=float(sh[i])),
                 n_shift_above_0p01=int((np.abs(sh) > 0.01).sum()),
                 M_spline=float(E1_old(0)), M_refined=Et(0.0))
        log(f"predict_tables {tag}: {len(old_pts)} points, spline - levels max "
            f"{t['spline_minus_levels']['max_abs']:.2e} at k = {t['spline_minus_levels']['k_at_max']:.3f}; "
            f"cos-series residual {resid:.1e}; delta shift max {t['delta_shift_max_abs']:.4f} "
            f"(ns={t['worst']['ns']}, E={t['worst']['E']:.4f}, p={t['worst']['p_old']:.3f}), rms "
            f"{t['delta_shift_rms']:.4f}; stored points reproduced to {t['stored_points_reproduced_to']:.1e}")
        if tag in ("cgkinA", "cgkinB"):
            Eb, resb, _ = band1_series(prefix)
            nb = reinvert(old_pts, Eb)
            shb = fold(nb[:, 4] - old_pts[:, 4])
            ib = int(np.argmax(np.abs(shb)))
            t["band1_series_ns_ge_14"] = dict(
                max_residual=resb, delta_shift_max_abs=float(np.abs(shb).max()),
                delta_shift_rms=float(np.sqrt(np.mean(shb ** 2))),
                worst=dict(ns=int(old_pts[ib, 0]), E=float(old_pts[ib, 1]),
                           p_old=float(old_pts[ib, 2]), shift=float(shb[ib])),
                max_diff_vs_cos12=float(np.abs(fold(nb[:, 4] - new_pts[:, 4])).max()))
            log(f"   {tag}: band-1 series (N_s >= 14, J = 6) residual {resb:.1e}; delta shift max "
                f"{np.abs(shb).max():.4f}, rms {np.sqrt(np.mean(shb ** 2)):.4f}; differs from the "
                f"12-term unfolded series by up to "
                f"{t['band1_series_ns_ge_14']['max_diff_vs_cos12']:.4f} rad")
        if tag == "cgkel":
            r2c = np.load("data/round2_ere.npz")["cgkel_ref"]
            t["agrees_with_round2_ere_npz"] = float(np.abs(new_pts - r2c).max())
            for lab, R in (("six_knot", old_pts), ("refined", new_pts)):
                du = np.where((R[:, 1] > 4.95) & (R[:, 4] > 0), R[:, 4] - np.pi, R[:, 4])
                e0, sl = cubic_crossing(R[:, 1], du + np.pi / 2)
                Ed = E1_old if lab == "six_knot" else Et
                lo = R[np.argsort(R[:, 2])][:7]
                lo8 = R[np.argsort(R[:, 2])][:8]
                fit = lambda S: 1 / np.polyfit(S[:, 2] ** 2, S[:, 2] * np.tan(S[:, 4]), 1)[-1]
                slopes = {}
                for w in ((4.78, 4.95), (5.00, 5.15)):
                    m = (R[:, 1] > w[0]) & (R[:, 1] < w[1])
                    slopes[f"{w[0]:.2f}-{w[1]:.2f}"] = dict(
                        n=int(m.sum()), two_ddelta_dE=float(2 * np.polyfit(R[m, 1], du[m], 1)[0]))
                t[lab] = dict(E_minus_pi_over_2=e0, slope_at_crossing=sl,
                              p_crossing=float(brentq(lambda q: 2 * float(Ed(q)) - e0, 1e-9, np.pi)),
                              a_two_term_7_lowest=float(fit(lo)), p_max_7=float(lo[-1, 2]),
                              a_two_term_8_lowest=float(fit(lo8)), p_8th=float(lo8[-1, 2]),
                              slopes=slopes)
                log(f"   cgkel [{lab}]: E(delta=-pi/2) = {e0:.4f} at p = {t[lab]['p_crossing']:.3f}; "
                    f"a(7 lowest, p<={lo[-1, 2]:.2f}) = {t[lab]['a_two_term_7_lowest']:.2f} "
                    f"(8: {t[lab]['a_two_term_8_lowest']:.2f}); 2 ddelta/dE {slopes}")
        tabs[tag] = t
    out["predict_tables"] = tabs

    # ------------------------------------------------ factorization.py
    c = np.load("data/factorization_cgkA.npz")
    Es, nss, nidx = c["E"], c["ns"].astype(int), c["nidx"].astype(int)
    L = nss // 2
    sel = nss >= 14
    E_A, b1 = ns20_spline("deep_levels_cgkinA")
    band = []
    for ns in (14, 16, 18, 20):
        d = np.load(f"data/deep_levels_cgkinA_ns{ns}.npz")
        g, ph = d["gaps"], d["phases"]
        for kq in np.unique(np.round(np.abs(ph), 6)):
            m = np.isclose(np.abs(ph), kq, atol=1e-5) & (g > 0.1) & (g < 1.5)
            if m.any():
                band.append((kq, g[m].min(), ns))
    band = np.array(band)
    Acs = np.cos(np.outer(band[:, 0], np.arange(7)) / 2)
    cc, *_ = np.linalg.lstsq(Acs, band[:, 1] ** 2, rcond=None)
    E_B = lambda k: float(np.sqrt(np.cos(float(k) * np.arange(7) / 2) @ cc))
    resB = float(np.abs(np.sqrt(Acs @ cc) - band[:, 1]).max())
    kkA, eeA, _ = unfolded_band("deep_levels_cgkinA")
    E_C, resC = cos_series(kkA, eeA)

    def conv(Ef):
        p = np.array([brentq(lambda q: 2 * float(Ef(q)) - e, 1e-9, np.pi) for e in Es])
        return p, fold((2 * np.pi * nidx - p * L) / 2)

    def f2_recipe(Ef, p, dl):
        """factorization.py: rho = L (dp/dE)/(2 pi) + (ddelta/dE)/pi with
        ddelta/dE from a cubic spline through the levels (N_s = 8 excluded)."""
        h = 1e-5
        dpdE = np.array([2 * h / (2 * float(Ef(q + h)) - 2 * float(Ef(q - h))) for q in p])
        order = np.argsort(Es)
        Eu, du = [], []
        for e, d_, n_ in zip(Es[order], dl[order], nss[order]):
            if n_ == 8:
                continue
            if Eu and abs(e - Eu[-1]) < 1e-6:
                du[-1] = 0.5 * (du[-1] + d_)
            else:
                Eu.append(e); du.append(d_)
        du = np.unwrap(np.array(du), period=np.pi)
        ds = CubicSpline(np.array(Eu), du)
        rho = L * dpdE / (2 * np.pi) + np.array([ds(e, 1) for e in Es]) / np.pi
        return c["res"] * rho / L, rho

    def scatter(F):
        o_ = np.argsort(Es[sel])
        x, y = Es[sel][o_], F[sel][o_]
        r = (y - np.polyval(np.polyfit(x, y, 4), x)) / y
        return float(np.sqrt(np.mean(r ** 2))), float(np.abs(r).max())

    def bw(dl):
        Mth = float(c["M"])
        o_ = np.argsort(Es[sel])
        Eo, dlo = Es[sel][o_], np.unwrap(dl[sel][o_], period=np.pi)
        f = lambda E_, a, b, er, g: a + b * (E_ - 2 * Mth) + np.pi / 2 + np.arctan(2 * (E_ - er) / g)
        pf, _ = curve_fit(f, Eo, dlo, p0=[0.0, 0.5, 2.128, 0.277])
        return dict(E_R=float(pf[2]), Gamma=float(pf[3]),
                    rms=float(np.sqrt(np.mean((dlo - f(Eo, *pf)) ** 2))))

    pA, dA = conv(E_A)
    fac = dict(script="scripts/factorization.py", knots=len(b1),
               cached_points_reproduced_to=float(np.abs(fold(dA - c["dl"])).max()),
               dispersion_B_max_residual=resB, cos12_max_residual=resC,
               spline_minus_levels=spline_vs_levels(E_A, band[:, 0], band[:, 1]))
    F2A, rhoA = f2_recipe(E_A, pA, dA)
    fac["cached_F2_reproduced_to"] = float(np.abs(F2A / c["F2"] - 1).max())
    r2j = json.load(open("data/round2_resonance.json"))
    for lab, Ef in (("B_round2_resonance", E_B), ("C_cos12_round2_ere", E_C)):
        p, dl = conv(Ef)
        F2, rho = f2_recipe(Ef, p, dl)
        sh = fold(dl - dA)
        ratio = F2 / c["F2"]
        small = ~sel
        fac[lab] = dict(
            delta_shift_range_ns_ge_14=[float(sh[sel].min()), float(sh[sel].max())],
            delta_shift_max_all=float(np.abs(sh).max()),
            F2_ratio_ns_ge_14=[float(ratio[sel].min()), float(ratio[sel].max())],
            F2_ratio_rms_dev=float(np.sqrt(np.mean((ratio[sel] - 1) ** 2))),
            marker_scatter_rms_max=scatter(F2), BW_linear=bw(dl),
            branch_spread_n0=float(np.ptp(F2[sel & (nidx == 0)]) / F2[sel & (nidx == 0)].mean()))
        log(f"factorization [{lab}]: delta shift ns>=14 {np.round(fac[lab]['delta_shift_range_ns_ge_14'], 4)}; "
            f"|F|^2 marker ratio {np.round(fac[lab]['F2_ratio_ns_ge_14'], 3)}; marker scatter rms/max "
            f"{np.round(fac[lab]['marker_scatter_rms_max'], 4)}; BW+linear {fac[lab]['BW_linear']}")
    # dispersion B with the slope of the K-matrix form of round2_resonance.py
    zr = np.load("data/round2_resonance.npz", allow_pickle=True)
    th, STH = zr["theta"], 4 * float(zr["M"]) ** 2

    def k2s_delta(q):
        s_ = (2 * E_B(q)) ** 2
        return np.arctan2(th[1] + (th[2] + th[3] * (s_ - STH)) * (th[0] - s_), q * (th[0] - s_)) % np.pi

    pB, dB = conv(E_B)
    h = 1e-5
    dpdE = np.array([2 * h / (2 * E_B(q + h) - 2 * E_B(q - h)) for q in pB])
    dddE = np.array([(k2s_delta(q + h) - k2s_delta(q - h)) / (2 * E_B(q + h) - 2 * E_B(q - h)) for q in pB])
    F2K = c["res"] * (L * dpdE / (2 * np.pi) + dddE / np.pi) / L
    ratioK = F2K / c["F2"]
    fac["B_with_Kmatrix_slope"] = dict(
        marker_scatter_rms_max=scatter(F2K),
        F2_ratio_ns_ge_14=[float(ratioK[sel].min()), float(ratioK[sel].max())],
        F2_ratio_rms_dev=float(np.sqrt(np.mean((ratioK[sel] - 1) ** 2))),
        small_volume_dev_from_quartic=None)
    # volumes N_x <= 6 against the smooth curve through N_x >= 7
    for lab, F in (("A_cached", c["F2"]), ("B_with_Kmatrix_slope", F2K)):
        o_ = np.argsort(Es[sel])
        co = np.polyfit(Es[sel][o_], F[sel][o_], 4)
        sm = (~sel) & (Es > Es[sel].min()) & (Es < Es[sel].max())
        dev = (F[sm] / np.polyval(co, Es[sm]) - 1)
        fac.setdefault("small_volumes", {})[lab] = dict(
            n=int(sm.sum()), ns=[int(x) for x in nss[sm]],
            dev=[float(x) for x in dev], max_abs=float(np.abs(dev).max()) if sm.any() else None)
    log(f"factorization [B + K-matrix slope]: marker scatter rms/max "
        f"{np.round(fac['B_with_Kmatrix_slope']['marker_scatter_rms_max'], 4)}; |F|^2 ratio to cached "
        f"{np.round(fac['B_with_Kmatrix_slope']['F2_ratio_ns_ge_14'], 3)}; N_x <= 6 deviation from the "
        f"N_x >= 7 quartic: {fac['small_volumes']}")
    fac["A_cached"] = dict(marker_scatter_rms_max=scatter(c["F2"]), BW_linear=bw(dA),
                           branch_spread_n0=float(c["branch_spread"]),
                           branch_spread_n0_recomputed=float(
                               np.ptp(c["F2"][sel & (nidx == 0)]) / c["F2"][sel & (nidx == 0)].mean()))
    fac["round2_json"] = dict(delta_shift_range=r2j["delta_shift_range"],
                              marker_scatter=r2j["marker_scatter"],
                              BWlin_A=r2j["BWlin_A_ns14"], BWlin_B=r2j["BWlin_B_ns14"])
    log(f"factorization [A cached]: marker scatter {np.round(fac['A_cached']['marker_scatter_rms_max'], 4)}; "
        f"BW+linear {fac['A_cached']['BW_linear']}; cached points reproduced to "
        f"{fac['cached_points_reproduced_to']:.1e}, cached F2 to {fac['cached_F2_reproduced_to']:.1e}; "
        f"dispersion B residual {resB:.1e}, cos12 residual {resC:.1e}")
    out["factorization"] = fac

    # ---- round2_collision.py / round2_resonance.py: pair-energy statistics of
    # our own CGK-A packets, computed there with the same clamped N_s = 20 spline
    sx = float(np.load("data/wpCGKA_params_k1.26_L3.npz")["sigma_x"])
    kg = 2 * np.pi * np.arange(20) / 20
    kg = (kg + np.pi) % (2 * np.pi) - np.pi
    P = r2j["summary"]
    ER, GAM = P["pole_re"]["primary"], P["Gamma_pole"]["primary"]
    coll = {}
    for name, K in (("resonant", 4 * np.pi * 3 / 30), ("control", 4 * np.pi * 2 / 30)):
        w = np.exp(-2 * sx ** 2 * ((kg - K + np.pi) % (2 * np.pi) - np.pi) ** 2)
        w /= w.sum()
        row = {}
        for lab, Ef in (("spline", E_A), ("band1_series", E_B)):
            e = np.array([float(Ef(abs(k))) for k in kg])
            pe = (e[:, None] + e[None, :]).ravel()
            pw = (w[:, None] * w[None, :]).ravel()
            mean = float(pw @ pe)
            row[lab] = dict(pair_energy_mean=mean,
                            pair_energy_rms=float(np.sqrt(pw @ (pe - mean) ** 2)),
                            frac_within_half_Gamma=float(pw[np.abs(pe - ER) < GAM / 2].sum()))
        coll[name] = row
        log(f"collision kinematics {name}: spline {row['spline']} | band-1 series {row['band1_series']}")
    out["collision_kinematics"] = coll
    res["dispersion"] = out


# ========================================================= stage threshold
def stage_threshold(res):
    out = {}
    pt = np.load("data/predict_tables.npz", allow_pickle=True)
    for tag in ("dhk", "cgkel", "cgkinA", "cgkinB"):
        d20 = np.load(f"data/deep_levels_{tag}_ns20.npz")
        g, ph = d20["gaps"], d20["phases"]
        ks = np.unique(np.round(np.abs(ph), 6))
        b1 = np.array(sorted((kk, g[np.isclose(np.abs(ph), kk) & (g > 0.1)].min()) for kk in ks))
        M = b1[0, 1]
        b1 = b1[b1[:, 1] < 2 * M - 1e-6]
        E1 = CubicSpline(b1[:, 0], b1[:, 1], bc_type=((1, 0.0), (1, 0.0)))
        b2 = []
        for kk, e1 in b1:
            m = np.isclose(np.abs(ph), kk) & (g > e1 + 1e-6) & (g < 2 * M - 1e-6)
            if m.any():
                b2.append((kk, g[m].min()))
        b2 = np.array(sorted(b2))
        E2 = CubicSpline(b2[:, 0], b2[:, 1], bc_type=((1, 0.0), (1, 0.0)))
        pg = np.linspace(0, np.pi, 400)
        ssum = E1(pg) + E2(pg)
        thr = float(ssum.min())
        # what the folded branch actually is at k = pi: the degenerate partner
        at_pi = np.sort(g[np.isclose(np.abs(ph), np.pi) & (g > 0.1)])
        kk_, ee_, _ = unfolded_band(f"deep_levels_{tag}")
        Et, _ = cos_series(kk_, ee_)
        pfine = np.linspace(0, np.pi, 4001)
        true = np.array([Et(p) + Et(2 * np.pi - p) for p in pfine])
        thr_true = float(true.min())
        # elastic levels the wrong threshold removes (P = 0, R = +1)
        lost = []
        e_top_old = min(thr, 2 * float(E1(np.pi)))
        e_top_new = min(thr_true, 2 * float(E1(np.pi)))
        for ns in VOLS:
            dd = np.load(f"data/deep_levels_{tag}_ns{ns}.npz")
            gg, pp = dd["gaps"], dd["phases"]
            rf = dd["refl"] * dd["refl"][0]
            p0 = (np.abs(np.angle(np.exp(1j * pp))) < 1e-4) & (rf > 0.99)
            lost += [(ns, float(e)) for e in gg[p0 & (gg >= e_top_old - 2e-3) & (gg < e_top_new - 2e-3)]]
        out[tag] = dict(
            stored_thr=float(pt[f"{tag}_thr"]), recomputed_thr=thr, p_at_min=float(pg[np.argmin(ssum)]),
            band2_knots=[[float(a), float(b)] for a, b in b2],
            band1_at_pi=float(b1[-1, 1]), levels_at_k_pi=[float(x) for x in at_pi[:4]],
            band2_knot_at_pi=float(b2[-1, 1]) if abs(b2[-1, 0] - np.pi) < 1e-6 else None,
            thr_M_plus_EMprime0=float(M + b2[0, 1]), thr_min_refined=thr_true,
            p_at_min_refined=float(pfine[np.argmin(true)]),
            two_E_pi=2 * float(E1(np.pi)), e_top_old=e_top_old, e_top_new=e_top_new,
            elastic_levels_dropped=lost)
        log(f"threshold {tag}: predict_tables {thr:.4f} at p = {pg[np.argmin(ssum)]:.3f} (stored "
            f"{float(pt[f'{tag}_thr']):.4f}); M + E_M'(0) = {M + b2[0, 1]:.4f}; refined min "
            f"{thr_true:.4f} at p = {pfine[np.argmin(true)]:.3f}; band-2 knots "
            f"{np.round(b2, 4).tolist()}; levels at k = pi {np.round(at_pi[:4], 4)}; "
            f"elastic levels dropped by the wrong cut: {len(lost)}")
    res["threshold"] = out


# ============================================================== stage kbar
def stage_kbar(res):
    kk, ee, _ = unfolded_band("deep_levels_cgkel")
    E, _ = cos_series(kk, ee)
    pt = np.load("data/predict_tables.npz", allow_pickle=True)["cgkel_points"]
    ref = np.load("data/round2_ere.npz")["cgkel_ref"]        # ns, E2, p, n, delta
    srt = pt[np.argsort(pt[:, 2])]
    p2E = lambda x: float(np.interp(x, srt[:, 2], srt[:, 1]))   # cgkel_phase_figure.py's map
    out = {}
    sig_k = 2 * np.pi / 30 / np.sqrt(2)
    for lab, K in (("K_equals_kbar_2pi_over_30", 6 * 2 * np.pi / 30),
                   ("K_equals_2kbar_2pi_over_30", 12 * 2 * np.pi / 30)):
        out[lab] = dict(K=float(K), E_refined=2 * E(K), E_figure_map=p2E(K),
                        dE_dK=float((2 * E(K + 1e-4) - 2 * E(K - 1e-4)) / 2e-4),
                        E_band_figure=[p2E(K - sig_k), p2E(K + sig_k)])
    for lab, R, col in (("stored_points", pt, 3), ("refined_points", ref, 4)):
        du = np.where((R[:, 1] > 4.95) & (R[:, col] > 0), R[:, col] - np.pi, R[:, col])
        sl = {}
        for w in ((4.78, 4.95), (5.00, 5.15)):
            m = (R[:, 1] > w[0]) & (R[:, 1] < w[1])
            sl[f"{w[0]:.2f}-{w[1]:.2f}"] = dict(n=int(m.sum()),
                                                two_ddelta_dE=float(2 * np.polyfit(R[m, 1], du[m], 1)[0]))
        out[lab] = sl
    r2 = json.load(open("data/round2_delays.json"))["B_elastic_kbar6"]
    out["round2_delays"] = dict(conventions=r2["conventions"], observed_crossing_time=r2["observed_crossing_time"],
                                crossing_p=r2["crossing_p"])
    # free crossing time for the two readings: launch separation 15 staggered sites
    for lab in ("K_equals_kbar_2pi_over_30", "K_equals_2kbar_2pi_over_30"):
        v_stag = 2 * out[lab]["dE_dK"] / 2          # dE1/dK per physical site = 2 staggered sites
        out[lab]["speed_staggered_sites"] = float(v_stag)
        out[lab]["free_crossing_time_sep15"] = float(15 / (2 * v_stag))
    log(f"kbar: K = kbar 2pi/30 = 1.2566 -> E = {out['K_equals_kbar_2pi_over_30']['E_refined']:.4f} "
        f"(figure map {out['K_equals_kbar_2pi_over_30']['E_figure_map']:.4f}), free crossing time "
        f"{out['K_equals_kbar_2pi_over_30']['free_crossing_time_sep15']:.1f}; K = 2 kbar 2pi/30 = 2.5133 "
        f"-> E = {out['K_equals_2kbar_2pi_over_30']['E_refined']:.4f}, crossing time "
        f"{out['K_equals_2kbar_2pi_over_30']['free_crossing_time_sep15']:.1f}; observed 36-37")
    log(f"kbar: slopes stored {out['stored_points']}, refined {out['refined_points']}")
    res["kbar"] = out


# ============================================================= stage wpkey
def stage_wpkey(res):
    out = {"files": {}}
    for fn in sorted(glob.glob("data/*.npz") + glob.glob("data/hw/*.npz")):
        try:
            z = np.load(fn, allow_pickle=True)
        except Exception:
            continue
        if "wp_fidelity_ns8" in z.files:
            out["files"][fn] = dict(wp_fidelity_ns8=float(z["wp_fidelity_ns8"]),
                                    k0=float(z["k0"]) if "k0" in z.files else None)
    for name, fn in (("rest", "data/wp10reg_params_k0.00_L3.npz"),
                     ("boosted", "data/wp10reg_params_k1.26_L3.npz")):
        z = np.load(fn, allow_pickle=True)
        vec = np.asarray(z["vec"])
        out[name] = dict(stored_F=float(z["F"]), l2_penalty=5e-6 * float(vec @ vec),
                         stored_F_plus_penalty=float(z["F"]) + 5e-6 * float(vec @ vec),
                         keys=list(z.files))
    r2 = json.load(open("data/round2_prep.json"))["packets"]
    for name in ("rest", "boosted"):
        out[name]["F_true_ns10_sv_round2"] = r2[name]["F_true_ns10_sv"]
        out[name]["F_gf_ns10_round2"] = r2[name]["cert_gf_round2"]["10"]["F"]
    for fn, v in out["files"].items():
        log(f"wpkey {fn}: wp_fidelity_ns8 = {v['wp_fidelity_ns8']:.6f} (k0 = {v['k0']})")
    log(f"wpkey: training files hold {out['rest']['stored_F']:.6f} / {out['boosted']['stored_F']:.6f} "
        f"(N_s = 10 objective incl. L2 penalty {out['rest']['l2_penalty']:.2e} / "
        f"{out['boosted']['l2_penalty']:.2e}); squared overlaps {out['rest']['F_gf_ns10_round2']:.6f} / "
        f"{out['boosted']['F_gf_ns10_round2']:.6f}")
    res["wpkey"] = out


STAGES = dict(gf=stage_gf, sv=stage_sv, dispersion=stage_dispersion,
              threshold=stage_threshold, kbar=stage_kbar, wpkey=stage_wpkey)

if __name__ == "__main__":
    want = sys.argv[1:] or ["gf", "dispersion", "threshold", "kbar", "wpkey"]
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for s in want:
        log(f"=== stage {s}")
        STAGES[s](res)
        json.dump(res, open(OUT, "w"), indent=1, default=float)
    log(f"wrote {OUT}")
