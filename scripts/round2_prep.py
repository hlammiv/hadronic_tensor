"""Round-2 review, state preparation and tables (items E1, E3, HF-1, HF-2,
HF-3, HF-5, HF-6, TF-1).  Recomputes every number drafted into
paper/round2_edits/prep.md.  Reads pre-existing data files, writes only
data/round2_prep.json.

  PYTHONPATH=. .venv/bin/python scripts/round2_prep.py [stage ...]

Stages (default: all): e0 optim deficit mps50 packets xi interp target_check reference doublet
  e0       exact ground-state energy vs N_s from data/deep_levels_ns*.npz
  optim    rerun stateprep.optimize_vacuum's loop at N_s = 6, per-start trace
  deficit  two-layer ansatz energy, exact E0 and fidelity at N_s = 6..20
           (gauge-fixed engine; statevector cross-check at 6, 8, 10)
  mps50    N_s = 50 vacuum-circuit energy by MPS at three truncation settings
  packets  true packet fidelities at N_s = 10 (statevector, training target),
           stored L2-penalized values, interpolator band fractions, and the
           gauge-fixed transfer certificate at N_s = 10, 12, 20 (both packets)
  xi       the production-point correlation length in data/coupling_scan.npz
  interp   bare-current single-meson fraction, squared-norm vs norm ratio
  target_check  statevector vs gauge-fixed packet target at N_s = 10
  reference     energy and link polarization of the ansatz reference state
  doublet       run-to-run scatter of the N_s = 20 band from the k = pi doublet
"""

import json
import os
import sys
import time

import numpy as np
import scipy.optimize
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from htensor import Z2Lattice, exact, stateprep, spectroscopy, block_engine, backends
from htensor import hamiltonian as ham
from htensor import gf_engine as gfe
from htensor.trotter import seam_sign

M0, G2, ETA = 0.7, 1.1, 1.3
OUT = "data/round2_prep.json"
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


_SV10 = {}


def sv_band10():
    """spectroscopy.meson_band at N_s = 10 exactly as in
    scripts/regularize_wp_params.py (about 5 min matrix-free); memoized."""
    if "band" not in _SV10:
        _SV10["band"] = spectroscopy.meson_band(Z2Lattice(10, pbc=True), M0, G2, ETA,
                                                n_states=14, matrix_free=True)
    return _SV10["band"]


def orthonormalize_multiplets(band):
    """gf_engine.gf_band returns the exactly degenerate k = pi doublet from
    eigsh WITHOUT orthonormalizing it when the sector is solved iteratively
    (sector dim > 400, i.e. N_s >= 14): the two members overlap by a few
    per cent and the overlap changes from run to run, so sum_s |s><s| is not
    a projector and every band weight / target built from it moves in the
    fourth digit.  QR inside each multiplet restores the projector.
    Returns the largest off-diagonal Gram element found."""
    worst = 0.0
    for i, mult in enumerate(band["multiplets"]):
        S = np.array(mult)
        g = np.abs(S.conj() @ S.T - np.eye(len(S))).max()
        worst = max(worst, float(g))
        if len(mult) > 1:
            q, _ = np.linalg.qr(S.T)
            band["multiplets"][i] = [np.ascontiguousarray(q[:, j]) for j in range(q.shape[1])]
            band["states"][i] = band["multiplets"][i][0]
    return worst


def load_out():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save_out(res):
    json.dump(res, open(OUT, "w"), indent=1, default=float)


# ---------------------------------------------------------------- e0
def stage_e0(res):
    rows = {}
    for ns in (8, 10, 12, 14, 16, 18, 20):
        z = np.load(f"data/deep_levels_ns{ns}.npz")
        assert np.allclose([z["m0"], z["g2"], z["eta"]], [M0, G2, ETA])
        rows[ns] = float(z["energies"][0])
        log(f"ns={ns}: E0 = {rows[ns]:.14f}  E0/ns = {rows[ns] / ns:.14f}")
    dens = {ns: e / ns for ns, e in rows.items()}
    d10 = [dens[ns] for ns in rows if ns >= 10]
    spread = max(d10) - min(d10)
    density = dens[20]
    log(f"density spread ns>=10: {spread:.2e}; ns=8 minus ns=20: {dens[8] - dens[20]:.3e}")
    log(f"50 x density(ns=20) = {50 * density:.13f}")
    res["e0"] = dict(E0=rows, density=dens, spread_ns_ge_10=spread,
                     density_ns8_minus_ns20=dens[8] - dens[20],
                     density_used=density, E0_50_extrap=50 * density)


# -------------------------------------------------------------- optim
def stage_optim(res):
    """stateprep.optimize_vacuum's loop verbatim (restarts=2, seed=7,
    n_layers=2), keeping every start instead of only the best."""
    lat = Z2Lattice(6, pbc=True)
    H = exact.to_sparse(ham.build_hamiltonian(lat, M0, G2, ETA))
    rng = np.random.default_rng(7)

    def cost(th):
        psi = stateprep.ansatz_state(lat, th)
        return float(np.real(np.vdot(psi, H @ psi)))

    starts = [0.15 * rng.standard_normal(8) for _ in range(2)]
    energies, vecs = exact.lowest_physical_states(lat, M0, G2, ETA, k=1)
    e_ref = cost(np.zeros(8))
    trace = []
    for i, s in enumerate(starts):
        r = scipy.optimize.minimize(cost, s, method="BFGS",
                                    options={"gtol": 1e-8, "maxiter": 500})
        psi = stateprep.ansatz_state(lat, r.x)
        F = float(abs(np.vdot(vecs[:, 0], psi)) ** 2)
        trace.append(dict(start=list(s), x=list(r.x), energy=float(r.fun), nit=int(r.nit),
                          nfev=int(r.nfev), success=bool(r.success), message=str(r.message),
                          grad_inf=float(np.abs(r.jac).max()), fidelity=F,
                          cost_at_start=cost(s)))
        log(f"start {i}: |s|max {np.abs(s).max():.3f} E(start) {cost(s):.8f} -> E {r.fun:.10f} "
            f"nit {r.nit} success {r.success} ({r.message}) |g|inf {np.abs(r.jac).max():.1e} F {F:.7f}")
        log(f"         x = {np.round(r.x, 6)}")
    best = min(trace, key=lambda d: d["energy"])
    z = np.load("data/vac_prod.npz", allow_pickle=True)
    dth = float(np.abs(np.asarray(best["x"]) - z["thetas"]).max())
    log(f"exact E0(6) = {energies[0]:.10f}; reference-state energy {e_ref:.8f}")
    log(f"best vs data/vac_prod.npz: max |dtheta| = {dth:.2e}, "
        f"stored energy {float(z['energy']):.10f} fidelity {float(z['fidelity']):.8f}")
    res["optim"] = dict(trace=trace, exact_E0=float(energies[0]), reference_energy=e_ref,
                        max_dtheta_vs_vac_prod=dth, stored_thetas=list(map(float, z["thetas"])),
                        stored_energy=float(z["energy"]), stored_fidelity=float(z["fidelity"]),
                        stored_restarts=int(z["restarts"]), stored_seed=int(z["seed"]),
                        energy_spread_between_starts=abs(trace[0]["energy"] - trace[1]["energy"]))


# ------------------------------------------------------------- deficit
def stage_deficit(res, ns_list=(6, 8, 10, 12, 14, 16, 18, 20)):
    th = np.load("data/vac_prod.npz", allow_pickle=True)["thetas"]
    rows = {}
    for ns in ns_list:
        t = time.time()
        lat = Z2Lattice(ns, pbc=True)
        sp_ = gfe.GFSpace(lat)
        H = gfe.GFHamiltonian(sp_, M0, G2, ETA)
        vac = gfe.gf_vacuum_state(sp_, th, "+")
        e, sig = H.energy_stats(vac)
        w, v = spla.eigsh(H.linear_operator(), k=1, which="SA", tol=1e-13,
                          v0=sp_.product_state("+").astype(complex))
        e0 = float(w[0])
        F = float(abs(np.vdot(v[:, 0], vac)) ** 2)
        row = dict(ns=ns, dim=int(sp_.dim), seam_sign=int(seam_sign(lat)), E_ansatz=e,
                   sigma_E=sig, E0=e0, deficit=e - e0, deficit_per_site=(e - e0) / ns,
                   fidelity=F, infidelity_per_site=(1 - F) / ns, norm=float(np.vdot(vac, vac).real))
        fn = f"data/deep_levels_ns{ns}.npz"
        if os.path.exists(fn):
            row["E0_deep_levels"] = float(np.load(fn)["energies"][0])
            row["E0_gf_minus_deep"] = e0 - row["E0_deep_levels"]
        if ns <= 10:      # full statevector cross-check (stateprep.py + exact.py)
            Hs = ham.build_hamiltonian(lat, M0, G2, ETA)
            psi = stateprep.ansatz_state(lat, th)
            e_sv = float(np.real(np.vdot(psi, exact.apply_pauli_sum(Hs, psi))))
            en, vv = exact.lowest_physical_states(lat, M0, G2, ETA, k=1,
                                                  matrix_free=(ns >= 10))
            row.update(E_ansatz_sv=e_sv, E0_sv=float(en[0]),
                       fidelity_sv=float(abs(np.vdot(vv[:, 0], psi)) ** 2))
        rows[ns] = row
        log(f"ns={ns} (seam {row['seam_sign']:+d}, dim {sp_.dim}): <H> {e:.10f} E0 {e0:.10f} "
            f"deficit/site {row['deficit_per_site']:.6e} F {F:.7f} (1-F)/ns {row['infidelity_per_site']:.3e}"
            + (f" | sv: <H> {row['E_ansatz_sv']:.10f} E0 {row['E0_sv']:.10f} F {row['fidelity_sv']:.7f}"
               if ns <= 10 else "") + f"  [{time.time() - t:.1f}s]")
    res["deficit"] = rows
    if "e0" in res:
        dens = res["e0"]["density_used"]
        d = {ns: rows[ns]["deficit_per_site"] for ns in rows}
        hw = -52.22543793403846      # htq_hw/cards/prod_vac_ns50/grids_provenance.json H_prep
        pred = {ns: 50 * (dens + d[ns]) for ns in d}
        res["predict50"] = dict(recorded_H50=hw, density=dens, E0_50_extrap=50 * dens,
                                abs_gap=hw - 50 * dens, rel_gap=(hw - 50 * dens) / abs(50 * dens),
                                deficit_per_site_50=(hw - 50 * dens) / 50,
                                predicted_from={ns: pred[ns] for ns in pred},
                                pred_minus_recorded={ns: pred[ns] - hw for ns in pred})
        log(f"N_s=50: recorded <H> {hw:.8f}; 50 x density {50 * dens:.8f}; gap {hw - 50 * dens:.6e} "
            f"(relative {(hw - 50 * dens) / abs(50 * dens):.3e}); implied deficit/site {(hw - 50 * dens) / 50:.6e}")
        for ns in pred:
            log(f"   prediction from ns={ns} deficit: {pred[ns]:.8f} (minus recorded {pred[ns] - hw:+.2e})")


# -------------------------------------------------------------- mps50
def stage_mps50(res):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    th = np.load("data/vac_prod.npz", allow_pickle=True)["thetas"]
    lat = Z2Lattice(50, pbc=True)
    n = lat.n_qubits
    prep = stateprep.vacuum_ansatz(lat, th)
    perm = backends._chain_perm(backends.ring_chain_order(lat))
    tqc = transpile(backends.permute_circuit(prep, perm, n),
                    basis_gates=backends._AER_BASIS, optimization_level=1)
    H50 = backends.permute_pauli(ham.build_hamiltonian(lat, M0, G2, ETA), perm, n)
    rows = []
    for cap, trunc in ((64, 1e-8), (512, 1e-10), (1024, 1e-14)):
        t = time.time()
        sim = AerSimulator(method="matrix_product_state",
                           matrix_product_state_truncation_threshold=trunc,
                           matrix_product_state_max_bond_dimension=cap,
                           max_parallel_threads=4)
        qc = tqc.copy()
        qc.save_expectation_value(H50, list(range(n)), label="H")
        e = float(np.real(sim.run(qc).result().data()["H"]))
        rows.append(dict(cap=cap, trunc=trunc, H=e, seconds=time.time() - t))
        log(f"ns=50 MPS cap {cap} trunc {trunc:g}: <H> = {e:.10f}  [{time.time() - t:.1f}s]")
    res["mps50"] = dict(rows=rows, spread=max(r["H"] for r in rows) - min(r["H"] for r in rows))


# ------------------------------------------------------------ packets
def stage_packets(res):
    import train_packets as tp      # scripts/train_packets.py (read-only use)

    out = {}
    th = np.load("data/vac_prod.npz", allow_pickle=True)["thetas"]
    files = {"rest": "data/wp10reg_params_k0.00_L3.npz",
             "boosted": "data/wp10reg_params_k1.26_L3.npz"}
    # (a) training-volume statevector fidelity, exactly the target of
    # scripts/regularize_wp_params.py (N_s = 10, x0 = 2, center = 4)
    lat10 = Z2Lattice(10, pbc=True)
    band10 = sv_band10()
    vac10 = stateprep.ansatz_state(lat10, th)
    log(f"ns=10 sv band k = {np.round(band10['k'], 4)}")
    for name, fn in files.items():
        z = np.load(fn, allow_pickle=True)
        vec, offsets, L = np.asarray(z["vec"]), [int(o) for o in z["offsets"]], int(z["L"])
        k0, sig = float(z["k0"]), float(z["sigma"])
        mix = spectroscopy.optimize_interpolator(lat10, band10, k0=k0, sigma_x=sig, x0=2)
        target, frac_amp = spectroscopy.meson_wavepacket(lat10, band10, k0=k0, sigma_x=sig,
                                                         x0=2, mix=mix["mix"])
        eng = block_engine.BlockEngine(lat10, 4, L, offsets=offsets)
        psi = eng.state(vac10, vec)
        F = float(abs(np.vdot(target, psi)) ** 2)
        pen = 5e-6 * float(vec @ vec)
        out[name] = dict(file=fn, L=L, n_params=len(vec), offsets=offsets, k0=k0, sigma_x=sig,
                         F_stored=float(z["F"]), l2_penalty_5e6=pen,
                         F_stored_plus_penalty=float(z["F"]) + pen, F_true_ns10_sv=F,
                         f1M_optimized_ns10=mix["band_fraction"],
                         norm_ratio_ns10=frac_amp, norm_ratio_sq_ns10=frac_amp ** 2,
                         has_cert_key="cert" in z.files,
                         stored_cert=json.loads(str(z["cert"])) if "cert" in z.files else None)
        log(f"{name}: L={L}, {len(vec)} params; stored F {float(z['F']):.6f} = true F {F:.6f} "
            f"- l2|theta|^2 {pen:.6f} (sum {float(z['F']) + pen:.6f}); "
            f"f_1M optimized interpolator (ns=10) {mix['band_fraction']:.6f}; cert key: {'cert' in z.files}")
    # bare packet-smeared bond current band fraction at ns=10 (paper: 0.67)
    for name, k0 in (("rest", 0.0), ("boosted", 2 * np.pi / 5)):
        _, fa = spectroscopy.meson_wavepacket(lat10, band10, k0=k0, sigma_x=0.75, x0=2)
        out[name]["f1M_bare_current_ns10"] = fa ** 2
        log(f"{name}: bare even-bond current f_1M (ns=10) = {fa ** 2:.4f}")
    # same quantities at N_s = 8 (the volume the manuscript names)
    lat8 = Z2Lattice(8, pbc=True)
    band8 = spectroscopy.meson_band(lat8, M0, G2, ETA)
    for name, k0 in (("rest", 0.0), ("boosted", 2 * np.pi / 5)):
        mix8 = spectroscopy.optimize_interpolator(lat8, band8, k0=k0, sigma_x=0.75, x0=2)
        _, fa8 = spectroscopy.meson_wavepacket(lat8, band8, k0=k0, sigma_x=0.75, x0=2)
        out[name]["f1M_optimized_ns8"] = mix8["band_fraction"]
        out[name]["f1M_bare_current_ns8"] = fa8 ** 2
        log(f"{name}: ns=8 f_1M optimized {mix8['band_fraction']:.6f}, bare {fa8 ** 2:.4f} "
            f"(ns=8 grid k = {np.round(band8['k'], 4)})")

    # (b) gauge-fixed transfer certificate, both packets, N_s = 10, 12, 20,
    # raw target (the production-block target), scripts/train_packets.py:certify
    a = tp.parse(["verify", "--target", "raw", "--cache-dir", os.environ["HT_CACHE"]])
    a.cert_engine = "gf"
    bc = tp.BandCache(a)
    vacd = tp.load_vac(a)
    gram = {}
    for ns in (10, 12, 20):
        gram[ns] = orthonormalize_multiplets(bc.band(ns))
        log(f"ns={ns}: largest multiplet Gram off-diagonal before QR = {gram[ns]:.3e}")
    out["multiplet_gram_offdiag_before_qr"] = gram
    for name, fn in files.items():
        z = np.load(fn, allow_pickle=True)
        vec, offsets, L = np.asarray(z["vec"]), [int(o) for o in z["offsets"]], int(z["L"])
        certs = {}
        for ns in (10, 12, 20):
            c = tp.certify(a, ns, vec, offsets, L, float(z["k0"]), float(z["sigma"]),
                           float(z["F"]), "raw", bc, vacd)
            # f_1M in the paper's definition (squared-norm ratio) of the
            # optimized interpolator at this volume
            sp_, band = bc.space(ns), bc.band(ns)
            x0, _ = tp.geometry(ns)
            mix = gfe.gf_optimize_interpolator(sp_, band, k0=float(z["k0"]),
                                               sigma_x=float(z["sigma"]), x0=x0)
            c["f1M_optimized"] = mix["band_fraction"]
            c["band_fraction_sq"] = c["band_fraction"] ** 2
            c["p_k"] = {k: float(v) for k, v in c["p_k"].items()}
            c["gates"] = {k: bool(v) for k, v in c["gates"].items()}
            certs[ns] = c
            log(f"   {name} ns={ns}: F {c['F']:.6f}, p_band {c['p_band']:.6f}, norm ratio "
                f"{c['band_fraction']:.6f} (squared {c['band_fraction_sq']:.6f}), "
                f"f_1M eigenvalue {c['f1M_optimized']:.6f}, dE {c['dE']:.4f}")
        out[name]["cert_gf_round2"] = certs
    res["packets"] = out


# ------------------------------------------------------------- interp
def stage_interp(res):
    """Single-meson fraction of the BARE packet-smeared even-bond current in
    both conventions: the squared-norm ratio of the manuscript's
    Eq. (single-meson-fraction) and the norm (amplitude) ratio returned by
    spectroscopy.meson_wavepacket / gf_packet_target."""
    out = {}
    for ns in (8, 10, 12, 20):
        sp_ = gfe.GFSpace(Z2Lattice(ns, pbc=True))
        band = gfe.gf_band(sp_, M0, G2, ETA)
        orthonormalize_multiplets(band)
        x0 = sp_.nx // 2
        for name, k0 in (("rest", 0.0), ("boosted", 2 * np.pi / 5)):
            row = {}
            for label, mix in (("cur_even", {("cur", 0): 1.0}),
                               ("cur_odd", {("cur", 1): 1.0}),
                               ("cur_all", {("cur", 0): 1.0, ("cur", 1): 1.0})):
                _, amp = gfe.gf_packet_target(sp_, band, k0, 0.75, x0, mix)
                row[label] = dict(norm_ratio=amp, f1M=amp ** 2)
            opt = gfe.gf_optimize_interpolator(sp_, band, k0=k0, sigma_x=0.75, x0=x0)
            row["optimized_f1M"] = opt["band_fraction"]
            out[f"{name}_ns{ns}"] = row
            log(f"ns={ns} {name}: bare even-bond current norm ratio {row['cur_even']['norm_ratio']:.4f} "
                f"-> f_1M {row['cur_even']['f1M']:.4f}; odd {row['cur_odd']['f1M']:.4f}; "
                f"all bonds {row['cur_all']['f1M']:.4f}; optimized f_1M {row['optimized_f1M']:.6f}")
    res["interp"] = out


# -------------------------------------------------------- target_check
def stage_target_check(res):
    """Why the N_s = 10 fidelity differs in the fifth digit between the
    statevector training target (spectroscopy.py) and the gauge-fixed
    certificate target (gf_engine.py): compare the two band projectors and
    the two targets directly."""
    lat = Z2Lattice(10, pbc=True)
    band_sv = sv_band10()
    sp_ = gfe.GFSpace(lat)
    band_gf = gfe.gf_band(sp_, M0, G2, ETA)
    S = np.array(band_sv["states"])
    out = dict(vacuum_overlap=float(abs(np.vdot(band_sv["vacuum"],
                                                gfe.embed_vector(sp_, band_gf["vacuum"]))) ** 2),
               sv_gram_offdiag=float(np.abs(S.conj() @ S.T - np.eye(len(S))).max()),
               sv_band_gaps=list(map(float, band_sv["energy"])),
               gf_band_gaps=list(map(float, band_gf["energy"])))
    w = []
    for k, s in zip(band_gf["k"], band_gf["states"]):
        full = gfe.embed_vector(sp_, s)
        w.append(float(np.sum(np.abs(S.conj() @ full) ** 2)))
    out["gf_state_weight_in_sv_band"] = dict(zip([f"{k:+.4f}" for k in band_gf["k"]], w))
    log(f"vacuum overlap {out['vacuum_overlap']:.12f}; sv band Gram off-diagonal {out['sv_gram_offdiag']:.2e}")
    log(f"weight of each gf band state inside the sv band span: {np.round(w, 8)}")
    for name, k0 in (("rest", 0.0), ("boosted", 2 * np.pi / 5)):
        mix = spectroscopy.optimize_interpolator(lat, band_sv, k0=k0, sigma_x=0.75, x0=2)
        t_sv, _ = spectroscopy.meson_wavepacket(lat, band_sv, k0=k0, sigma_x=0.75, x0=2, mix=mix["mix"])
        mixg = gfe.gf_optimize_interpolator(sp_, band_gf, k0=k0, sigma_x=0.75, x0=2)
        t_gf, _ = gfe.gf_packet_target(sp_, band_gf, k0, 0.75, 2, mixg["mix"])
        ov = float(abs(np.vdot(t_sv, gfe.embed_vector(sp_, t_gf))) ** 2)
        out[name] = dict(target_overlap=ov, f1M_sv=mix["band_fraction"], f1M_gf=mixg["band_fraction"])
        log(f"{name}: |<t_sv|t_gf>|^2 = {ov:.8f}; f_1M sv {mix['band_fraction']:.6f} gf {mixg['band_fraction']:.6f}")
    res["target_check"] = out


# ----------------------------------------------------------- reference
def stage_reference(res):
    """The ansatz reference state (trotter.strong_coupling_vacuum_circuit,
    link_ref "+"): its energy, Gauss law, and the link polarization of the
    prepared and exact vacua at N_s = 6."""
    from htensor.pauli import pauli_term
    lat = Z2Lattice(6, pbc=True)
    th = np.load("data/vac_prod.npz", allow_pickle=True)["thetas"]
    H = ham.build_hamiltonian(lat, M0, G2, ETA)

    def ev(op, psi):
        return float(np.real(np.vdot(psi, exact.apply_pauli_sum(op, psi))))

    out = {}
    for ref in "+-":
        psi = stateprep.ansatz_state(lat, np.zeros(8), link_ref=ref)
        out[f"ref{ref}"] = dict(energy=ev(H, psi), energy_per_site=ev(H, psi) / lat.ns,
                                electric=ev(ham.gauge_term(lat, G2), psi),
                                mass=ev(ham.mass_term(lat, M0), psi),
                                gauss=[ev(ham.gauss_operator(lat, n), psi) for n in range(lat.ns)])
        log(f"reference links |{ref}>: <H> = {out[f'ref{ref}']['energy']:.6f} "
            f"(electric {out[f'ref{ref}']['electric']:+.4f}, mass {out[f'ref{ref}']['mass']:+.4f}); "
            f"G_n = {np.round(out[f'ref{ref}']['gauss'], 6)}")
    en, v = exact.lowest_physical_states(lat, M0, G2, ETA, k=1)
    for name, s_ in (("ansatz", stateprep.ansatz_state(lat, th)), ("exact", v[:, 0])):
        sx = [ev(pauli_term(lat.n_qubits, {q: "X"}, 1.0), s_) for q in lat.link_qubits]
        zz = [ev(pauli_term(lat.n_qubits, {lat.site_qubit(n): "Z"}, 1.0), s_) for n in range(lat.ns)]
        out[name] = dict(sigma_x_links=sx, Z_sites=zz)
        log(f"{name}: <sigma^x> on links {np.round(sx, 5)}; <Z_n> {np.round(zz, 5)}")
    out["thetas"] = list(map(float, th))
    out["thetas_over_pi"] = list(map(float, th / np.pi))
    log(f"thetas {np.round(th, 4)} = pi x {np.round(th / np.pi, 4)}")
    res["reference"] = out


# -------------------------------------------------------------- doublet
def stage_doublet(res, repeats=3):
    """Run-to-run scatter of gf_engine.gf_band at N_s = 20: the k = pi
    doublet comes back from eigsh non-orthonormal, so the optimized
    interpolator's f_1M (and every band weight) changes between calls
    unless the multiplet is orthonormalized.  Not deterministic by nature:
    the recorded numbers are those of the run that wrote the JSON."""
    sp_ = gfe.GFSpace(Z2Lattice(20, pbc=True))
    rows = []
    for i in range(repeats):
        band = gfe.gf_band(sp_, M0, G2, ETA)
        raw = gfe.gf_optimize_interpolator(sp_, band, k0=2 * np.pi / 5, sigma_x=0.75, x0=5)
        gram = orthonormalize_multiplets(band)
        fix = gfe.gf_optimize_interpolator(sp_, band, k0=2 * np.pi / 5, sigma_x=0.75, x0=5)
        rows.append(dict(gram_offdiag=gram, f1M_as_returned=raw["band_fraction"],
                         f1M_orthonormalized=fix["band_fraction"]))
        log(f"gf_band call {i}: doublet Gram off-diagonal {gram:.3e}; boosted f_1M as returned "
            f"{raw['band_fraction']:.6f}, after QR {fix['band_fraction']:.6f}")
    res["doublet"] = rows


# ------------------------------------------------------------------ xi
def stage_xi(res):
    z = np.load("data/coupling_scan.npz", allow_pickle=True)
    i = np.flatnonzero(np.isclose(z["m0"], M0) & np.isclose(z["g2"], G2) & np.isclose(z["eta"], ETA))
    assert len(i) == 1
    i = int(i[0])
    Cr = z["Cr"][i]
    a = np.abs(Cr)
    nx = int(z["ns"][i]) // 2
    rates = [float(-np.log(a[r + 1] / a[r])) for r in range(1, nx // 2)]
    res["xi"] = dict(ns=int(z["ns"][i]), xi_spatial_sites=float(z["xi"][i]),
                     xi_staggered_sites=2 * float(z["xi"][i]), fit_ok=bool(z["xi_fit_ok"][i]),
                     Cr=list(map(float, Cr)), n_fit_points=nx // 2, local_decay_rates=rates,
                     M=float(z["M"][i]), inv_M=1 / float(z["M"][i]))
    log(f"xi = {float(z['xi'][i]):.6f} spatial sites (= {2 * float(z['xi'][i]):.4f} staggered sites) "
        f"at ns = {int(z['ns'][i])}, {nx // 2} fit points r = 1..{nx // 2}; C(r) = {Cr[:nx // 2 + 1]}; "
        f"local decay rates {np.round(rates, 3)}; 1/M = {1 / float(z['M'][i]):.4f}")


STAGES = dict(e0=stage_e0, optim=stage_optim, deficit=stage_deficit, mps50=stage_mps50,
              packets=stage_packets, xi=stage_xi,
              interp=stage_interp, target_check=stage_target_check,
              reference=stage_reference, doublet=stage_doublet)

if __name__ == "__main__":
    import tempfile
    os.environ.setdefault("HT_CACHE", os.path.join(tempfile.gettempdir(), "round2_prep_bandcache"))
    res = load_out()
    for s in (sys.argv[1:] or list(STAGES)):
        log(f"=== stage {s}")
        STAGES[s](res)
        save_out(res)
    log("done")
