"""Round 3, TF-8: what the Trotter estimate and the continuity residual measure.

The paper compares the integrated-continuity residual of the N_s = 50
wavepacket correlators (3.2% rest, 2.6% boosted, max norm) with a
"Richardson-extrapolated" Trotter estimate (1.8% rms).  This script

 (A) reproduces both numbers from the stored N_s = 50 grids and shows what
     the existing finer-step runs (data/sysscan_warddt_*.npz) say about the
     step dependence of the continuity residual;
 (B) repeats the whole exercise where the exact evolution is available
     (N_s = 10 statevector, production packets, production Trotter circuit),
     with dt = 0.5, 0.25, 0.125, 0.0625, to measure (i) how well the
     two-point dt^2 extrapolation predicts the true Trotter error of the
     connected correlator and (ii) how the continuity residual splits into
     quadrature error (exact evolution, sampled on the output grid) and
     Trotter error;
 (C) optionally (argv "ns12") the same at N_s = 12 with dt = 1/32 as the
     reference, as a volume check.

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_trotter_budget.py [ns12]
  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_trotter_budget.py j1
      (D) the same continuity test for the J^1-insertion grids; appends to the
      output file

Output: data/round3_trotter_budget.json
"""

import json
import sys
import time

import numpy as np
from scipy.integrate import cumulative_simpson, cumulative_trapezoid
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from htensor import Z2Lattice, stateprep, wavepacket, trotter
from htensor import currents as cur
from htensor import hamiltonian as ham
from htensor import exact

M0, G2, ETA = 0.7, 1.1, 1.3
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)


# ------------------------------------------------------------------ helpers
def continuity(c00, c10, dt):
    """Integral-form residual of htensor.tensor.continuity_residual_xt."""
    div = c10 - np.roll(c10, 1, axis=1)
    lhs = c00[1:] - c00[:1]
    out = {}
    for name, rule in (("simpson", cumulative_simpson),
                       ("trapezoid", cumulative_trapezoid)):
        rhs = -rule(div, dx=dt, axis=0, initial=0.0)[1:]
        m = np.abs(lhs).max()
        out[name + "_max"] = float(np.abs(lhs - rhs).max() / m)
        out[name + "_rms"] = float(np.sqrt(np.mean(np.abs(lhs - rhs) ** 2)) / m)
    return out


def dev(G, Gref, scale):
    d = G - Gref
    return {"rms": float(np.sqrt(np.mean(np.abs(d) ** 2)) / scale),
            "max": float(np.abs(d).max() / scale)}


# ------------------------------------------------------- (A) stored N_s = 50
def part_A():
    out = {}
    for k in ("0.00", "1.26"):
        d = np.load(f"data/w_meson_ns50_k{k}_v3.npz")
        ns = int(d["ns"])
        c = d["corr_wp"]
        out[f"prod_k{k}_dt0.5_samp0.5_t8"] = continuity(c[:, :ns], c[:, ns:], 0.5)
        out[f"prod_k{k}_dt0.5_samp0.5_t6"] = continuity(c[:13, :ns], c[:13, ns:], 0.5)
    for tag in ("dt025", "dt025_tr10", "samp025"):
        d = np.load(f"data/sysscan_warddt_{tag}.npz")
        c, t = d["corr"], d["times"]
        out[f"warddt_k1.26_{tag}"] = continuity(c[:, :50], c[:, 50:], float(t[1] - t[0]))
    d = np.load("data/sysscan_warddt_samp025.npz")
    c = d["corr"][::2]
    out["warddt_k1.26_samp025_subsampled0.5"] = continuity(c[:, :50], c[:, 50:], 0.5)

    # correlator-level step dependence, N_s = 50
    def conn(corr, one, ins):
        return corr - one * complex(ins)

    a = np.load("data/sysscan_chiscanB_anchor.npz")
    b = np.load("data/sysscan_chiscanA_dt025_rest.npz")
    Ga, Gb = conn(a["corr"], a["one_pt"], a["insert_1pt"]), conn(b["corr"], b["one_pt"], b["insert_1pt"])
    s = np.abs(Ga).max()
    out["rest_J0_pair_0.5_0.25"] = dev(Gb, Ga, s)
    out["rest_J0_pair_0.5_0.25"]["richardson_4_3_rms"] = 4 / 3 * out["rest_J0_pair_0.5_0.25"]["rms"]
    out["rest_J0_pair_0.5_0.25"]["richardson_4_3_max"] = 4 / 3 * out["rest_J0_pair_0.5_0.25"]["max"]
    # per-time rms, to see the growth in t
    out["rest_J0_pair_rms_by_time"] = [float(np.sqrt(np.mean(np.abs(Gb[i] - Ga[i]) ** 2)) / s)
                                       for i in range(len(Ga))]

    p = np.load("data/w_meson_ns50_k1.26_v3.npz")
    w = np.load("data/sysscan_warddt_dt025.npz")
    Gp = conn(p["corr_wp"][:13], p["one_pt_wp"][:13], p["insert_1pt_wp"])
    Gw = conn(w["corr"], w["one_pt"], w["insert_1pt"])
    out["boost_same_prep_check"] = {
        "max_abs_diff_t0": float(np.abs(Gp[0] - Gw[0]).max()),
        "insert_1pt_prod": complex(p["insert_1pt_wp"]).real,
        "insert_1pt_warddt": complex(w["insert_1pt"]).real}
    for name, sl in (("J0", slice(0, 50)), ("J1", slice(50, 100))):
        s = np.abs(Gp[:, sl]).max()
        r = dev(Gw[:, sl], Gp[:, sl], s)
        r["richardson_4_3_rms"] = 4 / 3 * r["rms"]
        r["richardson_4_3_max"] = 4 / 3 * r["max"]
        out[f"boost_{name}_pair_0.5_0.25"] = r
    return out


# ------------------------------------------------- (B, C) small-volume study
def z_signs(nq, q):
    idx = np.arange(1 << nq, dtype=np.int64)
    return 1.0 - 2.0 * ((idx >> q) & 1)


def small_volume(ns, k0tag, dts, use_exact, tmax=8.0, center=4, insert_kind="j0"):
    lat = Z2Lattice(ns, pbc=True)
    TH = stateprep.optimize_vacuum(Z2Lattice(6, pbc=True), M0, G2, ETA,
                                   n_layers=2, restarts=2)["thetas"]
    z = np.load(f"data/wp10reg_params_k{k0tag}_L3.npz", allow_pickle=True)
    params = wavepacket.params_from_vector(z["vec"], list(z["offsets"]), int(z["L"]))
    prep = stateprep.vacuum_ansatz(lat, TH)
    prep.compose(wavepacket.block_circuit(lat, center, params), inplace=True)
    psi = np.asarray(Statevector.from_instruction(prep))
    nq = lat.n_qubits
    insert = (cur.charge_density(lat, center) if insert_kind == "j0"
              else cur.bond_current(lat, center, ETA))   # run_w_j1_ns50.py
    a0 = exact.apply_pauli_sum(insert, psi)
    ins1 = complex(np.vdot(psi, a0))
    j1ops = [cur.bond_current(lat, b, ETA) for b in range(ns)]
    zs = [z_signs(nq, lat.site_qubit(v)) for v in range(ns)]
    stag = [(-1) ** v / 2 for v in range(ns)]

    def measure(bra, ket):
        ov = np.vdot(bra, ket)
        cb = np.conj(bra)
        c0 = np.array([stag[v] * ov - 0.5 * np.dot(cb * zs[v], ket) for v in range(ns)])
        o0 = np.array([stag[v] - 0.5 * np.dot(cb * zs[v], bra) for v in range(ns)])
        c1 = np.array([np.vdot(bra, exact.apply_pauli_sum(op, ket)) for op in j1ops])
        o1 = np.array([np.vdot(bra, exact.apply_pauli_sum(op, bra)) for op in j1ops])
        return c0, c1, o0, o1

    grid = np.arange(0.0, tmax + 1e-9, 0.25)
    res = {}

    def run(label, stepper, n_sub):
        """stepper(vec) advances by grid spacing / n_sub... returns vec."""
        bra, ket = psi.copy(), a0.copy()
        rows = [measure(bra, ket)]
        for _ in grid[1:]:
            for _ in range(n_sub):
                bra, ket = stepper(bra), stepper(ket)
            rows.append(measure(bra, ket))
        c0, c1, o0, o1 = (np.array(x) for x in zip(*rows))
        res[label] = {"c00": c0, "c10": c1, "g00": c0 - o0 * ins1, "g10": c1 - o1 * ins1}
        log(f"  ns={ns} k={k0tag} {label} done")

    sim = AerSimulator(method="statevector", max_parallel_threads=4)

    def make_trotter(dt):
        step = transpile(trotter.trotter_step(lat, M0, G2, ETA, dt),
                         basis_gates=["cz", "rxx", "ryy", "rz", "rx", "h", "x"],
                         optimization_level=0)

        def stepper(v):
            nrm = np.linalg.norm(v)      # Aer wants a unit vector
            qc = QuantumCircuit(nq)
            qc.set_statevector(v / nrm)
            qc.compose(step, inplace=True)
            qc.save_statevector()
            return nrm * np.asarray(sim.run(qc).result().get_statevector())
        return stepper

    for dt in dts:
        if dt <= 0.25:
            run(f"dt{dt:g}", make_trotter(dt), int(round(0.25 / dt)))
        else:
            # dt = 0.5: only the 0.5-spaced grid exists
            st = make_trotter(dt)
            bra, ket = psi.copy(), a0.copy()
            rows = [measure(bra, ket)]
            for _ in np.arange(0.5, tmax + 1e-9, 0.5):
                bra, ket = st(bra), st(ket)
                rows.append(measure(bra, ket))
            c0, c1, o0, o1 = (np.array(x) for x in zip(*rows))
            res["dt0.5"] = {"c00": c0, "c10": c1, "g00": c0 - o0 * ins1,
                            "g10": c1 - o1 * ins1, "coarse": True}
            log(f"  ns={ns} k={k0tag} dt0.5 done")
    if use_exact:
        H = exact.to_sparse(ham.build_hamiltonian(lat, M0, G2, ETA)).tocsc()
        import scipy.sparse.linalg as spla
        run("exact", lambda v: spla.expm_multiply(-0.25j * H, v), 1)
    return res


def half(r, key):
    """0.5-spaced samples of a run."""
    return r[key] if r.get("coarse") else r[key][::2]


def analyse(res, ref_label, ns):
    out = {"ns": ns, "reference": ref_label}
    ref = res[ref_label]
    n6 = 13   # t <= 6 on the 0.5 grid, as scripts/error_budget.py
    for comp in ("g00", "g10"):
        Gref = half(ref, comp)[:n6]
        anchor = half(res["dt0.5"], comp)[:n6]
        scale = np.abs(anchor).max()
        o = {"scale": float(scale)}
        labels = [l for l in res if l.startswith("dt") and l != ref_label]
        for l in labels:
            o[f"true_err_{l}"] = dev(half(res[l], comp)[:n6], Gref, scale)
        # pair differences and their dt^2 Richardson estimates of the error
        # at the coarser step
        seq = [l for l in ("dt0.5", "dt0.25", "dt0.125", "dt0.0625") if l in res]
        for a, b in zip(seq[:-1], seq[1:]):
            Ga, Gb = half(res[a], comp)[:n6], half(res[b], comp)[:n6]
            d = dev(Gb, Ga, scale)
            o[f"pair_{a}_{b}"] = d
            o[f"richardson_err_{a}"] = {"rms": 4 / 3 * d["rms"], "max": 4 / 3 * d["max"]}
        if "pair_dt0.5_dt0.25" in o and "pair_dt0.25_dt0.125" in o:
            r1, r2 = o["pair_dt0.5_dt0.25"]["rms"], o["pair_dt0.25_dt0.125"]["rms"]
            o["observed_order_rms"] = float(np.log2(r1 / r2))
            # three-step estimate allowing a dt^4 term: e(dt) = a dt^2 + b dt^4
            # pointwise, G(.5)-G(.25) = a(3/16) + b(15/256);
            #            G(.25)-G(.125) = a(3/64) + b(15/4096)
            D1 = half(res["dt0.5"], comp)[:n6] - half(res["dt0.25"], comp)[:n6]
            D2 = half(res["dt0.25"], comp)[:n6] - half(res["dt0.125"], comp)[:n6]
            M = np.array([[3 / 16, 15 / 256], [3 / 64, 15 / 4096]])
            Mi = np.linalg.inv(M)
            a_ = Mi[0, 0] * D1 + Mi[0, 1] * D2
            b_ = Mi[1, 0] * D1 + Mi[1, 1] * D2
            e3 = a_ * 0.25 + b_ * 0.0625
            o["three_step_err_dt0.5"] = {
                "rms": float(np.sqrt(np.mean(np.abs(e3) ** 2)) / scale),
                "max": float(np.abs(e3).max() / scale)}
        if "true_err_dt0.5" in o and "richardson_err_dt0.5" in o:
            o["ratio_true_over_richardson_rms"] = o["true_err_dt0.5"]["rms"] / o["richardson_err_dt0.5"]["rms"]
            o["ratio_true_over_richardson_max"] = o["true_err_dt0.5"]["max"] / o["richardson_err_dt0.5"]["max"]
        out[comp] = o
    # continuity residuals, t <= 8
    cont = {}
    for l, r in res.items():
        cont[f"{l}_samp0.5"] = continuity(half(r, "c00"), half(r, "c10"), 0.5)
        if not r.get("coarse"):
            cont[f"{l}_samp0.25"] = continuity(r["c00"], r["c10"], 0.25)
        cont[f"{l}_samp0.5_t6"] = continuity(half(r, "c00")[:n6], half(r, "c10")[:n6], 0.5)
    out["continuity"] = cont
    return out


def j1_insertion_mode():
    """(D) J^1 insertion (C^{01}, C^{11}; the paper's 14% residual): stored
    N_s = 50 grids (Trotter step 0.1, output spacing 0.5) against the exact
    evolution and two Trotter steps at N_s = 10."""
    out = {"ns50_stored": {}}
    for k in ("0.00", "1.26"):
        d = np.load(f"data/w_meson_j1_ns50_k{k}.npz")
        c = d["corr_wp"]
        out["ns50_stored"][f"k{k}"] = dict(
            dt_target=float(d["dt_target"]),
            t8=continuity(c[:, :50], c[:, 50:], 0.5),
            t6=continuity(c[:13, :50], c[:13, 50:], 0.5))
    out["ns10"] = {}
    for k in ("0.00", "1.26"):
        res = small_volume(10, k, (0.125, 0.0625), use_exact=True,
                           insert_kind="j1")
        cont = {}
        for l, r in res.items():
            cont[f"{l}_samp0.5"] = continuity(r["c00"][::2], r["c10"][::2], 0.5)
            cont[f"{l}_samp0.25"] = continuity(r["c00"], r["c10"], 0.25)
        out["ns10"][f"k{k}"] = cont
    path = "data/round3_trotter_budget.json"
    result = json.load(open(path))
    result["D_j1_insertion"] = out
    json.dump(result, open(path, "w"), indent=1)
    log("saved D_j1_insertion into " + path)


if __name__ == "__main__":
    if "j1" in sys.argv:
        j1_insertion_mode()
        sys.exit(0)
    result = {"couplings": [M0, G2, ETA], "A_ns50_stored": part_A()}
    # keep the J^1-insertion block of an earlier run, if any
    try:
        _old = json.load(open("data/round3_trotter_budget.json"))
        if "D_j1_insertion" in _old:
            result["D_j1_insertion"] = _old["D_j1_insertion"]
    except Exception:                                       # noqa: BLE001
        pass
    log("part A done")
    do12 = "ns12" in sys.argv
    result["B_ns10"] = {}
    for k in ("0.00", "1.26"):
        res = small_volume(10, k, (0.5, 0.25, 0.125, 0.0625), use_exact=True)
        result["B_ns10"][f"k{k}"] = analyse(res, "exact", 10)
    if do12:
        result["C_ns12"] = {}
        for k in ("0.00", "1.26"):
            res = small_volume(12, k, (0.5, 0.25, 0.125, 0.03125), use_exact=False,
                               tmax=6.0)
            result["C_ns12"][f"k{k}"] = analyse(res, "dt0.03125", 12)
    with open("data/round3_trotter_budget.json", "w") as f:
        json.dump(result, f, indent=1)
    log("saved data/round3_trotter_budget.json")
