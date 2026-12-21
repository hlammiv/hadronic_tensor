"""Round 3, items TF-8 and TF-7 (findings file paper/round3/findings/lit_bounds.md).

TF-8.  The paper compares the integrated-continuity residual of the N_s = 50
wavepacket correlators (3.2% rest, 2.6% boosted) with a "Richardson
extrapolated" Trotter estimate of 1.8% rms.  The stored grids say:

  * data/w_meson_ns50_k*_v3.npz (the grids behind 3.2% / 2.6%) were run with
    dt_target = 0.1, i.e. Trotter step 0.1 and OUTPUT spacing 0.5;
  * data/sysscan_chiscanB_anchor.npz (dt = 0.5) and
    data/sysscan_chiscanA_dt025_rest.npz (dt = 0.25) are the pair behind the
    1.8% (scripts/error_budget.py: rms difference 1.38%, times 4/3).

So three steps exist at N_s = 50 for the rest packet (0.5, 0.25, 0.1), which
is enough for an uncertainty on the 1.8%, and the 1.8% is the Trotter error
of a dt = 0.5 evolution, not of the grids the continuity residual was
measured on.  This script

  (A) does the three-step analysis on the stored N_s = 50 grids;
  (B) repeats the production recipe at N_s = 10 (statevector; same vacuum
      angles, same packet block, same Trotter circuit) at dt = 0.5 and 0.1
      on the 0.5 output grid, next to the exact evolution on a 0.25 grid, for
      the J^0 and the J^1 insertion, to split the continuity residual into
      quadrature and Trotter parts;
  (C) TF-7: compares the N_s = 10 (N_x = 5) connected correlator with the
      N_s = 50 (N_x = 25) one, both at dt = 0.1, slice by slice.  The generic
      bound of the paper allows t <= 1.75 on N_x = 5.

  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python scripts/round3_lit_bounds.py run j0 0.00
      (and j0 1.26, j1 0.00, j1 1.26: one N_s = 10 configuration per call,
       stored in data/round3_lit_bounds.npz)
  PYTHONPATH=. .venv/bin/python scripts/round3_lit_bounds.py analyse

Outputs: data/round3_lit_bounds.npz (N_s = 10 grids), data/round3_lit_bounds.json
"""
import json
import os
import sys
import time

import numpy as np
from scipy.integrate import cumulative_simpson, cumulative_trapezoid
from scipy.optimize import brentq

M0, G2, ETA = 0.7, 1.1, 1.3
NPZ = "data/round3_lit_bounds.npz"
OUT = "data/round3_lit_bounds.json"
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)


def continuity(c00, c10, dt):
    """Integral-form residual (htensor.tensor.continuity_residual_xt)."""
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


def dev(d, scale):
    return {"rms": float(np.sqrt(np.mean(np.abs(d) ** 2)) / scale),
            "max": float(np.abs(d).max() / scale)}


# ===================================================== N_s = 10 statevector
def run_small(insert_kind, k0tag, ns=10, center=4, tmax=8.0):
    from qiskit import QuantumCircuit, transpile
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator
    import scipy.sparse.linalg as spla
    from htensor import Z2Lattice, stateprep, wavepacket, trotter, exact
    from htensor import currents as cur
    from htensor import hamiltonian as ham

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
              else cur.bond_current(lat, center, ETA))
    a0 = exact.apply_pauli_sum(insert, psi)
    ins1 = complex(np.vdot(psi, a0))
    j1ops = [cur.bond_current(lat, b, ETA) for b in range(ns)]
    idx = np.arange(1 << nq, dtype=np.int64)
    zs = [1.0 - 2.0 * ((idx >> lat.site_qubit(v)) & 1) for v in range(ns)]
    stag = [(-1) ** v / 2 for v in range(ns)]

    def measure(bra, ket):
        ov = np.vdot(bra, ket)
        cb = np.conj(bra)
        c0 = np.array([stag[v] * ov - 0.5 * np.dot(cb * zs[v], ket) for v in range(ns)])
        o0 = np.array([stag[v] - 0.5 * np.dot(cb * zs[v], bra) for v in range(ns)])
        c1 = np.array([np.vdot(bra, exact.apply_pauli_sum(op, ket)) for op in j1ops])
        o1 = np.array([np.vdot(bra, exact.apply_pauli_sum(op, bra)) for op in j1ops])
        return c0, c1, o0, o1

    sim = AerSimulator(method="statevector",
                       max_parallel_threads=int(os.environ.get("OMP_NUM_THREADS", 2)))
    res = {"ins1": ins1}

    def pack(label, rows):
        c0, c1, o0, o1 = (np.array(x) for x in zip(*rows))
        res[f"{label}_c0"], res[f"{label}_c1"] = c0, c1
        res[f"{label}_g0"], res[f"{label}_g1"] = c0 - o0 * ins1, c1 - o1 * ins1
        log(f"  {insert_kind} k={k0tag} {label} done")

    for dt in (0.5, 0.1):
        step = transpile(trotter.trotter_step(lat, M0, G2, ETA, dt),
                         basis_gates=["cz", "rxx", "ryy", "rz", "rx", "h", "x"],
                         optimization_level=0)
        nsub = int(round(0.5 / dt))

        def stepper(v):
            nrm = np.linalg.norm(v)
            qc = QuantumCircuit(nq)
            qc.set_statevector(v / nrm)
            for _ in range(nsub):
                qc.compose(step, inplace=True)
            qc.save_statevector()
            return nrm * np.asarray(sim.run(qc).result().get_statevector())

        bra, ket = psi.copy(), a0.copy()
        rows = [measure(bra, ket)]
        for _ in np.arange(0.5, tmax + 1e-9, 0.5):
            bra, ket = stepper(bra), stepper(ket)
            rows.append(measure(bra, ket))
        pack(f"dt{dt:g}", rows)

    H = exact.to_sparse(ham.build_hamiltonian(lat, M0, G2, ETA)).tocsc()
    B = np.stack([psi, a0], axis=1)
    rows = [measure(B[:, 0], B[:, 1])]
    for _ in np.arange(0.25, tmax + 1e-9, 0.25):
        B = spla.expm_multiply(-0.25j * H, B)
        rows.append(measure(B[:, 0], B[:, 1]))
    pack("exact", rows)

    import fcntl
    tag = f"{insert_kind}_k{k0tag}_"
    with open(os.environ.get("LITB_LOCK", "/tmp/round3_lit_bounds.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)          # two runs may finish together
        old = dict(np.load(NPZ)) if os.path.exists(NPZ) else {}
        old.update({tag + k: np.asarray(v) for k, v in res.items()})
        np.savez(NPZ, **old)
    log(f"saved {tag}* into {NPZ}")


# ================================================================= analysis
def conn(d, corr="corr", one="one_pt", ins="insert_1pt", sl=slice(None)):
    return d[corr][sl] - d[one][sl] * complex(d[ins])


def three_step(Ga, Gb, Gc, ha, hb, hc, scale):
    """Pointwise G(h) = G0 + a h^2 + b h^4 through three steps."""
    A = np.array([[1, h ** 2, h ** 4] for h in (ha, hb, hc)], float)
    Ai = np.linalg.inv(A)
    G0 = Ai[0, 0] * Ga + Ai[0, 1] * Gb + Ai[0, 2] * Gc
    a = Ai[1, 0] * Ga + Ai[1, 1] * Gb + Ai[1, 2] * Gc
    b = Ai[2, 0] * Ga + Ai[2, 1] * Gb + Ai[2, 2] * Gc
    out = {}
    for h in (ha, hb, hc):
        e = a * h ** 2 + b * h ** 4
        out[f"err_h{h:g}"] = dev(e, scale)
        out[f"h4_share_of_err_h{h:g}"] = dev(b * h ** 4, scale)
    return out, G0


def part_A():
    out = {}
    p = np.load("data/w_meson_ns50_k0.00_v3.npz")
    a = np.load("data/sysscan_chiscanB_anchor.npz")
    b = np.load("data/sysscan_chiscanA_dt025_rest.npz")
    times = a["times"]
    # Trotter steps actually taken by the production recipe at each slice
    nstep = [0 if t == 0 else max(1, int(np.ceil(abs(t) / float(p["dt_target"]))))
             for t in p["times"]]
    out["production_grid"] = dict(
        dt_target=float(p["dt_target"]), output_spacing=float(p["times"][1] - p["times"][0]),
        steps_per_slice=nstep,
        step_size_per_slice=[None if n == 0 else float(t / n) for t, n in zip(p["times"], nstep)],
        anchor_dt=float(a["dt"]), halfstep_dt=float(b["dt"]))
    G1 = conn(p, "corr_wp", "one_pt_wp", "insert_1pt_wp", slice(0, 13))[:, :50]   # h = 0.1
    G5, G25 = conn(a), conn(b)                                                     # h = 0.5, 0.25
    s = float(np.abs(G5).max())
    out["rest_J0_t<=6"] = r = {"scale": s}
    r["pair_0.5_0.25"] = dev(G5 - G25, s)
    r["pair_0.5_0.1"] = dev(G5 - G1, s)
    r["pair_0.25_0.1"] = dev(G25 - G1, s)
    # h^2 (Richardson) estimates of the error of the h = 0.5 evolution
    est = {"from_0.5_0.25": 0.25 / (0.25 - 0.0625) * r["pair_0.5_0.25"]["rms"],
           "from_0.5_0.1": 0.25 / (0.25 - 0.01) * r["pair_0.5_0.1"]["rms"],
           "from_0.25_0.1": 0.25 / (0.0625 - 0.01) * r["pair_0.25_0.1"]["rms"]}
    estmax = {"from_0.5_0.25": 0.25 / (0.25 - 0.0625) * r["pair_0.5_0.25"]["max"],
              "from_0.5_0.1": 0.25 / (0.25 - 0.01) * r["pair_0.5_0.1"]["max"],
              "from_0.25_0.1": 0.25 / (0.0625 - 0.01) * r["pair_0.25_0.1"]["max"]}
    r["h2_estimates_of_err_at_0.5_rms"] = est
    r["h2_estimates_of_err_at_0.5_max"] = estmax
    # pointwise two-point extrapolations and their rms distance from h = 0.1
    R = (4 * G25 - G5) / 3
    r["richardson_0.5_0.25_minus_prod_0.1"] = dev(R - G1, s)
    r["err_field_0.5_pointwise_rms_two_point"] = dev(G5 - R, s)
    # observed order from the two differences: (.5^p-.25^p)/(.25^p-.1^p) = ratio
    ratio = r["pair_0.5_0.25"]["rms"] / r["pair_0.25_0.1"]["rms"]
    f = lambda q: (0.5 ** q - 0.25 ** q) / (0.25 ** q - 0.1 ** q) - ratio
    r["observed_order"] = float(brentq(f, 0.5, 6.0))
    r["ratio_pairs_measured"] = float(ratio)
    r["ratio_pairs_h2"] = (0.25 - 0.0625) / (0.0625 - 0.01)
    ts, _ = three_step(G5, G25, G1, 0.5, 0.25, 0.1, s)
    r["three_step_h2_h4"] = ts
    v = np.array(list(est.values()))
    r["summary_err_0.5_rms"] = {
        "three_step": ts["err_h0.5"]["rms"], "two_point_paper": est["from_0.5_0.25"],
        "spread_of_pair_estimates": [float(v.min()), float(v.max())],
        "err_0.1_rms_three_step": ts["err_h0.1"]["rms"],
        "err_0.1_rms_h2_scaling": est["from_0.5_0.25"] * 0.04}
    # growth with time: rms over space of G(0.5) - extrapolation, per slice
    r["err_0.5_rms_by_time"] = [float(np.sqrt(np.mean(np.abs(G5[i] - R[i]) ** 2)) / s)
                                for i in range(len(times))]

    # boosted packet: h = 0.25 (warddt) and h = 0.1 (production), J0 and J1 probes
    p2 = np.load("data/w_meson_ns50_k1.26_v3.npz")
    w = np.load("data/sysscan_warddt_dt025.npz")
    Gp = conn(p2, "corr_wp", "one_pt_wp", "insert_1pt_wp", slice(0, 13))
    Gw = conn(w)
    for name, sl in (("J0", slice(0, 50)), ("J1", slice(50, 100))):
        sc = float(np.abs(Gp[:, sl]).max())
        d = dev(Gw[:, sl] - Gp[:, sl], sc)
        out[f"boost_{name}_t<=6"] = {
            "scale": sc, "pair_0.25_0.1": d,
            "h2_err_at_0.5_rms": 0.25 / 0.0525 * d["rms"],
            "h2_err_at_0.1_rms": 0.01 / 0.0525 * d["rms"],
            "h2_err_at_0.5_max": 0.25 / 0.0525 * d["max"],
            "h2_err_at_0.1_max": 0.01 / 0.0525 * d["max"]}

    # continuity residuals of the stored grids
    cont = {}
    for k in ("0.00", "1.26"):
        d = np.load(f"data/w_meson_ns50_k{k}_v3.npz")
        c = d["corr_wp"]
        cont[f"J0ins_k{k}_h0.1_samp0.5_t8"] = continuity(c[:, :50], c[:, 50:], 0.5)
        cont[f"J0ins_k{k}_h0.1_samp0.5_t6"] = continuity(c[:13, :50], c[:13, 50:], 0.5)
        d = np.load(f"data/w_meson_j1_ns50_k{k}.npz")
        c = d["corr_wp"]
        cont[f"J1ins_k{k}_h{float(d['dt_target']):g}_samp0.5_t8"] = continuity(c[:, :50], c[:, 50:], 0.5)
        cont[f"J1ins_k{k}_h{float(d['dt_target']):g}_samp0.5_t6"] = continuity(c[:13, :50], c[:13, 50:], 0.5)
    for tag in ("dt025", "samp025"):
        d = np.load(f"data/sysscan_warddt_{tag}.npz")
        c, t = d["corr"], d["times"]
        cont[f"J0ins_k1.26_h0.25_samp{float(t[1]-t[0]):g}_t6"] = continuity(
            c[:, :50], c[:, 50:], float(t[1] - t[0]))
    out["continuity_ns50"] = cont
    return out


def part_B(z):
    out = {}
    for ins in ("j0", "j1"):
        for k in ("0.00", "1.26"):
            tag = f"{ins}_k{k}_"
            if tag + "exact_g0" not in z:
                continue
            ex0, ex1 = z[tag + "exact_g0"], z[tag + "exact_g1"]
            o = {}
            for comp, ex in (("probeJ0", ex0), ("probeJ1", ex1)):
                key = "g0" if comp == "probeJ0" else "g1"
                sc = float(np.abs(ex[::2][:13]).max())
                o[comp] = {"scale": sc}
                for h in ("0.5", "0.1"):
                    G = z[tag + f"dt{h}_{key}"]
                    o[comp][f"true_err_h{h}_t6"] = dev(G[:13] - ex[::2][:13], sc)
                    o[comp][f"true_err_h{h}_t8"] = dev(G - ex[::2], sc)
                o[comp]["ratio_err_0.5_over_0.1_rms_t6"] = (
                    o[comp]["true_err_h0.5_t6"]["rms"] / o[comp]["true_err_h0.1_t6"]["rms"])
            c = {}
            e0, e1 = z[tag + "exact_c0"], z[tag + "exact_c1"]
            c["exact_samp0.25_t8"] = continuity(e0, e1, 0.25)
            c["exact_samp0.5_t8"] = continuity(e0[::2], e1[::2], 0.5)
            c["exact_samp0.5_t6"] = continuity(e0[::2][:13], e1[::2][:13], 0.5)
            for h in ("0.5", "0.1"):
                c0, c1 = z[tag + f"dt{h}_c0"], z[tag + f"dt{h}_c1"]
                c[f"h{h}_samp0.5_t8"] = continuity(c0, c1, 0.5)
                c[f"h{h}_samp0.5_t6"] = continuity(c0[:13], c1[:13], 0.5)
            o["continuity"] = c
            out[tag.rstrip("_")] = o
    return out


def part_C(z):
    """N_x = 5 against N_x = 25, same recipe, same Trotter step 0.1."""
    out = {"generic_bound_nx5": (5 - 2 * 0.75) / 2, "generic_bound_nx25": (25 - 2 * 0.75) / 2}
    for k in ("0.00", "1.26"):
        tag = f"j0_k{k}_"
        if tag + "dt0.1_g0" not in z:
            continue
        p = np.load(f"data/w_meson_ns50_k{k}_v3.npz")
        vc = int(p["center"])
        G50 = conn(p, "corr_wp", "one_pt_wp", "insert_1pt_wp")
        g10 = z[tag + "dt0.1_g0"]                 # (17, 10), centre 4
        g10x = z[tag + "exact_g0"][::2]
        offs = np.arange(-4, 5)                    # staggered-site offsets, unambiguous on N_s = 10
        A = np.stack([g10[:, (4 + d) % 10] for d in offs], axis=1)
        B = np.stack([G50[:, vc + d] for d in offs], axis=1)
        s = float(np.abs(B).max())
        per_t = np.abs(A - B).max(axis=1) / s
        rms_t = np.sqrt(np.mean(np.abs(A - B) ** 2, axis=1)) / s
        # the same at the centre only (|d| <= 1), where wrap arrives last
        ctr = np.abs(A[:, 3:6] - B[:, 3:6]).max(axis=1) / s
        # what the N_x = 25 ring has outside the window the N_x = 5 ring holds
        far = [float(np.abs(np.delete(G50[i, :50], [(vc + d) % 50 for d in range(-4, 6)])).max() / s)
               for i in range(len(per_t))]
        rec = dict(times=p["times"].tolist(), scale=s,
                   max_dev_by_time=per_t.tolist(), rms_dev_by_time=rms_t.tolist(),
                   centre_dev_by_time=ctr.tolist(),
                   ns50_max_outside_ns10_window_by_time=far,
                   dev_at_t0=float(per_t[0]))
        for eps in (0.01, 0.03, 0.1):
            i = np.flatnonzero(per_t > eps)
            rec[f"first_time_max_dev_above_{eps:g}"] = None if len(i) == 0 else float(p["times"][i[0]])
        # Trotter error of the N_s = 10 run, for scale
        rec["ns10_trotter_err_h0.1_max_by_time"] = (
            np.abs(g10 - g10x).max(axis=1) / s).tolist()
        out[f"k{k}"] = rec
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run_small(sys.argv[2], sys.argv[3])
        sys.exit(0)
    res = {"couplings": [M0, G2, ETA], "A_ns50_three_step": part_A()}
    if os.path.exists(NPZ):
        z = dict(np.load(NPZ))
        res["B_ns10"] = part_B(z)
        res["C_volume_ns10_vs_ns50"] = part_C(z)
    json.dump(res, open(OUT, "w"), indent=1)
    A = res["A_ns50_three_step"]
    r = A["rest_J0_t<=6"]
    print("production grid: dt_target", A["production_grid"]["dt_target"],
          "output spacing", A["production_grid"]["output_spacing"])
    for k in ("pair_0.5_0.25", "pair_0.5_0.1", "pair_0.25_0.1"):
        print(f"  rest J0 {k}: rms {r[k]['rms']:.5f} max {r[k]['max']:.5f}")
    print("  h^2 estimates of rms error at h = 0.5:", r["h2_estimates_of_err_at_0.5_rms"])
    print("  observed order:", r["observed_order"])
    print("  three-step:", json.dumps(r["three_step_h2_h4"]))
    print("  summary:", json.dumps(r["summary_err_0.5_rms"]))
    for k in ("boost_J0_t<=6", "boost_J1_t<=6"):
        print(" ", k, json.dumps(A[k]))
    for k, v in A["continuity_ns50"].items():
        print(f"  continuity {k}: simpson max {v['simpson_max']:.4f} rms {v['simpson_rms']:.4f}"
              f"  trapezoid max {v['trapezoid_max']:.4f}")
    for tag, o in res.get("B_ns10", {}).items():
        print("N_s = 10", tag)
        for comp in ("probeJ0", "probeJ1"):
            print(f"   {comp}: true err h=0.5 rms {o[comp]['true_err_h0.5_t6']['rms']:.5f} "
                  f"max {o[comp]['true_err_h0.5_t6']['max']:.5f}; h=0.1 rms "
                  f"{o[comp]['true_err_h0.1_t6']['rms']:.5f} max {o[comp]['true_err_h0.1_t6']['max']:.5f}"
                  f"; ratio {o[comp]['ratio_err_0.5_over_0.1_rms_t6']:.1f}")
        for kk, v in o["continuity"].items():
            print(f"   continuity {kk}: simpson max {v['simpson_max']:.4f} rms {v['simpson_rms']:.4f}")
    for tag, o in res.get("C_volume_ns10_vs_ns50", {}).items():
        if not isinstance(o, dict):
            continue
        print("volume test", tag, "max dev by time:",
              " ".join(f"{x:.4f}" for x in o["max_dev_by_time"]))
        print("    centre:", " ".join(f"{x:.4f}" for x in o["centre_dev_by_time"]))
        print("    N_s=50 max outside window:",
              " ".join(f"{x:.1e}" for x in o["ns50_max_outside_ns10_window_by_time"]))
    print("wrote", OUT)
