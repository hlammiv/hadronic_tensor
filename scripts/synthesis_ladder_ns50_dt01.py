"""Synthesis-error study at 101 qubits at the production Trotter step dt = 0.1.

Companion of synthesis_ladder_ns50.py (which uses dt = 0.5).  Same pipeline:
rest packet, J0 probes, t = 0..6 in steps of 0.5, every rotation of the
transpiled preparation and measurement circuits replaced.  Three modes:

  exact                      unmodified circuits (baseline at dt = 0.1)
  gridsynth <eps>            every rotation -> true Clifford+T approximant of
                             operator-norm tolerance eps (pygridsynth)
  point <pi_denom> <round|stochastic> <seed>
                             angles snapped to a grid of spacing pi/denom

  PYTHONPATH=. python scripts/synthesis_ladder_ns50_dt01.py gridsynth 1e-3

Output: data/synthladder_dt01_<tag>.npz (never overwritten).  Each finished
time is checkpointed to data/synthladder_dt01_<tag>_partial.npz, and a rerun
resumes from it.  Environment overrides, for tests only: LADDER_TMAX,
LADDER_OUT (output prefix), LADDER_NS and LADDER_CENTER (small lattice),
LADDER_TRUNC (MPS truncation threshold of the evolution, default 1e-8).
"""

import os
import sys
import time

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from htensor import Z2Lattice, stateprep, wavepacket, backends, synthesis
from htensor import currents as cur
from htensor import hamiltonian as ham
from htensor.measure import split_current

M0, G2, ETA = 0.7, 1.1, 1.3
DT = 0.1
NS = int(os.environ.get("LADDER_NS", "50"))
CENTER = int(os.environ.get("LADDER_CENTER", "24"))
TIMES = np.arange(0.0, float(os.environ.get("LADDER_TMAX", "6")) + 0.01, 0.5)
OUTP = os.environ.get("LADDER_OUT", "data/synthladder_dt01_")
TRUNC = float(os.environ.get("LADDER_TRUNC", "1e-8"))
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


if len(sys.argv) < 2:
    sys.exit(__doc__)
if sys.argv[1] == "exact":
    tag, tf, meta = "exact", None, dict(delta=0.0, mode="exact", seed=0)
elif sys.argv[1] == "gridsynth":
    eps = float(sys.argv[2])
    tag = f"gs_eps{sys.argv[2]}"
    tf = lambda c, e=eps: synthesis.gridsynth_substitute(c, e)  # noqa: E731
    meta = dict(delta=eps, mode="gridsynth", seed=0)
elif sys.argv[1] == "point":
    d, mode, seed = int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    tag = f"{mode[:4]}_pi{d}_s{seed}"
    tf = lambda c, dl=np.pi / d, m=mode, s=seed: synthesis.snap_angles(c, dl, m, s)  # noqa: E731
    meta = dict(delta=np.pi / d, mode=mode, seed=seed)
else:
    sys.exit(__doc__)

final, part = f"{OUTP}{tag}.npz", f"{OUTP}{tag}_partial.npz"
if os.path.exists(final):
    sys.exit(f"{final} exists; not overwriting")

TH = stateprep.optimize_vacuum(Z2Lattice(6, pbc=True), M0, G2, ETA,
                               n_layers=2, restarts=2)["thetas"]
z = np.load("data/wp10reg_params_k0.00_L3.npz", allow_pickle=True)
params = wavepacket.params_from_vector(z["vec"], list(z["offsets"]), int(z["L"]))
lat = Z2Lattice(NS, pbc=True)
prep = stateprep.vacuum_ansatz(lat, TH)
prep.compose(wavepacket.block_circuit(lat, CENTER, params), inplace=True)
probes = [cur.charge_density(lat, v) for v in range(NS)]
insert = cur.charge_density(lat, CENTER)
H_op = ham.build_hamiltonian(lat, M0, G2, ETA)
anc_site = min(split_current(insert)[1][0][0])
log(f"{tag}: ns={NS} dt={DT} times={TIMES[0]}..{TIMES[-1]} thetas={np.round(TH, 6).tolist()}")

mps, perm = backends.prepare_state_mps(lat, prep, anc_site, cap=512,
                                       trunc=1e-10, circuit_transform=tf)
n_tot = lat.n_qubits + 1
qc = QuantumCircuit(n_tot)
qc.set_matrix_product_state(mps)
qc.save_expectation_value(backends.permute_pauli(H_op, perm, n_tot),
                          list(range(n_tot)), label="H")
sim = AerSimulator(method="matrix_product_state",
                   matrix_product_state_truncation_threshold=1e-8,
                   max_parallel_threads=4)
e = float(np.real(sim.run(qc).result().data()["H"]))
log(f"{tag}: <H> = {e:.4f}")

done_t, corr, one, ins = [], [], [], None
if os.path.exists(part):
    p = np.load(part)
    if abs(float(p["H"]) - e) < 1e-6:
        done_t, corr, one, ins = list(p["times"]), list(p["corr"]), list(p["one_pt"]), complex(p["insert_1pt"])
        log(f"{tag}: resuming after t={done_t[-1]:.1f}")
    else:
        log(f"{tag}: partial file has a different <H>; ignoring it")
for t in TIMES:
    if any(abs(t - u) < 1e-9 for u in done_t):
        continue
    d = backends.hadamard_correlator_aer(
        lat, None, insert, probes, M0, G2, ETA, [t], dt_target=DT,
        method="matrix_product_state", mps_trunc=TRUNC,
        initial_mps=mps, initial_perm=perm, circuit_transform=tf)
    done_t.append(float(t)); corr.append(d.correlator[0]); one.append(d.probe_expect[0])
    if ins is None:
        ins = d.insert_expect
    np.savez(part + ".tmp.npz", times=np.array(done_t), corr=np.array(corr),
             one_pt=np.array(one), insert_1pt=ins, H=e, **meta)
    os.replace(part + ".tmp.npz", part)
    log(f"{tag}: t={t:.1f} done")
np.savez(final, times=np.array(done_t), corr=np.array(corr), one_pt=np.array(one),
         insert_1pt=ins, H=e, dt=DT, trunc=TRUNC, **meta)
log(f"{tag}: grid saved; complete")
