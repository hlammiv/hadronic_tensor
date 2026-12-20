"""Which noise mechanism produces the Kingston vacuum residual? (offline, 2026-12-20)

The 2026-12-20 ibm_kingston vacuum J0J0 data, after per-site mirror calibration, keep a
bias that grows with t (rms over sites 0.008, 0.020, 0.033, 0.044 at t = 0.5 .. 2, N_s = 20),
unchanged by Gauss post-selection.  This runs the same htq_hw rehearsal pipeline (compiled
fake_kingston circuits, state preparation included, same analyze step) on a small ring
(N_s = 6, 13 qubits, statevector; heavy-hex has no 16-cycle) with Aer noise models built from the FakeKingston
calibration, one mechanism at a time:

  A  gate depolarizing only (the twirled limit of the gate errors)
  B  A + readout error (symmetrized, as measurement twirling does)
  C  B + thermal relaxation (T1, T2) on gates and on idle periods (ALAP-scheduled delays)
  D  B + T1-only relaxation on idles (T2 = 2 T1: dephasing removed, as ideal DD would)
  N  noiseless (pipeline check)

  PYTHONPATH=. python scripts/kingston_noise_mechanism_sim.py MODEL SHOTS OUT_DIR [CARD NS FAMILIES TIMES]

FAMILIES e.g. j0 or j1p1,j1p2 (J1J1 = component 11, read in XYA/XYB); TIMES e.g. 0.5,1.0
(the t = 0 references are always added).  Defaults: sim_vac_ns6_x2, 6, j0, 0.5..2.0.
"""
import sys
import numpy as np

from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error, ReadoutError

import htq_hw.sim as SIM
from htq_hw import target as T, campaign as CP, circuits as C
from htq_hw.model import Lattice

MODEL, SHOTS, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
CARD = sys.argv[4] if len(sys.argv) > 4 else "sim_vac_ns6_x2"
NS = int(sys.argv[5]) if len(sys.argv) > 5 else 6
FAMS = tuple(sys.argv[6].split(",")) if len(sys.argv) > 6 else ("j0",)
TIMES = tuple(float(x) for x in sys.argv[7].split(",")) if len(sys.argv) > 7 else (0.5, 1.0, 1.5, 2.0)

be = T.resolve_backend("fake:kingston")
props = be.target
card = C.load_card(CARD)
lat = Lattice(NS)
graph, _ = T.operational_graph(be, basis="cz")
emb = T.choose_embedding(be, NS, card["center"], graph=graph, basis="cz",
                         anchor_shift=int(card.get("ring_anchor_shift", 0)))
print("embedding", emb.summary(), flush=True)


def qprops(q):
    p = be.qubit_properties(q)
    return p.t1, p.t2


def _clip(t1, t2):
    return t1, min(t2, 2 * t1)


def build_noise(model):
    nm = NoiseModel(basis_gates=["cz", "sx", "x", "rz", "measure", "delay", "reset"])
    if model == "N":
        return nm, False
    for name in ("cz", "sx", "x"):
        for qargs, ip in props[name].items():
            if ip is None or ip.error is None:
                continue
            d = 2 ** len(qargs)
            # (1-p) rho + p I/d has average infidelity e = p (d-1)/d
            p = min(ip.error * d / (d - 1), 1.0)
            err = depolarizing_error(p, len(qargs))
            if model == "C":
                t1t2 = [qprops(q) for q in qargs]
                dur = ip.duration or 0.0
                if dur > 0 and all(a and b for a, b in t1t2):
                    rel = thermal_relaxation_error(*_clip(*t1t2[0]), dur)
                    for t1, t2 in t1t2[1:]:
                        rel = rel.expand(thermal_relaxation_error(*_clip(t1, t2), dur))
                    err = err.compose(rel)
            nm.add_quantum_error(err, name, list(qargs))
    if model in ("B", "C", "D"):
        for (q,), ip in props["measure"].items():
            e = ip.error if ip is not None and ip.error is not None else 0.0
            nm.add_readout_error(ReadoutError([[1 - e, e], [e, 1 - e]]), [q])
    return nm, model in ("C", "D")


NM, IDLE = build_noise(MODEL)
# density matrix: 13 active qubits (Aer truncates the idle ones), one exact noisy evolution per pub
SIMR = (AerSimulator(method="statevector", max_parallel_threads=2) if MODEL == "N"
        else AerSimulator(method="density_matrix", noise_model=NM, max_parallel_threads=2))
from qiskit.transpiler import InstructionDurations
DUR = InstructionDurations([(name, list(qargs), (ip.duration if ip is not None and ip.duration else 0.0), "s")
                            for name in be.target.operation_names if name not in ("delay",)
                            for qargs, ip in be.target[name].items() if qargs is not None]
                           + [("barrier", None, 0.0, "s")], dt=be.dt)
SCHED = PassManager([ALAPScheduleAnalysis(DUR), PadDelay()])


def _dur(name, qs):
    try:
        ip = be.target[name].get(tuple(qs))
        return float(ip.duration) if ip is not None and ip.duration else 0.0
    except KeyError:
        return 0.0


def idle_noise(circ):
    """ASAP clock per qubit; thermal relaxation (T1-only for model D) on every idle gap
    before a gate or measurement.  Same total idle per qubit as an ALAP schedule."""
    out = circ.copy_empty_like()
    clock = {}
    for inst in circ.data:
        qs = [circ.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "barrier" or not qs:
            out.append(inst)
            continue
        start = max(clock.get(q, 0.0) for q in qs)
        for q, qb in zip(qs, inst.qubits):
            gap = start - clock.get(q, 0.0)
            t1, t2 = qprops(q)
            if gap > 0 and t1 and t2:
                if MODEL == "D":
                    t2 = 2 * t1
                out.append(thermal_relaxation_error(t1, min(t2, 2 * t1), gap).to_instruction(), [qb])
        out.append(inst)
        end = start + _dur(inst.operation.name, qs)
        for q in qs:
            clock[q] = end
    return out


def sample_bits_noisy(sim, circuit, shots, initial_mps=None, noise=None, seed=None, n_traj=8, perm=None):
    qc = circuit
    if IDLE:
        qc = idle_noise(qc)
    mem = SIMR.run(qc, shots=int(shots), memory=True, seed_simulator=seed).result().get_memory()
    return np.array([[int(ch) for ch in s[::-1]] for s in mem], dtype=np.uint8)


# run the ISA pubs on their physical qubits (no relabel), with the noise model above
SIM.relabel_pub = lambda isa_pub, initial_layout, n_wires: isa_pub
SIM.sample_bits = sample_bits_noisy

J1 = any(f.startswith("j1") for f in FAMS)
specs = CP.manifest(times=TIMES, families=FAMS, readouts=(("XYA", "XYB") if J1 else ("Z",)),
                    j1_mirrors=J1, dither=False, dither_refs=False, card=CARD, preset="sim8",
                    plain=not J1)
print(f"{len(specs)} pubs:", [s.name.split(':')[-1] for s in specs], flush=True)
shots = {s.name: SHOTS for s in specs}
res = SIM.rehearse(be, lat, {CARD: card}, emb, specs, shots,
                   str(C.CARD_DIR / "{card}" / "ideal_{family}.npz"), OUT, basis="cz",
                   threads=4, tag=f"noisemech-{MODEL}", log=lambda m: print(m, flush=True))
print("done", res["bits"], flush=True)
