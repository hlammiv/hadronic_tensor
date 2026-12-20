"""Noisy MPS-trajectory rehearsal of a Kingston preset with gate Pauli noise PLUS
Pauli-twirled T1/T2 relaxation timed per physical qubit (offline only, no QPU).

The 2026-12-19 rehearsals had gate Pauli noise only.  The N_s = 6 density-matrix
study (scripts/kingston_noise_mechanism_sim.py, model C vs A/B/D) showed that the
idle T2 dephasing is what produces the hardware-sized damping, so this adds it to
the trajectory sampler, which reaches N_s = 20 and 50:

  * every ISA block is clocked ASAP per physical qubit with the FakeKingston gate
    durations; before each gate (and the measurement) the qubit gets the Pauli
    twirl of thermal relaxation over the time since its last marker,
        px = py = (1 - e^{-tau/T1}) / 4,   pz = (1 - e^{-tau/T2}) / 2 - px,
    with T2 capped at 2 T1 (gate time and idle time both count, as in model C);
  * a fresh Pauli frame per trajectory batch, as for the gate noise.

Limitation (as in htq_hw.sim.rehearse for big lattices): the preparation and the
insertion gadget come from a cached noiseless MPS, so only the time evolution and
the readout layer are noisy.  Readout error is not modelled (the N_s = 6 study
found it changes nothing after calibration).

usage:  PYTHONPATH=. python scripts/kingston_j1_traj_rehearsal.py PRESET CARD NS SHOTS N_TRAJ OUT_DIR [P2 P1] [TIMES]
"""
import sys
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate

import htq_hw.sim as SIM
from htq_hw import target as T, campaign as CP, circuits as C
from htq_hw.model import Lattice

PRESET, CARD, NS, SHOTS, NTRAJ, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
P2 = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0018      # Kingston median cz error
P1 = float(sys.argv[8]) if len(sys.argv) > 8 else 0.00023     # Kingston median sx error
TIMES = tuple(float(x) for x in sys.argv[9].split(",")) if len(sys.argv) > 9 else None

be = T.resolve_backend("fake:kingston")
card = C.load_card(CARD)
lat = Lattice(NS)
graph, _ = T.operational_graph(be, basis="cz")
emb = T.choose_embedding(be, NS, card["center"], graph=graph, basis="cz", min_core_t2_us=100,
                         anchor_shift=int(card.get("ring_anchor_shift", 0)))
print("embedding", emb.summary(), flush=True)


def _t1t2(q):
    p = be.qubit_properties(q)
    t1, t2 = getattr(p, "t1", None), getattr(p, "t2", None)
    if not t1 or not t2:
        return None
    return t1, min(t2, 2 * t1)


def _dur(name, qs):
    try:
        ip = be.target[name].get(tuple(qs))
        return float(ip.duration) if ip is not None and ip.duration else 0.0
    except KeyError:
        return 0.0


class IdleMark(Gate):
    """Placeholder carrying (px, py, pz); replaced by a sampled Pauli per trajectory."""
    def __init__(self, px, py, pz):
        super().__init__("idlemark", 1, [px, py, pz])


def mark_idles(circ):
    out = circ.copy_empty_like()
    clock, last = {}, {}
    for inst in circ.data:
        qs = [circ.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "barrier" or not qs:
            out.append(inst)
            continue
        start = max(clock.get(q, 0.0) for q in qs)
        for q, qb in zip(qs, inst.qubits):
            tau = start - last.get(q, 0.0)
            tt = _t1t2(q)
            if tau > 0 and tt and q in last:
                t1, t2 = tt
                px = (1 - np.exp(-tau / t1)) / 4
                pz = max((1 - np.exp(-tau / t2)) / 2 - px, 0.0)
                out.append(IdleMark(px, px, pz), [qb])
            last[q] = start
        out.append(inst)
        end = start + _dur(inst.operation.name, qs)
        for q in qs:
            clock[q] = end
    return out


_orig_relabel = SIM.relabel_pub
SIM.relabel_pub = lambda isa_pub, initial_layout, n_wires: _orig_relabel(mark_idles(isa_pub), initial_layout, n_wires)


def expand_marks(circ, rng):
    out = QuantumCircuit(circ.num_qubits, circ.num_clbits)
    out.global_phase = circ.global_phase
    for inst in circ.data:
        qs = [circ.find_bit(b).index for b in inst.qubits]
        if inst.operation.name == "idlemark":
            px, py, pz = (float(v) for v in inst.operation.params)
            u = rng.random()
            if u < px:
                out.x(qs[0])
            elif u < px + py:
                out.y(qs[0])
            elif u < px + py + pz:
                out.z(qs[0])
            continue
        out.append(inst.operation, qs, [circ.find_bit(b).index for b in inst.clbits])
    return out


def strip_marks(circ):
    out = QuantumCircuit(circ.num_qubits, circ.num_clbits)
    out.global_phase = circ.global_phase
    for inst in circ.data:
        if inst.operation.name != "idlemark":
            out.append(inst.operation, [circ.find_bit(b).index for b in inst.qubits],
                       [circ.find_bit(b).index for b in inst.clbits])
    return out


def sample_bits_idle(sim, circuit, shots, initial_mps=None, noise=None, seed=None, n_traj=8, perm=None):
    """htq_hw.sim.sample_bits with the idle marks sampled per trajectory batch."""
    n = circuit.num_qubits
    rng = np.random.default_rng(seed)
    if noise is None:
        return _orig_sample(sim, strip_marks(circuit), shots, initial_mps, None, seed, n_traj, perm)
    batches = [int(shots) // n_traj + (1 if k < int(shots) % n_traj else 0) for k in range(n_traj)]
    rows = []
    for nb in batches:
        if nb <= 0:
            continue
        qc = QuantumCircuit(n, circuit.num_clbits)
        if initial_mps is not None:
            qc.set_matrix_product_state(SIM.pad_mps(initial_mps, n - len(initial_mps[0])))
        body = SIM.noise_transform(expand_marks(circuit, rng), noise[0], noise[1], noise[2])
        body = SIM.route_to_chain(body, perm, n)[0] if perm is not None else SIM._aer_ready(body)
        qc.compose(body, inplace=True)
        mem = sim.run(qc, shots=nb, memory=True, seed_simulator=int(rng.integers(2**31))).result().get_memory()
        rows.append(np.array([[int(ch) for ch in s[::-1]] for s in mem], dtype=np.uint8))
    return np.concatenate(rows, axis=0)


_orig_sample = SIM.sample_bits
SIM.sample_bits = sample_bits_idle

specs = CP.preset_specs(PRESET)
if TIMES is not None:
    specs = [s for s in specs if s.t == 0.0 or s.t in TIMES]
print(f"{len(specs)} pubs, {SHOTS} shots each, {NTRAJ} trajectories, p2={P2} p1={P1}", flush=True)
res = SIM.rehearse(be, lat, {CARD: card}, emb, specs, {s.name: SHOTS for s in specs},
                   str(C.CARD_DIR / "{card}" / "ideal_{family}.npz"), OUT, basis="cz",
                   noise=(P2, P1), n_traj=NTRAJ, threads=4, tag=f"j1traj-{PRESET}",
                   log=lambda m: print(m, flush=True))
print("done", res if isinstance(res, str) else "", flush=True)
