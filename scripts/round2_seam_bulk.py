"""Round-2 review item TD-18: is the seam hop's transpiled cost "one bulk
hop's worth"?

scripts/reanalysis_seam_cost.py and scripts/reanalysis_seam_layout.py measure
the seam cost as (full step) - (step without the seam bond).  This script
applies the identical controlled difference to every ODD bulk bond (the seam
bond N_s - 1 = 49 is odd, so it is applied once per second-order step, like
every other odd bond), under the same two layouts:

  recovered : the layout stored in data/reanalysis_seam_layout.json (the
              deterministic recipe of the submitted jobs, rerun against
              FakeKingston; the device layout of the jobs was not recorded)
  ring      : the closed-cycle embedding of htq_hw/target.py

and optimization level 1, seed 7, as in the reanalysis scripts.  It also
reruns the open-path contrast (path layout, seam endpoints at the two ends).

Reads data/reanalysis_seam_layout.json; writes data/round2_seam_bulk.json.

Run under both interpreters; results are stored per Qiskit version:

  PYTHONPATH=. .venv/bin/python scripts/round2_seam_bulk.py     (Qiskit 2.5.0)
  PYTHONPATH=. python3 scripts/round2_seam_bulk.py              (Qiskit 2.4.1)
"""
import json
import os
import sys

import numpy as np
from qiskit import QuantumCircuit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from htensor import Z2Lattice                                     # noqa: E402
from htensor import trotter                                       # noqa: E402
from htq_hw.target import (Graph, ring_embeddings, transpile_isa,  # noqa: E402
                           count_2q, depth_2q)
from reanalysis_seam_cost import (M0, G2, ETA, DT, NS, CENTER, SEED,  # noqa
                                  NQ, NTOT, long_path, dist)

lat = Z2Lattice(NS, pbc=True)


def step_circuit(skip_bond=None) -> QuantumCircuit:
    """htensor/trotter.py trotter_step with one bond optionally dropped
    (same layer order and angles as reanalysis_seam_cost.step_circuit)."""
    qc = QuantumCircuit(NTOT)
    sub = QuantumCircuit(NQ)

    def hops(parity, frac):
        for b in lat.bonds:
            if b % 2 != parity or b == skip_bond:
                continue
            s = trotter.seam_sign(lat) if lat.is_seam(b) else 1
            trotter._hop(sub, lat, b, s * ETA * frac / 4)

    trotter._single_qubit_layer(sub, lat, M0, G2, DT / 2)
    hops(0, DT / 2)
    hops(1, DT)
    hops(0, DT / 2)
    trotter._single_qubit_layer(sub, lat, M0, G2, DT / 2)
    qc.compose(sub, range(NQ), inplace=True)
    return qc


def main():
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    be = FakeKingston()
    g = Graph.from_backend(be)
    seam = [b for b in lat.bonds if lat.is_seam(b)]
    assert seam == [NS - 1], seam
    odd_bulk = [b for b in lat.bonds if b % 2 == 1 and not lat.is_seam(b)]
    full = step_circuit(None)
    one_hop_logical = count_2q(full) - count_2q(step_circuit(seam[0]))
    print(f"logical step: {count_2q(full)} two-qubit ops; one odd hop = "
          f"{one_hop_logical}; hops per step = "
          f"{sum(2 if b % 2 == 0 else 1 for b in lat.bonds)}")

    stored = json.load(open("data/reanalysis_seam_layout.json"))["layout"]
    layouts = {"recovered": stored}
    # the same recipe (scripts/reanalysis_seam_layout.py: base = prep +
    # insertion gadget at O3, seed 7, no initial layout; segments at O1 on
    # the base's final layout) re-derived under THIS Qiskit version
    import time
    from qiskit.transpiler.preset_passmanagers import \
        generate_preset_pass_manager
    import ibm_hardware as IH
    t0 = time.time()
    base, _segs, _meta = IH.t3_segments(lat, IH.build_prep(lat))
    isa_A = generate_preset_pass_manager(
        backend=be, optimization_level=3, seed_transpiler=7).run(base)
    fl = list(isa_A.layout.final_index_layout())
    layouts["recovered_this_version"] = fl
    n_adj = sum(1 for i in range(NQ)
                if dist(g, fl[i], fl[(i + 1) % NQ]) == 1)
    print(f"layout re-derived under this Qiskit in {time.time()-t0:.0f}s: "
          f"identical to stored = {fl == stored}; {n_adj}/{NQ} consecutive "
          f"wire pairs device-adjacent; base {count_2q(isa_A)} 2q, "
          f"2q-depth {depth_2q(isa_A)}")
    embs = ring_embeddings(g, NS, CENTER, max_cycles=1, max_embeddings=1)
    if embs:
        layouts["ring"] = list(embs[0].layout)
    p = long_path(g, NQ)
    if len(p) >= NQ:
        p = p[:NQ]
        anc = next((v for v in g.neighbors(p[2 * CENTER]) if v not in set(p)),
                   None)
        if anc is None:
            anc = next(v for v in range(g.n) if v not in set(p))
        layouts["path"] = p + [anc]

    res = {}
    for name, lay in layouts.items():
        d_seam = dist(g, lay[NQ - 1], lay[0])

        def cost(qc):
            isa, _f, _s = transpile_isa(qc, be, initial_layout=lay,
                                        opt_level=1, seed=SEED)
            return dict(n2q=count_2q(isa), d2q=depth_2q(isa),
                        depth=isa.depth())

        cf = cost(full)
        cs = cost(step_circuit(seam[0]))
        seam_cost = {k: cf[k] - cs[k] for k in cf}
        bulk = []
        for b in odd_bulk:
            cb = cost(step_circuit(b))
            bulk.append(dict(bond=b, **{k: cf[k] - cb[k] for k in cf}))
        n2 = np.array([r["n2q"] for r in bulk])
        d2 = np.array([r["d2q"] for r in bulk])
        res[name] = dict(
            full=cf, seam=seam_cost, seam_device_distance=d_seam,
            bulk_odd=bulk,
            bulk_n2q=dict(mean=float(n2.mean()), std=float(n2.std(ddof=1)),
                          min=int(n2.min()), max=int(n2.max()),
                          median=float(np.median(n2))),
            bulk_d2q=dict(mean=float(d2.mean()), std=float(d2.std(ddof=1)),
                          min=int(d2.min()), max=int(d2.max()),
                          median=float(np.median(d2))),
            seam_frac_of_step_2q=seam_cost["n2q"] / cf["n2q"])
        print(f"\n{name}: full step {cf['n2q']} 2q, 2q-depth {cf['d2q']}; "
              f"seam wires at device distance {d_seam}")
        print(f"  SEAM hop     : {seam_cost['n2q']:+d} 2q, "
              f"{seam_cost['d2q']:+d} 2q-depth, {seam_cost['depth']:+d} depth"
              f"  ({seam_cost['n2q']/cf['n2q']:.1%} of the step's 2q gates)")
        print(f"  bulk odd hops ({len(bulk)}): 2q mean {n2.mean():.1f} "
              f"+- {n2.std(ddof=1):.1f} (sample sd), median "
              f"{np.median(n2):.0f}, range [{n2.min()}, {n2.max()}];  "
              f"2q-depth mean {d2.mean():+.1f} +- {d2.std(ddof=1):.1f}, "
              f"median {np.median(d2):+.0f}, range [{d2.min()}, {d2.max()}]")
    # one entry per transpiler version: the routing, and so every number
    # here, depends on the installed Qiskit (the repository's .venv has
    # 2.5.0; the system interpreter that produced
    # data/reanalysis_seam_{cost,layout}.json has 2.4.1)
    import qiskit
    out = "data/round2_seam_bulk.json"
    allres = json.load(open(out)) if os.path.exists(out) else {}
    if "recovered" in allres:            # first-draft flat format
        allres = {}
    res["recovered_this_version"]["layout"] = fl
    res["recovered_this_version"]["identical_to_stored"] = (fl == stored)
    res["recovered_this_version"]["n_adjacent"] = n_adj
    allres[f"qiskit-{qiskit.__version__}"] = res
    json.dump(allres, open(out, "w"), indent=1)
    print(f"\nwrote {out} [qiskit-{qiskit.__version__}]")


if __name__ == "__main__":
    sys.exit(main())
