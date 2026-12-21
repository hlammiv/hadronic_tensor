"""Round 3, item 18: which transpiler reproduces the submitted circuits?

data/hw/gate_audit.json holds gate counts of the ISA circuits that were
actually submitted (fetched from IBM by scripts/hw_gate_audit.py):

  tier 1 / S(q) 'prep' (preparation only)   1024 CZ, two-qubit depth 149
  base  (prep + J0 Hadamard gadget, t0.0)    1064 CZ, two-qubit depth 149
  t0.5  (base + 1 Trotter step)              1964 CZ, two-qubit depth 171
  t1.0  (base + 2 steps)                     2714 CZ, two-qubit depth 193
  t2.0  (base + 4 steps)                     4232 CZ, two-qubit depth 249

This script reruns the submission recipe of scripts/ibm_hardware.py
(isa_transpile for tier 1: optimization_level 3, seed_transpiler 7, no
initial layout; t3_transpile for tier 3: base at O3 seed 7, segments at O1
seed 7 on the base's final layout) against the fake Heron r2 backends under
the interpreter it is run with, and compares with those five fingerprints.
It then requotes the seam cost (full step minus step without the seam bond,
and the same difference for every odd bulk bond) on the layout this version
derives.

Run under both interpreters; results are stored per Qiskit version:

  PYTHONPATH=. .venv/bin/python scripts/round3_transpile_fingerprint.py   (2.5.0)
  PYTHONPATH=. python3 scripts/round3_transpile_fingerprint.py            (2.4.1)

Output: data/round3_transpile_fingerprint.json
"""
import json
import os
import sys
import time

import numpy as np
import qiskit
import qiskit_ibm_runtime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ibm_hardware as IH                                       # noqa: E402
from htensor import Z2Lattice                                   # noqa: E402
from htq_hw.target import (Graph, transpile_isa, count_2q,      # noqa: E402
                           depth_2q)
from reanalysis_seam_cost import NQ, SEED, dist                 # noqa: E402
from round2_seam_bulk import step_circuit                       # noqa: E402

T0 = time.time()
AUDIT = {"prep": (1024, 149), "t0.0": (1064, 149), "t0.5": (1964, 171),
         "t1.0": (2714, 193), "t2.0": (4232, 249)}


def log(m):
    print(f"[{time.time()-T0:5.0f}s] {m}", flush=True)


def stats(qc):
    ops = {k: int(v) for k, v in qc.count_ops().items()}
    return dict(n2q=count_2q(qc), d2q=depth_2q(qc), depth=qc.depth(), ops=ops)


def main():
    from qiskit_ibm_runtime import fake_provider as fp
    lat = Z2Lattice(50, pbc=True)
    prep = IH.build_prep(lat)
    res = {"qiskit": qiskit.__version__,
           "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
           "audit_targets": AUDIT}

    # ---- tier 1: preparation only, O3, seed 7, no initial layout
    res["tier1_prep"] = {}
    for name in ("FakeKingston", "FakeFez", "FakeMarrakesh"):
        be = getattr(fp, name)()
        isa = IH.isa_transpile([prep], be)[0]
        s = stats(isa)
        s["match_audit"] = (s["n2q"], s["d2q"]) == AUDIT["prep"]
        res["tier1_prep"][name] = s
        log(f"tier-1 prep on {name}: {s['n2q']} 2q, 2q-depth {s['d2q']}, "
            f"depth {s['depth']}  (audit 1024, 149)  ops {s['ops']}")

    # ---- other seeds and levels on FakeKingston, to see how specific the
    # fingerprint is
    from qiskit.transpiler.preset_passmanagers import \
        generate_preset_pass_manager
    be = fp.FakeKingston()
    res["tier1_variants"] = {}
    for lvl, seed in ((3, 0), (3, 1), (3, 42), (2, 7), (1, 7)):
        pm = generate_preset_pass_manager(backend=be, optimization_level=lvl,
                                          seed_transpiler=seed)
        s = stats(pm.run(prep))
        res["tier1_variants"][f"O{lvl}_seed{seed}"] = dict(
            n2q=s["n2q"], d2q=s["d2q"], depth=s["depth"])
        log(f"  variant O{lvl} seed {seed}: {s['n2q']} 2q, 2q-depth {s['d2q']}")

    # ---- tier 3: stitched circuits
    base, segs, _meta = IH.t3_segments(lat, prep)
    isa3 = IH.t3_transpile(base, segs, be)
    res["tier3"] = {}
    fl = None
    for name, t, tc, layout in isa3:
        s = stats(tc)
        if name in AUDIT:
            s["audit"] = AUDIT[name]
            s["match_audit"] = (s["n2q"], s["d2q"]) == AUDIT[name]
        res["tier3"][name] = s
        if name == "t0.0":
            fl = list(tc.layout.final_index_layout())
        log(f"tier-3 {name}: {s['n2q']} 2q, 2q-depth {s['d2q']}"
            f"  (audit {AUDIT.get(name)})")

    # ---- layout and seam cost under this version
    g = Graph.from_backend(be)
    n_adj = sum(1 for i in range(NQ) if dist(g, fl[i], fl[(i + 1) % NQ]) == 1)
    res["layout"] = dict(final_index_layout=fl, n_adjacent=n_adj,
                         seam_device_distance=dist(g, fl[NQ - 1], fl[0]))
    try:
        r2 = json.load(open("data/round2_seam_bulk.json"))
        key = f"qiskit-{qiskit.__version__}"
        if key in r2:
            res["layout"]["identical_to_round2_recovered_this_version"] = (
                fl == r2[key]["recovered_this_version"]["layout"])
    except Exception as e:                                  # noqa: BLE001
        res["layout"]["round2_compare_error"] = repr(e)

    def cost(qc):
        isa, _f, _s = transpile_isa(qc, be, initial_layout=fl, opt_level=1,
                                    seed=SEED)
        return dict(n2q=count_2q(isa), d2q=depth_2q(isa), depth=isa.depth())

    seam_bond = lat.ns - 1
    cf = cost(step_circuit(None))
    cs = cost(step_circuit(seam_bond))
    seam = {k: cf[k] - cs[k] for k in cf}
    bulk = []
    for b in [b for b in lat.bonds if b % 2 == 1 and b != seam_bond]:
        cb = cost(step_circuit(b))
        bulk.append(dict(bond=b, **{k: cf[k] - cb[k] for k in cf}))
    n2 = np.array([r["n2q"] for r in bulk])
    d2 = np.array([r["d2q"] for r in bulk])
    res["seam"] = dict(
        full_step=cf, seam=seam, bulk_odd=bulk,
        bulk_n2q=dict(mean=float(n2.mean()), std=float(n2.std(ddof=1)),
                      min=int(n2.min()), max=int(n2.max())),
        bulk_d2q=dict(mean=float(d2.mean()), std=float(d2.std(ddof=1)),
                      min=int(d2.min()), max=int(d2.max())),
        seam_frac_of_step_2q=seam["n2q"] / cf["n2q"])
    log(f"seam on this version's layout: {seam['n2q']:+d} 2q, "
        f"{seam['d2q']:+d} 2q-depth; bulk odd hop {n2.mean():.1f} +- "
        f"{n2.std(ddof=1):.1f} [{n2.min()}, {n2.max()}], 2q-depth "
        f"{d2.mean():+.1f} +- {d2.std(ddof=1):.1f}; full step {cf['n2q']}")

    out = "data/round3_transpile_fingerprint.json"
    allres = json.load(open(out)) if os.path.exists(out) else {}
    allres[f"qiskit-{qiskit.__version__}"] = res
    json.dump(allres, open(out, "w"), indent=1)
    log(f"wrote {out} [qiskit-{qiskit.__version__}]")


if __name__ == "__main__":
    sys.exit(main())
