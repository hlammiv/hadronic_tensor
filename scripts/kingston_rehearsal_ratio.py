"""Calibrated-over-ideal ratio at the insertion site from htq_hw rehearsal bits (2026-12-19).

For each time t > 0:  R(t) = [sx_phys(t) / sx_mirror(t)] * [sx_ideal(0) / sx_ideal(t)],
the quantity the paper quotes for ibm_kingston (0.92 at one step, 0.72 to 0.79 at two to six).
kappa(t) = sx_mirror(t) / sx_ideal(0).  sx = <X_anc Z_x0> from htq_hw.analyze.estimate_probes.
Errors: delete-one jackknife over the noise-trajectory batches (shots are split into n_traj
contiguous batches, one Pauli trajectory each), so they include trajectory sampling.

  PYTHONPATH=. python scripts/kingston_rehearsal_ratio.py NOISY_BITS IDEAL_GRID NS CENTER N_TRAJ [OUT.json]

IDEAL_GRID is the card's ideal_j0.npz (exact MPS values, s_ideal = <X_anc B_x0> - id_b <X_anc>).
"""
import json
import sys

import numpy as np

from htq_hw.analyze import estimate_probes, IdealGrid
from htq_hw.model import Lattice
from htq_hw import ETA

noisy, ideal, ns, x0, ntraj = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
lat = Lattice(ns)
dn, grid = np.load(noisy, allow_pickle=True), IdealGrid(ideal, expect_ns=ns)


def sx(bits):
    return float(estimate_probes(bits, lat, "Z", ETA)["sx"][x0])


def batches(bits):
    n = len(bits)
    sizes = [n // ntraj + (1 if k < n % ntraj else 0) for k in range(ntraj)]
    edges = np.cumsum([0] + sizes)
    return [bits[edges[k]:edges[k + 1]] for k in range(ntraj)]


def name(kind, t, mirror):
    pre = [k for k in dn.files if ":" in k][0].split(":")[0]
    return f"{pre}:{kind}_{'m' if mirror else 't'}{t:.1f}_Z"


times = sorted({float(k.split("_t")[-1][:-2]) for k in dn.files if ":j0_t" in k})
sx0 = float(grid.sx_ideal0("J0")[x0])
out = {"noisy": noisy, "ideal": ideal, "ns": ns, "center": x0, "n_traj": ntraj, "sx_ideal0": sx0, "rows": []}
for t in times:
    if t == 0:
        continue
    sxi = float(grid.s_ideal("X", t, "J0")[x0])
    P, M = batches(dn[name("j0", t, False)]), batches(dn[name("j0", t, True)])
    def est(drop=None):
        keep = [k for k in range(ntraj) if k != drop]
        p = sx(np.concatenate([P[k] for k in keep])); m = sx(np.concatenate([M[k] for k in keep]))
        return p / m * sx0 / sxi, m / sx0
    R, kap = est()
    jk = np.array([est(k) for k in range(ntraj)])
    err = np.sqrt((ntraj - 1) / ntraj * ((jk - jk.mean(0)) ** 2).sum(0))
    out["rows"].append(dict(t=t, R=R, R_err=float(err[0]), kappa=kap, kappa_err=float(err[1]), sx_ideal=sxi,
                            shots=int(len(dn[name("j0", t, False)]))))
    print(f"t={t:.1f}: kappa(x0) = {kap:.3f} +- {err[1]:.3f}   calibrated/ideal R = {R:.3f} +- {err[0]:.3f}   (ideal sx {sxi:+.4f})")
if len(sys.argv) > 6:
    json.dump(out, open(sys.argv[6], "w"), indent=1)
