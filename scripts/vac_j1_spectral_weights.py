"""Which states does the vacuum current correlator see?  Exact spectral decomposition
    C11(q, t) = sum_n |<n| J1(q) |Omega>|^2 e^{-i (E_n - E_0) t}
at (m0, g2, eta) = (0.7, 1.1, 1.3), by Lanczos on J1(q)|Omega> with full reorthogonalization
(Ritz weights converge from the bottom of the spectrum; tiny weights at high energy are
approximate).  J1(q) = sum_b e^{-i q (b + 1/2)} J1_b, q per staggered site, q1 = 2q.

usage: PYTHONPATH=. python scripts/vac_j1_spectral_weights.py NS [NSTEP]
"""
import sys

import numpy as np

from htensor import exact as ex
from htensor import hamiltonian as ham
from htensor.currents import bond_current
from htensor.lattice import Z2Lattice

NS = int(sys.argv[1])
NSTEP = int(sys.argv[2]) if len(sys.argv) > 2 else 120
M0, G2, ETA = 0.7, 1.1, 1.3

lat = Z2Lattice(NS)
E, V = ex.lowest_physical_states(lat, M0, G2, ETA, k=1)
E0, om = E[0], V[:, 0]
H = ex.to_sparse(ham.build_hamiltonian(lat, M0, G2, ETA)).tocsr()
J = [ex.to_sparse(bond_current(lat, b, ETA)).tocsr() for b in range(NS)]
Jom = [j @ om for j in J]


def lanczos(v):
    nrm = np.linalg.norm(v)
    Q = [v / nrm]
    a, b = [], []
    for k in range(NSTEP):
        w = H @ Q[-1]
        a.append(np.vdot(Q[-1], w).real)
        for q in Q:                                    # full reorthogonalization
            w = w - np.vdot(q, w) * q
        bk = np.linalg.norm(w)
        if bk < 1e-10:
            break
        b.append(bk)
        Q.append(w / bk)
    n = len(a)
    T = np.diag(a) + np.diag(b[:n - 1], 1) + np.diag(b[:n - 1], -1)
    ev, U = np.linalg.eigh(T)
    return ev - E0, nrm ** 2 * U[0] ** 2


print(f"N_s = {NS}: E0 = {E0:.6f}")
for m in range(NS // 2 + 1):
    q = 2 * np.pi * m / NS
    v = sum(np.exp(-1j * q * (b + 0.5)) * Jom[b] for b in range(NS))
    w, wt = lanczos(v)
    tot = wt.sum()
    keep = wt / tot > 1e-3
    order = np.argsort(w[keep])
    lines = ", ".join(f"{e:.3f} ({f * 100:.2f}%)" for e, f in zip(w[keep][order], (wt / tot)[keep][order]))
    print(f"  q1 = {2 * q:5.3f}:  {lines}")
