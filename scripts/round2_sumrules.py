"""Round-2 review items E4 / E5: which sum-rule statements are supported.

Part A (exact diagonalization, N_s = 12, production couplings; same
construction as scripts/duality.py, which is not rerun because it overwrites
data/duality_sumrules.npz): spectral moments mu_0, mu_1 of J0(q) on the
vacuum at q = 2 pi j / N_x, the f-sum commutator, and the share of mu_0 and
mu_1 carried by
   - the duality.py "one-meson" energy window (M - 0.05, M + 0.4),
   - branch 1, E1(q), and the folded branch 2, E2(q) = E_{M'}(q), separately
     (the two lowest levels at T2 momentum q; at q = pi the S-doublet),
   - everything above both branches.
Two Fourier conventions for the density are evaluated:
   "cell": sum_n e^{i q (n // 2)} J0(n), both staggered sites of a unit cell
           at the same position (scripts/duality.py; the source of the
           paper's 54% and 99.9%);
   "site": sum_n e^{i q n / 2} J0(n), staggered site n at x = n/2, the
           convention of the measured tensor (scripts/kubo_conductivity.py:
           x = (n - vc)/2).  Here q runs over 2 pi j / N_x, j = 1..N_x, i.e.
           fine momentum p = q/2 up to pi.
Volumes above N_s = 12 use Lanczos for the lowest levels (the shares of the
levels below 2M and the exact mu_0 = ||J0(q)|vac>||^2 need no full spectrum).

Part B (measured tensor, N_s = 50 MPS data data/w00_vac_ns50.npz; same calls
as scripts/kubo_conductivity.py, which is not rerun because it overwrites
data/sigma_vac_ns50.*): zeroth-moment closure int dq0/2pi W00 against the
windowed t = 0 correlator of the same data set, at q1 = 2 pi {1,2,3}/25.

Writes data/round2_sumrules.json.

  PYTHONPATH=. .venv/bin/python scripts/round2_sumrules.py [ns ...]
"""
import json
import sys

import numpy as np

from htensor import Z2Lattice, analysis
from htensor import hamiltonian as ham
from htensor.gaugefixed import PhysicalBasis
from htensor.pauli import pauli_sum

M0, G2, ETA = 0.7, 1.1, 1.3
vols = [int(a) for a in sys.argv[1:]] or [12]
out = {"ed": {}, "measured": {}}

for ns in vols:
    lat = Z2Lattice(ns, pbc=True)
    basis = PhysicalBasis(lat)
    sel = np.flatnonzero(basis.q == 0)
    H = basis.matrix(ham.build_hamiltonian(lat, M0, G2, ETA), sub=sel).real
    dense = len(sel) <= 2000
    if dense:
        w, v = np.linalg.eigh(H.toarray())
    else:
        import scipy.sparse.linalg as spla
        w, v = spla.eigsh(H.tocsc(), k=80, which="SA", tol=1e-12)
        o = np.argsort(w)
        w, v = w[o], v[:, o]
    E0, gs = w[0], v[:, 0]
    dE = w - E0
    M = dE[1]
    print(f"\nED ns={ns} (N_x={lat.nx}): {len(sel)} Q=0 states, M = {M:.7f}")

    def J0q(q, conv):
        n = lat.n_qubits
        terms = []
        for vv in range(lat.ns):
            pos = vv // 2 if conv == "cell" else vv / 2
            ph = np.exp(1j * q * pos)
            terms.append(({}, ph * 0.5 * (-1) ** vv))
            terms.append(({lat.site_qubit(vv): "Z"}, -ph * 0.5))
        return basis.matrix(pauli_sum(n, terms), sub=sel)

    rows = []
    jobs = [("cell", j) for j in range(1, lat.nx // 2 + 1)] \
        + [("site", j) for j in range(1, lat.nx + 1)]
    for conv, j in jobs:
        q = 2 * np.pi * j / lat.nx
        Jq = J0q(q, conv)
        psi = Jq @ gs
        amp2 = np.abs(v.conj().T @ psi) ** 2
        # exact moments from ground-state expectation values (no spectrum)
        mu0 = float(np.real(psi.conj() @ psi))
        mu1 = float(np.real(psi.conj() @ (H @ psi)) - E0 * mu0)
        if dense:
            assert abs(amp2.sum() - mu0) < 1e-10
            assert abs((amp2 * dE).sum() - mu1) < 1e-9
        comm = Jq.conj().T @ (H @ Jq) - 0.5 * (Jq.conj().T @ Jq @ H
                                               + H @ Jq.conj().T @ Jq)
        fsum = float(np.real(gs.conj() @ (comm @ gs)))
        win = (dE > M - 0.05) & (dE < M + 0.4)          # duality.py window
        # levels with weight, below 2M, in energy order: branch 1, branch 2
        carry = np.flatnonzero((amp2 > 1e-12 * mu0) & (dE > 0.1)
                               & (dE < 2 * M - 1e-6))
        # group degenerate levels (the +-q partner has zero weight for J0(q);
        # the q = pi doublet is one cluster)
        clusters = []
        for i in carry:
            if clusters and abs(dE[i] - dE[clusters[-1][-1]]) < 1e-6:
                clusters[-1].append(i)
            else:
                clusters.append([i])
        cl = [(float(dE[c[0]]), float(amp2[c].sum() / mu0),
               float((amp2[c] * dE[c]).sum() / mu1)) for c in clusters]
        below = float(amp2[(dE > 0.1) & (dE < 2 * M - 1e-6)].sum() / mu0)
        # disconnected piece |<vac|J0(q)|vac>|^2 (nonzero only for the
        # staggered density, "site" convention at q = 2 pi)
        vac = float(abs(np.vdot(gs, psi)) ** 2 / mu0)
        row = dict(conv=conv, q=q, mu0=float(mu0), mu1=float(mu1), fsum_commutator=fsum,
                   mu1_minus_commutator=float(mu1 - fsum),
                   window_frac_mu0=float(amp2[win].sum() / mu0),
                   window_frac_mu1=float((amp2[win] * dE[win]).sum() / mu1),
                   levels_below_2M=cl, frac_mu0_below_2M=below,
                   frac_mu0_vacuum=vac,
                   frac_mu0_above_2M=float(1 - below - vac))
        rows.append(row)
        print(f"  [{conv}] q = {q:.4f} ({j}*2pi/{lat.nx}):  mu0 = {mu0:.6f}  "
              f"mu1 = {mu1:.6f}  commutator = {fsum:.6f}  "
              f"(diff {mu1 - fsum:+.1e})")
        print(f"     duality.py window (M-0.05, M+0.4): {row['window_frac_mu0']:.4%} "
              f"of mu0, {row['window_frac_mu1']:.4%} of mu1")
        for e, f0, f1 in cl:
            print(f"     level E = {e:.6f}: {f0:.4%} of mu0, {f1:.4%} of mu1")
        print(f"     all levels below 2M: {below:.4%} of mu0; "
              f"above 2M: {1 - below - vac:.4%}; vacuum: {vac:.4%}")
    out["ed"][str(ns)] = dict(M=float(M), dim=int(len(sel)), dense=dense,
                              rows=rows)

# ---------------------------------------------------------------- Part B
d = np.load("data/w00_vac_ns50.npz")
ns, vc = int(d["ns"]), int(d["vc"])
lat = Z2Lattice(ns, pbc=True)
times = d["times"]
c_conn = analysis.subtract(d["corr"], None, d["probe_1pt"],
                           complex(d["insert_1pt"]))
x = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)
grid = analysis.CorrelatorGrid(times, x, c_conn)
t_full, c_full = analysis.complete_time(grid)
ks = np.array([1, 2, 3])
q1 = 2 * np.pi * ks / lat.nx
sigma_t, sigma_x = times[-1] / 3.0, lat.nx / 6.0
q0_full = np.arange(-8.0, 8.001, 0.02)
Wf = analysis.windowed_ft(t_full, x, c_full, q0_full, q1, sigma_t, sigma_x)
lhs = np.trapezoid(Wf.real, q0_full, axis=0) / (2 * np.pi)
dx = 0.5
rhs = np.array([np.sum(dx * np.exp(-1j * q * x)
                       * np.exp(-x**2 / (2 * sigma_x**2)) * c_conn[0]).real
                for q in q1])
print(f"\nmeasured tensor, N_s = {ns}: times {times[0]}..{times[-1]} "
      f"({len(times)} slices), q1 = 2 pi j / {lat.nx}, j = {ks.tolist()}")
print("zeroth moment  int dq0/2pi W00  vs  windowed t=0 correlator "
      "(same data set):")
for j, q in enumerate(q1):
    print(f"  q1 = {q:.4f} (qhat = {2*np.sin(q/4):.4f}):  {lhs[j]:+.6f}  vs  "
          f"{rhs[j]:+.6f}   ratio {lhs[j]/rhs[j]:.5f}  "
          f"(dev {abs(lhs[j]/rhs[j]-1):.2%})")
out["measured"] = dict(ns=ns, nx=lat.nx, q1=q1.tolist(),
                       qhat=(2 * np.sin(q1 / 4)).tolist(),
                       lhs=lhs.tolist(), rhs=rhs.tolist(),
                       ratio=(lhs / rhs).tolist(),
                       max_dev=float(np.abs(lhs / rhs - 1).max()),
                       n_times=int(len(times)), t_max=float(times[-1]))
json.dump(out, open("data/round2_sumrules.json", "w"), indent=1)
print("\nwrote data/round2_sumrules.json")
