"""Round 3, item 9: is "Bloom-Gilman duality" the right analogy for the
one-line saturation of the vacuum sum rules?

Quark-hadron duality equates a hadronic sum (resonances, suitably averaged)
with the same quantity computed with free quarks.  The paper's statement is
about saturation: one meson band carries the moments mu_0(q), mu_1(q) of the
charge-density spectral function.  The test of a duality statement in this
model is therefore a comparison of the interacting response with the
free-fermion one, which is the same Hamiltonian at g^2 = 0 (the links then
carry no energy and the physical sector is a free staggered fermion with
periodic or antiperiodic boundary conditions).

For g^2 in (0, 0.3, 1.1) at the production m_0, eta and N_s = 12 this script
computes, for the site-resolved density J0(q) = sum_n e^{i q n/2} J0(n)
(the convention of the measured tensor) and for the unit-cell density,

   mu_0(q), mu_1(q), the centroid mu_1/mu_0, the rms width of the
   distribution, the energy interval that holds the central 98% of mu_0,
   the number of levels needed for 99% of mu_0, and the largest single-level
   share,

and the ratios of the interacting moments to the free ones.

  PYTHONPATH=. .venv/bin/python scripts/round3_lit_bounds_duality.py

Output: data/round3_lit_bounds_duality.json
"""
import json

import numpy as np

from htensor import Z2Lattice
from htensor import hamiltonian as ham
from htensor.gaugefixed import PhysicalBasis
from htensor.pauli import pauli_sum

M0, ETA = 0.7, 1.3
NS = 12
lat = Z2Lattice(NS, pbc=True)
basis = PhysicalBasis(lat)
sel = np.flatnonzero(basis.q == 0)
out = {"ns": NS, "m0": M0, "eta": ETA, "g2": {}}


def J0q(q, conv):
    n = lat.n_qubits
    terms = []
    for vv in range(lat.ns):
        pos = vv // 2 if conv == "cell" else vv / 2
        ph = np.exp(1j * q * pos)
        terms.append(({}, ph * 0.5 * (-1) ** vv))
        terms.append(({lat.site_qubit(vv): "Z"}, -ph * 0.5))
    return basis.matrix(pauli_sum(n, terms), sub=sel)


for g2 in (0.0, 0.3, 1.1):
    H = basis.matrix(ham.build_hamiltonian(lat, M0, g2, ETA), sub=sel).real
    w, v = np.linalg.eigh(H.toarray())
    dE = w - w[0]
    gs = v[:, 0]
    rec = {"E0": float(w[0]), "gap_to_first_excited": float(dE[1]),
           "ground_state_degeneracy_1e-9": int((dE < 1e-9).sum()), "rows": []}
    jobs = [("site", j) for j in range(1, lat.nx + 1)] + \
           [("cell", j) for j in range(1, lat.nx // 2 + 1)]
    for conv, j in jobs:
        q = 2 * np.pi * j / lat.nx
        psi = J0q(q, conv) @ gs
        amp2 = np.abs(v.conj().T @ psi) ** 2
        amp2[dE < 1e-9] = 0.0                       # connected part
        mu0 = float(amp2.sum())
        if mu0 < 1e-12:
            continue
        mu1 = float((amp2 * dE).sum())
        mu2 = float((amp2 * dE ** 2).sum())
        cen = mu1 / mu0
        wid = float(np.sqrt(max(mu2 / mu0 - cen ** 2, 0.0)))
        o = np.argsort(dE)
        cum = np.cumsum(amp2[o]) / mu0
        lo = float(dE[o][np.searchsorted(cum, 0.01)])
        hi = float(dE[o][np.searchsorted(cum, 0.99)])
        # cluster exactly degenerate levels before counting
        e_r = np.round(dE, 7)
        ue, inv = np.unique(e_r, return_inverse=True)
        wl = np.bincount(inv, weights=amp2) / mu0
        srt = np.sort(wl)[::-1]
        n99 = int(np.searchsorted(np.cumsum(srt), 0.99) + 1)
        rec["rows"].append(dict(conv=conv, j=j, q=float(q), mu0=mu0, mu1=mu1,
                                centroid=cen, rms_width=wid, e_lo_1pct=lo,
                                e_hi_99pct=hi, levels_for_99pct=n99,
                                largest_single_level_share=float(srt[0]),
                                energy_of_largest=float(ue[np.argmax(wl)])))
    out["g2"][f"{g2:g}"] = rec

free = {(r["conv"], r["j"]): r for r in out["g2"]["0"]["rows"]}
print(f"N_s = {NS}, m0 = {M0}, eta = {ETA}")
for g2 in ("0", "0.3", "1.1"):
    rec = out["g2"][g2]
    print(f"\ng2 = {g2}: E0 = {rec['E0']:.6f}, first gap {rec['gap_to_first_excited']:.4f}")
    for r in rec["rows"]:
        f = free[(r["conv"], r["j"])]
        r["mu0_over_free"] = r["mu0"] / f["mu0"]
        r["mu1_over_free"] = r["mu1"] / f["mu1"]
        r["centroid_minus_free"] = r["centroid"] - f["centroid"]
        print(f"  [{r['conv']}] q = {r['q']:.3f}: mu0 = {r['mu0']:.5f} ({r['mu0_over_free']:.3f} x free)"
              f"  mu1 = {r['mu1']:.5f} ({r['mu1_over_free']:.3f} x free)  centroid {r['centroid']:.4f}"
              f"  width {r['rms_width']:.4f}  98% in [{r['e_lo_1pct']:.3f}, {r['e_hi_99pct']:.3f}]"
              f"  levels for 99%: {r['levels_for_99pct']}  top share {r['largest_single_level_share']:.4f}"
              f" at E = {r['energy_of_largest']:.4f}")
json.dump(out, open("data/round3_lit_bounds_duality.json", "w"), indent=1)
print("\nwrote data/round3_lit_bounds_duality.json")
