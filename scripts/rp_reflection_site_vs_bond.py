"""Is the 13% reflection residual of the rest packet a preparation effect or geometry?
(referee item R1-08, Dec 2026)

The packet is centred on the bond (c, c+1) and the current is inserted at site c.
For the exact target packet and for the prepared (circuit) packet, at N_s = NS in
the gauge-fixed basis with exact evolution, this prints and stores

  * the charge density minus the vacuum at t = 0: asymmetry under reflection about
    site c, and about the bond (c, c+1) with the sign of charge conjugation (odd),
    each as the norm of the mismatch over the norm of the profile;
  * the raw correlator C00_c(n, t) = <J0(n, t) J0(c)>, t = 0 ... 8 in steps of 0.5:
    reflection about the insertion site, max |C_c(n,t) - C_c(2c-n,t)| / max |C|
    (the norm of the paper's 13%), and reflection about the bond, which moves the
    insertion to c+1: max |C_c(n,t) - C_{c+1}(2c+1-n,t)| / max |C|.

With stored N_s = 50 files as further arguments it adds the density test and the
site-reflection residual of the stored correlator (one insertion site is stored).

  PYTHONPATH=. .venv/bin/python scripts/rp_reflection_site_vs_bond.py NS OUT.json [FILE.npz ...]
"""
import json
import os
import sys

import numpy as np

from htensor import Z2Lattice
from htensor import gf_engine as gf

NS, OUT = int(sys.argv[1]), sys.argv[2]
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; not overwriting")
M0, G2, ETA = 0.7, 1.1, 1.3
lat = Z2Lattice(NS, pbc=True)
sp = gf.GFSpace(lat)
Hop = gf.GFHamiltonian(sp, M0, G2, ETA)
eye = np.eye(sp.dim, dtype=complex)
Hd = np.stack([Hop.apply(eye[:, j]) for j in range(sp.dim)], axis=1)
EV, V = np.linalg.eigh(Hd)
C0 = 4 if NS == 10 else 2 * (NS // 4)
J0 = 0.5 * ((-1.0) ** np.arange(NS)[:, None] - sp.zs.astype(float))
TIMES = np.arange(0.0, 8.01, 0.5)
vac_ex = V[:, 0].copy()
vac_prep = gf.gf_vacuum_state(sp, np.load("data/w00_vac_ns50.npz")["thetas"])
band = gf.gf_band(sp, M0, G2, ETA)


def corr(psi, c):
    a, b = V.conj().T @ psi, V.conj().T @ (J0[c] * psi)
    out = np.empty((len(TIMES), NS), complex)
    for i, t in enumerate(TIMES):
        ph = np.exp(-1j * EV * t)
        out[i] = J0 @ ((V @ (ph * a)).conj() * (V @ (ph * b)))
    return out


def density_tests(rho, c, ns, half):
    k = np.arange(1, half + 1)
    nrm = float(np.linalg.norm(rho[(c + np.arange(-half, half + 2)) % ns]))
    return dict(
        about_site=float(np.linalg.norm(rho[(c + k) % ns] - rho[(c - k) % ns]) / nrm),
        about_bond_even=float(np.linalg.norm(rho[(c + k) % ns] - rho[(c - k + 1) % ns]) / nrm),
        about_bond_odd=float(np.linalg.norm(rho[(c + k) % ns] + rho[(c - k + 1) % ns]) / nrm))


res = {"ns": NS, "insertion_site": C0, "packet_bond": [C0, C0 + 1]}
n = np.arange(NS)
for tag, k0 in (("rest", 0.0), ("boosted", 2 * np.pi / 5)):
    mix = gf.gf_optimize_interpolator(sp, band, k0=k0, sigma_x=0.75, x0=C0 // 2)
    tgt, _ = gf.gf_packet_target(sp, band, k0, 0.75, x0=C0 // 2, mix=mix["mix"])
    z = np.load(f"data/wp10reg_params_k{'0.00' if tag == 'rest' else '1.26'}_L3.npz", allow_pickle=True)
    prep = gf.GFEngine(sp, C0, int(z["L"]), offsets=[int(o) for o in z["offsets"]]).state(vac_prep, z["vec"])
    for name, psi, vac in (("target", tgt, vac_ex), ("prepared", prep, vac_prep)):
        rho = (J0 @ (np.abs(psi) ** 2) - J0 @ (np.abs(vac) ** 2)).real
        Cc, Cc1 = corr(psi, C0), corr(psi, C0 + 1)
        s = np.abs(Cc).max()
        r = density_tests(rho, C0, NS, NS // 2 - 1)
        r["C00_about_site_max"] = float(np.abs(Cc - Cc[:, (2 * C0 - n) % NS]).max() / s)
        r["C00_about_bond_max"] = float(np.abs(Cc - Cc1[:, (2 * C0 + 1 - n) % NS]).max() / s)
        # the other neighbouring bond, as a control
        Cm1 = corr(psi, C0 - 1)
        r["C00_about_other_bond_max"] = float(np.abs(Cc - Cm1[:, (2 * C0 - 1 - n) % NS]).max() / s)
        res[f"{tag}_{name}"] = r
        print(f"N_s = {NS} {tag:7s} {name:8s}: density about site {r['about_site']:.3f}, about bond odd "
              f"{r['about_bond_odd']:.4f} (even {r['about_bond_even']:.3f}); C00 about site "
              f"{r['C00_about_site_max']:.4f}, about bond {r['C00_about_bond_max']:.2e}, "
              f"about the other bond {r['C00_about_other_bond_max']:.3f}")

for path in sys.argv[3:]:
    d = np.load(path)
    ns, vc = int(d["ns"]), int(d["center"])
    rho = (d["one_pt_wp"][0, :ns] - d["one_pt_vac"][0, :ns]).real
    r = density_tests(rho, vc, ns, 12)
    C = d["corr_wp"][:, :ns]
    m = np.arange(ns)
    r["C00_about_site_max"] = float(np.abs(C - C[:, (2 * vc - m) % ns]).max() / np.abs(C).max())
    r["insertion_site"] = vc
    res[path] = r
    print(f"{path}: density about site {r['about_site']:.3f}, about bond odd {r['about_bond_odd']:.4f} "
          f"(even {r['about_bond_even']:.3f}); C00 about site {r['C00_about_site_max']:.4f}")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
