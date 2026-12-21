"""Symmetry residuals of the stored N_s = 50 packet runs (referee item R1-08).

For each packet file it prints and stores
  * the reflection residual of the raw correlator, max |C00(x,t) - C00(-x,t)| / max |C00|
    (the norm behind the 13% quoted in Sec. V.B), and the same for the connected,
    vacuum-subtracted G00 in units of max |G00|;
  * the odd-in-q1 component of the one-sided tensor W(q0, q1) on the plotted
    region (q0 in [-1, 6], allowed |q1| <= pi, production windows), as max and rms
    in units of the peak of W.

  PYTHONPATH=. .venv/bin/python scripts/rp_symmetry_residuals_ns50.py OUT.json FILE.npz [FILE.npz ...]
"""
import json
import os
import sys

import numpy as np

from htensor import Z2Lattice, analysis
from htensor.analysis import onesided_ft

out = sys.argv[1]
if os.path.exists(out):
    sys.exit(f"{out} exists; not overwriting")
res = {}
for path in sys.argv[2:]:
    d = np.load(path)
    ns, vc = int(d["ns"]), int(d["center"])
    lat = Z2Lattice(ns, pbc=True)
    times = d["times"]
    C = d["corr_wp"][:, :ns]
    G = (C - d["one_pt_wp"][:, :ns] * complex(d["insert_1pt_wp"])) \
        - (d["corr_vac"][:, :ns] - d["one_pt_vac"][:, :ns] * complex(d["insert_1pt_vac"]))
    refl = (2 * vc - np.arange(ns)) % ns
    x0 = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)
    q0 = np.arange(-1.0, 6.001, 0.04)
    ks = np.arange(-(lat.nx // 2), lat.nx // 2 + 1)
    q1 = 2 * np.pi * ks / lat.nx
    r = {"k0": float(d["k0"]), "t_max": float(times[-1])}
    for tag, m in (("t<=6", times <= 6 + 1e-9), ("t<=8", times <= 8 + 1e-9)):
        r[f"raw_C00_reflection_max_{tag}"] = float(np.abs(C[m] - C[m][:, refl]).max() / np.abs(C[m]).max())
        r[f"G00_reflection_max_{tag}"] = float(np.abs(G[m] - G[m][:, refl]).max() / np.abs(G[m]).max())
    W = onesided_ft(times, x0, G, q0, q1, times[-1] / 3, lat.nx / 6, 0.5, 0.5)
    odd = 0.5 * (W - W[:, ::-1])
    i, j = np.unravel_index(np.abs(odd).argmax(), odd.shape)
    r.update(peak_W=float(W.max()), odd_max_over_peak=float(np.abs(odd).max() / W.max()),
             odd_rms_over_peak=float(np.sqrt(np.mean(odd**2)) / W.max()),
             odd_max_at=[float(q0[i]), float(q1[j])])
    res[path] = r
    print(path, json.dumps(r))
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
