"""Drift velocity of the boosted packet from the stored noiseless N_s = 50 MPS
one-point functions (referee item R3-14c: the text quoted a group velocity
without a method).  Centroid of the connected charge profile
p(n, t) = <J0(n, t)>_Phi - <J0(n, t)>_Omega with three weightings, linear fit in t.
The comparison value, the dispersion slope averaged over |Phi(k)|^2, is
Ep_packet_mean in data/round3_tmax_bound.json (scripts/round3_tmax_bound.py).

  PYTHONPATH=. .venv/bin/python scripts/packet_drift_ns50.py
writes data/packet_drift_ns50.json (refuses to overwrite).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from htensor import analysis  # noqa: E402
from htensor.lattice import Z2Lattice  # noqa: E402

OUT = "data/packet_drift_ns50.json"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; not overwriting")
NS, VC = 50, 24
lat = Z2Lattice(NS, pbc=True)
x = analysis.ring_fold((np.arange(NS) - VC) / 2, lat.nx)      # spatial-site units
sg = (-1.0) ** np.arange(NS)
res = {"x_units": "spatial sites, x_n = (n - 24)/2",
       "Ep_packet_mean_boosted": json.load(open("data/round3_tmax_bound.json"))["packets"]["boosted"]["Ep_packet_mean"]}
for tag in ("k0.00", "k1.26"):
    d = np.load(f"data/w_meson_ns50_{tag}_v3.npz")
    t = d["times"]
    p = (d["one_pt_wp"][:, :NS] - d["one_pt_vac"][:, :NS]).real
    rec = {}
    for name, w in (("staggered", p * sg), ("abs", np.abs(p)), ("squared", p ** 2)):
        c = (w * x).sum(1) / w.sum(1)
        rec[name] = {f"slope_t<={tm}": float(np.polyfit(t[t <= tm], c[t <= tm], 1)[0]) for tm in (3, 6, 8)}
        rec[name]["centroid_t0"] = float(c[0])
    res[tag] = rec
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
