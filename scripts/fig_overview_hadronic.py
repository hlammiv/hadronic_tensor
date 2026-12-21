"""Data panel for the overview figure (paper/figures/overview_hadronic.tex).

Reads the N_s = 50 MPS emulation of the boosted packet (k0 = 2 pi / 5,
data/w_meson_ns50_k1.26_v3.npz, the file behind fig:wpheat) and writes a
bare heat map (no axes; the TikZ source draws them) plus a JSON with its
extent and colour limits:

  OUTDIR/W_q.png     W^{00}_{Phi,+}(q0, q1), connected and vacuum subtracted
                     (eq. G-def), one-sided transform with the central windows
                     of fig:wpheat (sigma_t = t_max / 3, sigma_x' = N_x / 6),
                     sequential map clipped at 0 as in fig:wpheat
  OUTDIR/meta.json   extent, colour limits, ridge maximum

Subtractions, positions and transform copy scripts/analyze_w_meson_fullzone.py.

  PYTHONPATH=. .venv/bin/python scripts/fig_overview_hadronic.py OUTDIR
Refuses to overwrite an existing OUTDIR/meta.json.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

from htensor import Z2Lattice, analysis
from htensor.analysis import onesided_ft

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, "meta.json")):
    sys.exit(f"{out}/meta.json exists; not overwriting")

SRC = "data/w_meson_ns50_k1.26_v3.npz"
d = np.load(SRC)
ns, vc, k0 = int(d["ns"]), int(d["center"]), float(d["k0"])
lat = Z2Lattice(ns, pbc=True)
times = d["times"]
prod_wp = d["one_pt_wp"][:, :ns] * complex(d["insert_1pt_wp"])
prod_vac = d["one_pt_vac"][:, :ns] * complex(d["insert_1pt_vac"])
G = (d["corr_wp"][:, :ns] - prod_wp) - (d["corr_vac"][:, :ns] - prod_vac)
x0 = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)

Q0 = (-1.0, 6.0)
q0 = np.linspace(*Q0, 351)
q1 = np.linspace(-2 * np.pi, 2 * np.pi, 201)
W = onesided_ft(times, x0, G, q0, q1, times[-1] / 3, lat.nx / 6, 0.5, 0.5)
vmax = float(np.percentile(W, 99.7))

# white -> house blue (#0072B2, fnalfig BLUE) -> deep navy
cmap = LinearSegmentedColormap.from_list(
    "ov", ["#ffffff", "#d6e8f5", "#7fb6dc", "#0072B2", "#073763"])
rgba = cmap(Normalize(0.0, vmax, clip=True)(W.T[::-1]))  # rows: q1 = +2pi first
plt.imsave(os.path.join(out, "W_q.png"), rgba)

low = (q0 >= -0.2) & (q0 <= 1.0)
j = int(np.argmax(W[low].max(axis=0)))
meta = dict(
    source=SRC, k0=k0, ns=ns, script="scripts/fig_overview_hadronic.py",
    q0=list(Q0), q1=[float(q1[0]), float(q1[-1])], vmin=0.0, vmax=vmax,
    ridge_q1=float(q1[j]), ridge_q0=float(q0[low][W[low, j].argmax()]),
    windows="sigma_t = t_max/3, sigma_x' = N_x/6", times=[float(times[0]), float(times[-1])],
)
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
print(json.dumps(meta, indent=1))
