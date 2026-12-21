"""Appendix check (option b of card VIZ-01): fixed-q1 cuts of the MPS t <= 8 vacuum tensor W00_vac at
N_s = 50 on a log scale, with the q1 = 0 cut, which charge conservation requires to vanish.

The cuts and window settings are those of the former right panel of fig:vacpol (scripts/plot_w00_vacuum.py,
sigma_t = t_max / 3, sigma_x' = N_x / 6), drawn as |W| without the window-scan bands.  The q1 = 0 cut is also
drawn without the spatial window, where it vanishes to 1e-7 of the line.

Input: data/mps/runs/vacuum/2026-12-18_tmax8/w00_vac_ns50_tmax8.npz.
usage: PYTHONPATH=. python scripts/fig_vac_nullfloor.py [OUT_STEM]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI  # noqa: E402
from htensor import Z2Lattice, analysis  # noqa: E402

RUN = "data/mps/runs/vacuum/2026-12-18_tmax8"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{RUN}/fig_vac_nullfloor"
for ext in (".pdf", ".png"):
    if os.path.exists(OUT + ext):
        sys.exit(f"{OUT + ext} exists; not overwriting")
d = np.load(f"{RUN}/w00_vac_ns50_tmax8.npz")
ns, vc = int(d["ns"]), int(d["vc"])
lat = Z2Lattice(ns, pbc=True)
c = analysis.subtract(d["corr"], None, d["probe_1pt"], complex(d["insert_1pt"]))
x = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)
tf, cf = analysis.complete_time(analysis.CorrelatorGrid(d["times"], x, c))
q0 = np.arange(-0.5, 5.501, 0.02)
ks = np.array([0, 4, 8, 12])
q1 = 2 * np.pi * ks / lat.nx
st, sx = d["times"][-1] / 3.0, lat.nx / 6.0
W, sp = analysis.window_scan(tf, x, cf, q0, q1, st, sx)
W = W.real
W0 = analysis.windowed_ft(tf, x, cf, q0, np.array([0.0]), st, 1e9).real[:, 0]
FLOOR = 1e-9

fig, ax = plt.subplots(figsize=(3.4, 2.4), layout="constrained")
ax.plot(q0, np.clip(np.abs(W[:, 0]), FLOOR, None), color="0.35", lw=1.0,
        label=r"$q^1=0$, spatial window")
ax.plot(q0, np.clip(np.abs(W0), FLOOR, None), color="0.35", lw=0.8, ls=":",
        label=r"$q^1=0$, no spatial window")
for i, j in enumerate(range(1, len(ks))):
    ax.plot(q0, np.clip(np.abs(W[:, j]), FLOOR, None), color=OI[i], lw=1.0,
            label=rf"$q^1={2 * ks[j]}\pi/25$")
ax.set_yscale("log")
ax.set_ylim(1e-9, 1.0)
ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
ax.set_xlim(-0.5, 5.5)
ax.set_xlabel(r"$q^0$")
ax.set_ylabel(r"$|W^{00}_{\rm vac}(q^0,q^1)|$")
fig.legend(fontsize=6.3, frameon=False, loc="outside upper center", ncol=3, columnspacing=0.8,
           handlelength=1.6)
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=200)
for j in range(1, len(ks)):
    print(f"q1={q1[j]:.3f}: line {W[:, j].max():.4f}, q1=0 floor / line = {np.abs(W[:, 0]).max() / W[:, j].max():.2e}")
print(f"q1=0 with window max {np.abs(W[:, 0]).max():.2e} at q0={q0[np.abs(W[:, 0]).argmax()]:.2f}; "
      f"without {np.abs(W0).max():.2e}")
print("wrote", OUT + ".pdf", OUT + ".png")
