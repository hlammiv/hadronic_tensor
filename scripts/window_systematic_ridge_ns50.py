"""Size of the windowing systematic on the low-frequency ridge at N_s = 50
(referee item R3-17: the results section never states it, and the appendix on
rotation synthesis quotes "2-5%").  Stored noiseless MPS data only, a few seconds.

(1) Bands of the wavepacket-tensor figure (data/w_meson_ns50_k*_v3_W.npz, written
    by scripts/analyze_w_meson.py): `spread` is the peak-to-peak of W over the
    window factors 0.75, 1, 1.5 applied to both sigma_t and sigma_x', and the
    figure draws W +- spread/2.  Reported: spread/2 at the ridge peak of each
    q^1 cut, in units of that peak.
(2) The measure of the synthesis study (scripts/synthesis_merged_1col.py):
    rms over -0.6 <= q0 <= 1.6 of W - W_central on the q^1 = pi/2 cut, in units of
    the peak of W_central, from data/synthladder_exact.npz (t <= 6), for the same
    window factors.

  PYTHONPATH=. .venv/bin/python scripts/window_systematic_ridge_ns50.py
writes data/window_systematic_ridge_ns50.json (refuses to overwrite).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from htensor import Z2Lattice, analysis  # noqa: E402
from htensor.analysis import onesided_ft  # noqa: E402

OUT = "data/window_systematic_ridge_ns50.json"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; not overwriting")
res = {}

# ---- (1) bands of the wavepacket-tensor figure
lat = Z2Lattice(50, pbc=True)
plotted = [lat.nx // 2 + j for j in (2, 5, 8, 12)]          # the four cuts drawn in the figure
for tag in ("k0.00", "k1.26"):
    d = np.load(f"data/w_meson_ns50_{tag}_v3_W.npz")
    q0, q1, W, sp = d["q0"], d["q1"], d["W"].real, d["spread"]
    ridge = (q0 >= -0.2) & (q0 <= 1.0)
    rows = []
    for j in range(len(q1)):
        if abs(q1[j]) < 0.4:
            continue
        i = int(np.argmax(W[ridge, j]))
        pk = float(W[ridge, j][i])
        rows.append(dict(q1=float(q1[j]), peak=pk, q0_peak=float(q0[ridge][i]),
                         half_band_over_peak=float(sp[ridge, j][i] / pk / 2), plotted=j in plotted))
    h = np.array([r["half_band_over_peak"] for r in rows])
    hp = np.array([r["half_band_over_peak"] for r in rows if r["plotted"]])
    res[f"figure_bands_{tag}"] = dict(min_all=float(h.min()), max_all=float(h.max()),
                                      min_plotted=float(hp.min()), max_plotted=float(hp.max()), cuts=rows)

# ---- (2) the measure of the synthesis study
xg = analysis.ring_fold((np.arange(50) - 24) / 2, lat.nx)
Q0 = np.arange(-0.6, 1.601, 0.04)
d0 = np.load("data/synthladder_exact.npz")
G0 = d0["corr"] - d0["one_pt"] * complex(d0["insert_1pt"])
t = d0["times"]


def W(ft, fx):
    return onesided_ft(t, xg, G0, Q0, np.array([np.pi / 2]), ft * 8 / 3, fx * lat.nx / 6, 0.5, 0.5)[:, 0]


W0 = W(1, 1)
peak = float(np.abs(W0).max())
syn = {"peak": peak, "sigma_t_central": 8 / 3, "t_max": float(t[-1])}
for ft, fx in ((0.75, 0.75), (1.5, 1.5), (0.75, 1.0), (1.5, 1.0), (1.0, 0.75), (1.0, 1.5)):
    Wf = W(ft, fx)
    syn[f"ft{ft}_fx{fx}"] = dict(rms_over_peak=float(np.sqrt(np.mean((Wf - W0) ** 2)) / peak),
                                 peak_change=float((np.abs(Wf).max() - peak) / peak))
res["synthesis_measure"] = syn
json.dump(res, open(OUT, "w"), indent=1)
for k in ("figure_bands_k0.00", "figure_bands_k1.26"):
    print(k, {a: round(b, 3) for a, b in res[k].items() if a != "cuts"})
print(json.dumps(syn, indent=1))
