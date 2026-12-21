"""Meson-line peak positions of the N_s = 50 vacuum tensor at allowed momenta,
against the exact single-meson dispersion (referee item R1-19, Dec 2026).

The paper quotes the peaks "for q1 = pi/2 and pi".  Neither is an allowed
momentum at N_x = 25 (2 pi j / 25); the quoted values are window-interpolated
(scripts/vacuum_tmax_compare.py).  This script

  * finds the peak of W00_vac(q0, q1) at the nearest allowed momenta,
    j = 6 (1.508) and j = 12 (3.016), with the production spatial window and
    without a spatial window, each with the factor (0.75, 1, 1.5) scan;
  * computes the exact band E(k) at N_s = 8 ... NS_MAX in the gauge-fixed
    basis (htensor.gf_engine.gf_band), giving the volume dependence of
    E(pi/2) and E(pi), and
  * interpolates E(k) to the allowed N_x = 25 momenta with a series in
    cos(n k / 2) fitted to the points of the volumes N_s >= 10 (the N_s = 8
    points test it).

  PYTHONPATH=. .venv/bin/python scripts/rp_vacuum_line_allowedq.py INPUT.npz --out OUT.json [--ns-max 16]

INPUT.npz is a vacuum raw file with the id-term column already repaired
(the merged t <= 8 file); --tmax truncates it.  Refuses to overwrite.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from htensor import Z2Lattice, analysis
from htensor.gf_engine import GFSpace, gf_band

M0, G2, ETA = 0.7, 1.1, 1.3
ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("--out", required=True)
ap.add_argument("--ns-max", type=int, default=16)
a = ap.parse_args()
if Path(a.out).exists():
    raise SystemExit(f"refusing to overwrite {a.out}")

out = {"input": a.input, "couplings": [M0, G2, ETA]}

# ---- exact band at several volumes
pts = {}
band = {}
for ns in range(8, a.ns_max + 1, 2):
    sp = GFSpace(Z2Lattice(ns, pbc=True))
    b = gf_band(sp, M0, G2, ETA)
    k = np.asarray(b["k"], float)
    e = np.asarray(b["energy"], float)
    band[ns] = {"k": k.tolist(), "E": e.tolist()}
    for kk, ee in zip(k, e):
        kk = abs(float(np.angle(np.exp(1j * kk))))
        pts.setdefault(round(kk, 9), []).append((ns, float(ee)))
    print(f"ns={ns}:", " ".join(f"E({abs(np.angle(np.exp(1j*kk))):.4f})={ee:.5f}" for kk, ee in zip(k, e)))
out["band"] = band
for name, kk in (("0", 0.0), ("pi/2", np.pi / 2), ("pi", np.pi)):
    v = pts.get(round(kk, 9), [])
    print(f"E({name}) by volume:", v)
    out[f"E({name})_by_ns"] = v

# interpolation: the band is smooth on the unfolded zone (period 4 pi, the
# branch M' continues M beyond k = pi), so we fit a series in cos(n k / 2)
# to the points of the volumes N_s >= 10 and test it on the N_s = 8 points.
ks = np.array([k for k in pts for _ in pts[k]])
es = np.array([e for k in pts for (_, e) in pts[k]])
nsv = np.array([n for k in pts for (n, _) in pts[k]])
sel = nsv >= 10
res = {}
for nterm in (4, 5, 6, 7):
    A = np.cos(np.outer(ks[sel], np.arange(nterm)) / 2)
    c, *_ = np.linalg.lstsq(A, es[sel], rcond=None)
    fit = lambda q: (np.cos(np.outer(np.atleast_1d(q), np.arange(nterm)) / 2) @ c)
    h = 1e-4
    res[nterm] = {"rms_resid": float(np.sqrt(np.mean((A @ c - es[sel]) ** 2))),
                  "E(2pi*6/25)": float(fit(2 * np.pi * 6 / 25)[0]),
                  "E(2pi*12/25)": float(fit(2 * np.pi * 12 / 25)[0]),
                  "E(pi/2)": float(fit(np.pi / 2)[0]), "E(pi)": float(fit(np.pi)[0]),
                  "E'(pi/2)": float((fit(np.pi / 2 + h)[0] - fit(np.pi / 2 - h)[0]) / (2 * h)),
                  "E'(pi)": float((fit(np.pi + h)[0] - fit(np.pi - h)[0]) / (2 * h)),
                  "E''(0)": float((fit(h)[0] - 2 * fit(0.0)[0] + fit(-h)[0]) / h**2)}
    print(f"cos(n k/2) series, {nterm} terms (ns >= 10):", res[nterm])
out["halfangle_cosine_fit"] = res

# ---- N_s = 50 peaks
d = np.load(a.input)
ns, vc = int(d["ns"]), int(d["vc"])
lat = Z2Lattice(ns, pbc=True)
x = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)
q0 = np.arange(2.0, 4.00001, 0.0001)
FACT = (0.75, 1.0, 1.5)
out["peaks"] = {}
for tmax in (6.0, 8.0):
    m = d["times"] <= tmax + 1e-9
    if d["times"].max() < tmax - 1e-9:
        continue
    times = d["times"][m]
    c = analysis.subtract(d["corr"][m], None, d["probe_1pt"][m], complex(d["insert_1pt"]))
    tf, cf = analysis.complete_time(analysis.CorrelatorGrid(times, x, c))
    st, sx = times[-1] / 3.0, lat.nx / 6.0
    for name, q in (("pi/2", np.pi / 2), ("2pi*6/25", 2 * np.pi * 6 / 25),
                    ("pi", np.pi), ("2pi*12/25", 2 * np.pi * 12 / 25)):
        for wname, sxs in (("production", [f * sx for f in FACT]), ("no_x_window", [1e6] * 3)):
            pk = [float(q0[np.argmax(analysis.windowed_ft(tf, x, cf, q0, np.array([q]),
                                                         f * st, s).real[:, 0])])
                  for f, s in zip(FACT, sxs)]
            out["peaks"][f"tmax{tmax:g}/{name}/{wname}"] = {"central": pk[1], "scan": pk,
                                                         "half_range": float(np.ptp(pk) / 2)}
            print(f"t<={tmax:g} q1={name:10s} {wname:12s} peak {pk[1]:.4f} scan {min(pk):.4f}..{max(pk):.4f}")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
print("wrote", a.out)
