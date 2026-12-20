"""Ridge and energy error of the 101-qubit synthesis runs at the production
Trotter step dt = 0.1 (scripts/synthesis_ladder_ns50_dt01.py), with the same
metric as scripts/synthesis_merged_1col.py: RMS over q0 in [-0.6, 1.6] of
W(q0, q1 = pi/2) minus the unmodified circuit, divided by the peak.

  PYTHONPATH=. .venv/bin/python scripts/synthesis_dt01_analyze.py [DIR]
DIR holds synthladder_dt01_*.npz (default data/).  Partial files are used if
the final one is missing, cut to the times common with the baseline.
Writes DIR/synthladder_dt01_summary.json.
"""
import glob
import json
import os
import sys

import numpy as np

from htensor import Z2Lattice, analysis
from scripts_helpers_ridge import onesided_ft

DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
lat = Z2Lattice(50, pbc=True)
xg = analysis.ring_fold((np.arange(50) - 24) / 2, lat.nx)
Q0 = np.arange(-0.6, 1.601, 0.04)


def load(tag):
    for f in (f"{DIR}/synthladder_dt01_{tag}.npz", f"{DIR}/synthladder_dt01_{tag}_partial.npz"):
        if os.path.exists(f):
            return np.load(f), f.endswith("_partial.npz")
    return None, None


def W_of(d, nt):
    G = d["corr"][:nt] - d["one_pt"][:nt] * complex(d["insert_1pt"])
    return onesided_ft(d["times"][:nt], xg, G, Q0, np.array([np.pi / 2]), 8 / 3, lat.nx / 6, 0.5, 0.5)[:, 0]


d0, p0 = load("exact")
if d0 is None:
    sys.exit("no baseline yet")
out = {"baseline_partial": bool(p0), "baseline_tmax": float(d0["times"][-1]), "H_exact": float(d0["H"]), "points": {}}
tags = sorted({os.path.basename(f)[len("synthladder_dt01_"):].replace("_partial", "").replace(".npz", "")
               for f in glob.glob(f"{DIR}/synthladder_dt01_*.npz")} - {"exact", "summary"})
for tag in tags:
    d, part = load(tag)
    nt = min(len(d["times"]), len(d0["times"]))
    W0, W = W_of(d0, nt), W_of(d, nt)
    peak = np.abs(W0).max()
    rec = {"partial": bool(part or p0), "tmax_used": float(d["times"][nt - 1]),
           "ridge_rms_over_peak": float(np.sqrt(np.mean(np.abs(W - W0) ** 2)) / peak),
           "dH": float(d["H"]) - float(d0["H"]),
           "max_abs_dcorr": float(np.abs(d["corr"][:nt] - d0["corr"][:nt]).max())}
    out["points"][tag] = rec
    print(f"{tag:14s} t<={rec['tmax_used']:.1f}{' (partial)' if rec['partial'] else ''}: ridge rms/peak = {rec['ridge_rms_over_peak']:.4f}, "
          f"dH = {rec['dH']:+.4f}, max|dC| = {rec['max_abs_dcorr']:.2e}")
# consistency of the baseline with the production file (dt = 0.1, same packet)
v3 = "data/w_meson_ns50_k0.00_v3.npz"
if os.path.exists(v3):
    v = np.load(v3)
    nt = min(len(d0["times"]), int(np.sum(v["times"] <= d0["times"][-1] + 1e-9)))
    out["baseline_vs_production_max_abs_dcorr"] = float(np.abs(v["corr_wp"][:nt, :50] - d0["corr"][:nt]).max())
    print("baseline vs production file, max |dC| over common times:", out["baseline_vs_production_max_abs_dcorr"])
json.dump(out, open(f"{DIR}/synthladder_dt01_summary.json", "w"), indent=1)
