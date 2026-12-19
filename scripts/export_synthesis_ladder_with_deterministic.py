"""Complete CSV of the 101-qubit synthesis ladder, including the
deterministic-rounding (roun_*) runs, the later stochastic seeds, and the
bond-capped coarse-grid runs that data/csv/synthesis_ladder_ns50.csv omits.

The older CSV (written by scripts/export_tables.py on 2026-07-07, before the
roun_* files existed) is left untouched.  The metric is the one of
export_tables.py and synthesis_merged_1col.py: RMS(W - W0)/peak of the
one-sided W^00(q0, q1=pi/2) on q0 in [-0.6, 1.6], windows sigma_t = 8/3,
sigma_x' = N_x/6.

Writes data/csv/synthesis_ladder_ns50_with_deterministic.csv and prints the
per-grid summary quoted in the paper (stochastic mean over seeds,
deterministic value).

  PYTHONPATH=. .venv/bin/python scripts/export_synthesis_ladder_with_deterministic.py
"""
import csv
import glob
import os
import re

import numpy as np

from htensor import Z2Lattice, analysis
from scripts_helpers_ridge import onesided_ft

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUT = os.path.join(DATA, "csv", "synthesis_ladder_ns50_with_deterministic.csv")

lat = Z2Lattice(50, pbc=True)
xg = analysis.ring_fold((np.arange(50) - 24) / 2, lat.nx)
Q0 = np.arange(-0.6, 1.601, 0.04)


def ridge_W(path):
    d = np.load(path)
    G = d["corr"] - d["one_pt"] * complex(d["insert_1pt"])
    W = onesided_ft(d["times"], xg, G, Q0, np.array([np.pi / 2]),
                    8 / 3, lat.nx / 6, 0.5, 0.5)[:, 0]
    return W, complex(d["H"]).real


W0, H0 = ridge_W(os.path.join(DATA, "synthladder_exact.npz"))
peak = np.abs(W0).max()

PAT = re.compile(r"synthladder_(stoc|roun)_pi(\d+)(?:_s(\d+))?(?:_chi(\d+))?\.npz$")
rows = [("0", "exact", "0", "", f"{H0:.4f}", "0.0000", "synthladder_exact.npz")]
table = {}
for f in sorted(glob.glob(os.path.join(DATA, "synthladder_*.npz"))):
    m = PAT.search(f)
    if not m:
        continue
    mode, den, seed, chi = m.group(1), int(m.group(2)), m.group(3) or "0", m.group(4) or ""
    W, H = ridge_W(f)
    err = float(np.sqrt(np.mean(np.abs(W - W0) ** 2)) / peak)
    rows.append((f"pi/{den}", "deterministic" if mode == "roun" else "stochastic",
                 seed, chi, f"{H:.4f}", f"{err:.4f}", os.path.basename(f)))
    table.setdefault((den, mode, chi), []).append(err)
cl = os.path.join(DATA, "synthladder_clifford.npz")
if os.path.exists(cl):
    W, H = ridge_W(cl)
    rows.append(("pi/2", "clifford", "0", "", f"{H:.4f}",
                 f"{np.sqrt(np.mean(np.abs(W - W0) ** 2)) / peak:.4f}",
                 os.path.basename(cl)))
rows[1:] = sorted(rows[1:], key=lambda r: (-int(r[0].split("/")[1]), r[1], r[3], int(r[2])))

with open(OUT, "w", newline="") as fh:
    fh.write("# m0=0.7,g2=1.1,eta=1.3; 101-qubit synthesis ladder, all runs:"
             " exact, stochastic and deterministic rounding, Clifford endpoint\n")
    fh.write("# source: data/synthladder_*.npz (scripts/synthesis_ladder_ns50.py,"
             " clifford_endpoint_ns50.py); written by"
             " scripts/export_synthesis_ladder_with_deterministic.py\n")
    fh.write(f"# exact <H> = {H0:.4f}, ridge peak {peak:.4f};"
             " ridge_rms_err = RMS(W-W0)/peak on W^00(q0,q1=pi/2)\n")
    fh.write("# chi: bond-dimension cap of the run (blank = uncapped,"
             " truncation threshold only)\n")
    w = csv.writer(fh)
    w.writerow(["delta", "mode", "seed", "chi", "H_oncircuit", "ridge_rms_err", "file"])
    w.writerows(rows)
print(f"wrote {OUT} ({len(rows)} rows)")

print("\nsummary (ridge RMS error / peak)")
for (den, mode, chi), e in sorted(table.items(), key=lambda kv: (-kv[0][0], kv[0][1], kv[0][2])):
    tag = "deterministic" if mode == "roun" else "stochastic"
    extra = f" chi={chi}" if chi else ""
    sd = f" +- {np.std(e):.4f} (n={len(e)})" if len(e) > 1 else " (n=1)"
    print(f"  pi/{den:<4d}{tag:14s}{extra:9s} {np.mean(e):.4f}{sd}")
