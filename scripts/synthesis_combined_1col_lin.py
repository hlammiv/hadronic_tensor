# SYN-02 comment variant (2026-12-21): linear-accumulation bound N_rot*eps_s drawn as a line; output synthesis_combined_1col_lin.
# NT relabel copy of synthesis_ns50_1col.py (cards NT-xx, 2026-12-20): labels and output names only.
"""Card AN-81 variant: 101-qubit (N_s=50) points only, the 17-qubit pilot and the sqrt(50/8) guide dropped.
Otherwise a copy of synthesis_merged_1col.py.  Below: original docstring.

One-column (stacked) variant of synthesis_merged.py for the appendix. Merged synthesis-tolerance figure: the 17-qubit pilot (lines) overlaid
with the 101-qubit ladder (markers).  Left: ridge RMS error / peak -- an
INTENSIVE quantity, so the two scales fall together (tolerance is scale
invariant).  Right: |Delta<H>| -- an EXTENSIVE quantity, so the 101-qubit
points sit above the pilot (energy error grows with system size).  Colours =
rounding mode; lines = 17q pilot, filled markers = 101q.

  PYTHONPATH=. .venv/bin/python scripts/synthesis_merged.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator
from matplotlib.lines import Line2D
import numpy as np

from htensor import Z2Lattice, analysis
from scripts_helpers_ridge import onesided_ft

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paper_style import *  # usetex + OI palette + dev()
DET, STOCH = "#0072B2", "#D55E00"          # Okabe-Ito blue / orange

# ================= 101-qubit ladder (markers) =================
lat = Z2Lattice(50, pbc=True)
xg = analysis.ring_fold((np.arange(50) - 24) / 2, lat.nx)
Q0 = np.arange(-0.6, 1.601, 0.04)


def ridge(f, W0, peak):
    d = np.load(f)
    G = d["corr"] - d["one_pt"] * complex(d["insert_1pt"])
    W = onesided_ft(d["times"], xg, G, Q0, np.array([np.pi / 2]),
                    8 / 3, lat.nx / 6, 0.5, 0.5)[:, 0]
    return np.sqrt(np.mean(np.abs(W - W0) ** 2)) / peak


def herr(f, H0):
    return abs(complex(np.load(f)["H"]).real - H0)


d0 = np.load("data/synthladder_exact.npz")
G0 = d0["corr"] - d0["one_pt"] * complex(d0["insert_1pt"])
W0 = onesided_ft(d0["times"], xg, G0, Q0, np.array([np.pi / 2]),
                 8 / 3, lat.nx / 6, 0.5, 0.5)[:, 0]
peak = np.abs(W0).max()
H0 = complex(d0["H"]).real
denomsL = [128, 64, 32, 16]
deltaL = np.pi / np.array(denomsL)


def collectL(metric):
    sm, ss, rn = [], [], []
    for d in denomsL:
        e = [metric(f) for f in glob.glob(f"data/synthladder_stoc_pi{d}*.npz")]
        sm.append(np.mean(e)); ss.append(np.std(e) if len(e) > 1 else 0)
        rf = f"data/synthladder_roun_pi{d}_s0.npz"
        if not os.path.exists(rf):
            rf = f"data/synthladder_roun_pi{d}_s0_chi256.npz"
        rn.append(metric(rf) if os.path.exists(rf) else np.nan)
    return np.array(sm), np.array(ss), np.array(rn)


L_r_sm, L_r_ss, L_r_rn = collectL(lambda f: ridge(f, W0, peak))
L_h_sm, L_h_ss, L_h_rn = collectL(lambda f: herr(f, H0))

# coarse-delta points from bond-capped runs (chi <= 256): value = chi256,
# systematic = |chi256 - chi128| (converged to <1% at both points)
CAPPED = [8, 4]
deltaC = np.pi / np.array(CAPPED)
C_r, C_r_e, C_h = [], [], []
for d in CAPPED:
    r256 = ridge(f"data/synthladder_stoc_pi{d}_s1_chi256.npz", W0, peak)
    r128 = ridge(f"data/synthladder_stoc_pi{d}_s1_chi128.npz", W0, peak)
    C_r.append(r256); C_r_e.append(abs(r256 - r128))
    C_h.append(herr(f"data/synthladder_stoc_pi{d}_s1_chi256.npz", H0))
C_r, C_r_e, C_h = map(np.array, (C_r, C_r_e, C_h))
# deterministic companions at the same coarse deltas: the snapped angles
# collapse toward zero, entanglement dies, and the chi cap is idle
# (chi256-chi128 difference is the quoted systematic)
D_r, D_r_e, D_h = [], [], []
for d in CAPPED:
    r256 = ridge(f"data/synthladder_roun_pi{d}_s0_chi256.npz", W0, peak)
    r128 = ridge(f"data/synthladder_roun_pi{d}_s0_chi128.npz", W0, peak)
    D_r.append(r256); D_r_e.append(abs(r256 - r128))
    D_h.append(herr(f"data/synthladder_roun_pi{d}_s0_chi256.npz", H0))
D_r, D_r_e, D_h = map(np.array, (D_r, D_r_e, D_h))
cliff_r = ridge("data/synthladder_clifford.npz", W0, peak)
cliff_h = herr("data/synthladder_clifford.npz", H0)

# ================= 17-qubit pilot (lines) =================
dp = np.load("data/synthesis_pilot_ns8.npz")
rows = dp["rows"]                          # [delta, mode(0 det,1 stoch), seed, gap, err]
gap0 = float(dp["gap0"])
deltaP = np.unique(rows[:, 0])


def pilot(mode, kind):
    m, s = [], []
    for dl in deltaP:
        sel = rows[(rows[:, 0] == dl) & (rows[:, 1] == mode)]
        v = np.abs(sel[:, 3] - gap0) if kind == "H" else sel[:, 4]
        m.append(np.mean(v)); s.append(np.std(v) if len(v) > 1 else 0.0)
    return np.array(m), np.array(s)


# ================= single-panel plot =================
import json
GS = json.load(open("data/synthladder_dt01_summary.json"))["points"]
gs_eps = np.array([1e-2, 1e-3])
gs_r = np.array([GS["gs_eps1e-2"]["ridge_rms_over_peak"], GS["gs_eps1e-3"]["ridge_rms_over_peak"]])
GSC = "#009E73"                                  # Okabe-Ito green
e2t = lambda e: 3 * np.log2(1 / np.clip(e, 1e-14, None))
t2e = lambda t: 2.0 ** (-np.asarray(t) / 3)
eL, eC = deltaL / 2, deltaC / 2                  # rounding moves an angle by <= delta/2

fig, ax = plt.subplots(figsize=(3.4, 2.7), constrained_layout=True)
ax.errorbar(eL, L_r_rn, fmt="o", color=DET, ms=5.5, lw=0)
ax.errorbar(eL, L_r_sm, yerr=L_r_ss, fmt="s", color=STOCH, ms=5.5, lw=0, elinewidth=0.9, capsize=2.5)
ax.errorbar(eC, D_r, yerr=D_r_e, fmt="o", color=DET, ms=5.5, lw=0, elinewidth=0.9, capsize=2.5)
ax.errorbar(eC, C_r, yerr=C_r_e, fmt="s", color=STOCH, ms=5.5, lw=0, elinewidth=0.9, capsize=2.5)
ax.plot(gs_eps, gs_r, "D", color=GSC, ms=6.5, mec="white", mew=0.8)
ax.axhline(cliff_r, color="0.55", ls=":", lw=0.9)
ax.annotate("Clifford only", xy=(3e-5, cliff_r), xycoords="data",
            xytext=(0, 2.5), textcoords="offset points", fontsize=7, color="0.4", va="bottom")
ax.axhline(0.01, color="0.7", ls="--", lw=0.8)
NROT = 1.6e4                                     # non-Clifford rotations in the deepest circuit
el = np.logspace(-7.5, np.log10(0.4 / NROT), 50)   # stop below the Clifford-only label
ax.plot(el, NROT * el, "-.", color="0.45", lw=0.9)
ax.plot([0.01 / NROT], [0.01], "o", ms=3.5, mfc="white", mec="0.45", mew=0.8)
ax.annotate(r"linear accumulation," "\n" r"$N_{\rm rot}\,\epsilon_s$", xy=(1.3e-6, 0.0048),
            fontsize=7, color="0.35", va="center", ha="left")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(2e-7, 2.0); ax.set_ylim(2e-3, 1.0)
ax.set_xlabel(r"synthesis error per rotation $\epsilon_s$")
ax.set_ylabel(r"ridge rms error / peak")
ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
sx = ax.secondary_xaxis("top", functions=(e2t, t2e))
sx.set_xlabel(r"$\sim T$ gates per rotation")
sx.set_xticks([5, 10, 20, 30, 45, 60])
sx.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:.0f}"))
sx.xaxis.set_minor_locator(NullLocator())
h = [Line2D([], [], color=DET, marker="o", lw=0, ms=5, label=r"deterministic"),
     Line2D([], [], color=STOCH, marker="s", lw=0, ms=5, label=r"stochastic"),
     Line2D([], [], color=GSC, marker="D", lw=0, ms=5, label=r"gridsynth")]
ax.legend(handles=h, fontsize=6.8, loc="upper left", bbox_to_anchor=(0.36, 0.9), frameon=False)
import os as _o
for _e in ("pdf","png"):
    assert not _o.path.exists(f"data/synthesis_combined_1col_lin.{_e}"), "refusing to overwrite"
fig.savefig("data/synthesis_combined_1col_lin.pdf", dpi=200); fig.savefig("data/synthesis_combined_1col_lin.png", dpi=150)
print("gridsynth ridge", gs_r, "grid pi/64 det/stoch", L_r_rn[1], L_r_sm[1])
