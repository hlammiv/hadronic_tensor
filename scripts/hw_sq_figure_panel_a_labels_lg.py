"""Single-panel S(q) figure with corrected in-figure labels (referee read Dec 2026,
R2-11, R2-16): the reference curve is an MPS emulation and is labelled so, the
preparation-only circuit has 100 qubits so the title no longer says 101, and
"blind mitig." becomes "mitigated".  Copy of scripts/hw_sq_figure_panel_a.py; the
data and the analysis are unchanged.

  PYTHONPATH=. .venv/bin/python scripts/hw_sq_figure_panel_a_labels.py

Docstring of hw_sq_figure_panel_a.py:
Single-panel version of scripts/hw_sq_figure.py: panel (a) only (DG-05, Dec 2026).

Original docstring:
Structure-factor hardware figure with two-parameter noise self-consistency.

(a) S(q^1) on 101 qubits: exact curve, ibm_kingston measurement (mitigated,
    bootstrap error bars), and the noise-model simulation at nominal gate
    error g*=1 -- which reproduces the device S(q) (corr 0.99) with NO tuning
    to it.
(b) The two error sectors separate: the site-only S(q) fixes the gate scale
    g*, while the link-sensitive Gauss witness fixes the link-readout scale
    L*.  Witness vs L at g* (S(q) is flat in L), pinned to the measured G_hw.

  PYTHONPATH=. .venv/bin/python scripts/hw_sq_figure.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paper_style import *  # usetex + OI palette + dev()
import numpy as np

K0TAG = "k1.26"
hw = np.load(f"data/hwsq_HARDWARE_{K0TAG}.npz")
tp = np.load(f"data/hwsq_2param_{K0TAG}.npz")
q, Si = hw["q"], hw["S_ideal"]
Ghw, Gerr = float(hw["G"].mean()), float(hw["Gerr"])

# ---- BLIND mitigation: no exact-curve input on the device side ----
# floor c0: charge conservation fixes S(0)=0, and S ~ chi q^2 at small q,
# so the q->0 intercept of a quadratic fit to the RAW data is c exactly
M4 = np.vstack([np.ones(4), hw["q"][:4] ** 2]).T
(c0, a0), *_ = np.linalg.lstsq(M4, hw["S_raw"][:4], rcond=None)
# damping f1: the nominal-error noise model's attenuation (theory side)
A_th = np.vstack([Si, np.ones_like(Si)]).T
(f1, _c_sim), *_ = np.linalg.lstsq(A_th, tp["S_at_gstar"], rcond=None)
Smit = (hw["S_raw"] - c0) / f1
# error budget: raw shot error + c0 anchor + f1 model spread (10% gate cal)
raw_err = hw["S_err"] * float(hw["f"])          # S_err was raw/f
c0_err = float(np.sqrt(np.linalg.inv(M4.T @ M4)[0, 0]) * raw_err[:4].mean())
df1 = float(np.abs(np.gradient(tp["fvals"], tp["gates"])[
    int(np.argmin(np.abs(tp["gates"] - float(tp["gstar"]))))]) * 0.1)
Serr = np.sqrt((raw_err / f1) ** 2 + (c0_err / f1) ** 2
               + (df1 * np.abs(Smit) / f1) ** 2)

gstar, Lstar = float(tp["gstar"]), float(tp["Lstar"])
S_sim = tp["S_at_gstar"]
# model curve under the SAME blind protocol (its own q->0 anchor, same f1)
(c0s, _a), *_ = np.linalg.lstsq(M4, S_sim[:4], rcond=None)
Smit_sim = (S_sim - c0s) / f1
gates, Ls = tp["gates"], tp["Ls"]
gi = int(np.argmin(np.abs(gates - gstar)))
wl = tp["wls"][gi]                     # witness vs L at g*
corr_sim = float(np.corrcoef(S_sim, Si)[0, 1])
corr_hw = float(np.corrcoef(hw["S_raw"], Si)[0, 1])

# shot-bootstrap band on the sim S(q) at g* (site-only estimator, L-free)
bits = np.load(f"data/2p_bits_g{gi}_{K0TAG}.npz")["bits"].astype(np.int8)
lat_ns, nx = 50, 25
sites = np.arange(0, 2 * lat_ns, 2)
xv = (np.arange(lat_ns) // 2).astype(float)
A = np.vstack([Si, np.ones_like(Si)]).T
rng = np.random.default_rng(0)
N = len(bits)
Sb = []
for _ in range(200):
    idx = rng.integers(0, N, N)
    zv = 1 - 2 * bits[idx][:, sites]
    rho = zv @ np.exp(1j * np.outer(q, xv)).T
    S = ((np.abs(rho) ** 2).mean(0) - np.abs(rho.mean(0)) ** 2).real / nx
    (cb, _ab), *_ = np.linalg.lstsq(M4, S[:4], rcond=None)
    Sb.append((S - cb) / f1)
sim_shot = np.std(Sb, 0)
# same error model as the device: shot (bootstrap) + mitigation-model
# systematic (RMS affine-fit residual / f), so the band is apples-to-apples
Ssim_err = np.sqrt(sim_shot ** 2 + (df1 * np.abs(Smit_sim) / f1) ** 2)

fig, a1 = plt.subplots(1, 1, figsize=(3.6, 3.0), constrained_layout=True)

# --- panel (a): S(q) ---
a1.plot(q, Si, "k-", lw=1.4, zorder=2, label="MPS (noiseless circuit)")
a1.fill_between(q, Smit_sim - Ssim_err, Smit_sim + Ssim_err,
                color="#0072B2", alpha=0.22, lw=0, zorder=1)
a1.plot(q, Smit_sim, "--", color="#0072B2", lw=1.1, zorder=3,
        label="noise model")
# raw device response (pre-mitigation): floor-dominated, but its SHAPE
# already tracks exact -- the affine fit only removes the floor c and
# rescales by 1/f, and cannot change the correlation.
a1.plot(q, hw["S_raw"], ":", color="0.55", lw=0.9, zorder=1)
a1.plot(q, hw["S_raw"], "x", color="0.4", ms=4, zorder=2,
        label="raw device")
a1.errorbar(q, Smit, yerr=Serr, fmt="o", color="#009E73", ms=4.5, lw=0,
            elinewidth=1.1, capsize=2, zorder=4, label=dev("kingston") + " (mitigated)")
a1.set_xlabel(r"$q^1$")
a1.set_ylabel(r"$S(q^1)$")
a1.set_ylim(-0.05, 1.55)
a1.legend(fontsize=6.8, loc="upper left", handlelength=1.6, ncol=1, frameon=False)
rec_hw = int(np.sum(np.abs((Smit - Si) / Si) < 0.15))
a1.text(0.97, 0.04,
        rf"corr(raw, MPS)$ = %.2f$" % corr_hw,
        transform=a1.transAxes, ha="right", va="bottom", fontsize=7,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.6))

import os as _os2
OUT = "data/hwsq_figure_a_labels_lg.pdf"
assert not _os2.path.exists(OUT), f"{OUT} exists; not overwriting"
fig.savefig(OUT, dpi=200)
med_hw = np.median(np.abs((Smit - Si) / Si)[Si > 0.10])
med_sim = np.median(np.abs((Smit_sim - Si) / Si)[Si > 0.10])
print("wrote", OUT)
print(f"g*={gstar:.1f}, L*={Lstar:.2f}; S(q) corr sim {corr_sim:.3f} vs "
      f"hardware {corr_hw:.3f}")
print(f"BLIND: c0={c0:.3f}+-{c0_err:.3f}, f1={f1:.3f}+-{df1:.3f}; "
      f"within 15%: {int(np.sum(np.abs((Smit-Si)/Si) < 0.15))}/12, "
      f"25%: {int(np.sum(np.abs((Smit-Si)/Si) < 0.25))}/12")
print(f"median |dS|/S (q>=0.75): model {100*med_sim:.1f}%  hardware "
      f"{100*med_hw:.1f}%; hardware recovered {rec_hw}/12")
