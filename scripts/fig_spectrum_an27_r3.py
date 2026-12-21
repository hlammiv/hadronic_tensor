"""Spectrum figure for Sec. II (board card AN-27, rev 3): the one-meson
dispersion over the doubled zone, the M* band, and the two-meson continuum,
all at the production couplings (m0, g2, eta) = (0.7, 1.1, 1.3).

Horizontal axis: the doubled-zone momentum u in (-pi, pi], the momentum of
the shift symmetry S (S^2 = T2), with E(k) = calE(k/2) for the meson M
(|u| < pi/2) and E_M'(k) = calE(pi - k/2) for the folded branch M'
(|u| > pi/2).  Zero total T2 momentum is u = 0 and u = +-pi.

Rev 3 labels (author comment on rev 2): states at zero total momentum carry
their (S, R) eigenvalues as subscripts.  M = M_{--}, the folded branch is
M_{++} (no prime; E_{++}(k) = calE(pi - k/2), M_{++} = E_{++}(0)), and the
second band is M*_{++} (u = 0) and M*_{--} (u = +-pi).  Numbers and data are
identical to rev 2 (scripts/fig_spectrum_an27.py).

Inputs (no ED is rerun here):
  data/round2_mstar.json        'bands': cosine-series coefficients of the
                                meson and M* bands through the N_s = 20 ED
                                levels (scripts/round2_mstar.py), M, M'(0),
                                2M, M + M'(0), band widths.
  data/round2_spectrum_bands.json  'production': ED single-meson levels E1
                                (branch M) and E2 (branch M') at the T2
                                momenta of N_s = 8..20
                                (scripts/round2_spectrum_bands.py).
The two-meson continuum edge at doubled-zone total momentum X is
min_q [calE(q) + calE(X - q)], as in round2_mstar.py.

Outputs: data/fig_spectrum_an27_r3.{pdf,png}; copy the pdf to
paper/figures/spectrum_an27_r3.pdf and the png to
paper/audit_board/figs/an27_spectrum_r3.png.

    PYTHONPATH=. .venv/bin/python scripts/fig_spectrum_an27_r3.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI, MARKERS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, "data/round2_mstar.json")))["bands"]
ED = json.load(open(os.path.join(ROOT, "data/round2_spectrum_bands.json")))["production"]
VOLS = (12, 16, 20)

a_m = np.array(B["meson_cos_coeffs"])
a_s = np.array(B["mstar_cos_coeffs"])
nn = np.arange(len(a_m))


def calE(u):
    return np.cos(np.outer(np.atleast_1d(u), nn)) @ a_m


def Estar(u):
    return np.cos(np.outer(np.atleast_1d(u), nn)) @ a_s


# ---------------------------------------------------------------- numbers
M, Mp0 = float(calE(0.0)[0]), float(calE(np.pi)[0])
Epi = float(calE(np.pi / 2)[0])
twoM, MMp = B["twoM"], B["M_plus_Mprime"]
width = B["meson_width"]
Ms_p, Ms_m = float(Estar(0.0)[0]), float(Estar(np.pi)[0])
# the numbers printed on the figure and in the text of Sec. II
TXT = dict(Epi="3.0778", Mp0="3.2853", width="0.540", twoM="5.490",
           MMp="6.030", Ms_p="5.00029", Ms_m="5.00793", M="2.7452")
chk = dict(Epi=f"{Epi:.4f}", Mp0=f"{Mp0:.4f}", width=f"{width:.3f}",
           twoM=f"{twoM:.3f}", MMp=f"{MMp:.3f}", Ms_p=f"{Ms_p:.5f}",
           Ms_m=f"{Ms_m:.5f}", M=f"{M:.4f}")
assert chk == TXT, (chk, TXT)
print("numbers:", chk, " M* width", f"{B['mstar_width']:.3f}",
      " kinetic mass", f"{B['kinetic_mass_T2']['meson']:.1f}",
      " M/c^2", f"{M / 0.65**2:.2f}")
# convergence of the zone ends for N_s >= 12 (text: 1e-7)
for ns in (12, 14, 16, 18):
    d = ED[str(ns)]
    dev = max(abs(d["M"] - ED["20"]["M"]), abs(d["E2_0"] - ED["20"]["E2_0"]))
    print(f"  N_s={ns}: |M - M_20|, |M'(0) - M'_20(0)| max = {dev:.1e}")
    assert dev < 1e-7

# two-meson continuum edge over the doubled zone
qg = np.linspace(-np.pi, np.pi, 4001)
Eg = calE(qg)
ug = np.linspace(-np.pi, np.pi, 721)
thr = np.array([np.min(Eg + calE(X - qg)) for X in ug])
assert abs(thr[360] - twoM) < 1e-6 and abs(thr[-1] - MMp) < 1e-6

# ------------------------------------------------------------------ figure
# Broken energy axis: the one-meson band (bottom) at a larger scale than
# the M* band and the two-meson continuum (top); nothing lies in between.
plt.rcParams.update({"axes.grid": False, "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5})
C_M, C_P, C_S, C_G = OI[0], OI[1], OI[2], "0.35"
PALE_M, PALE_P, PALE_C = "#E6F0F8", "#FBEDE4", "#EDEDED"
LAB = dict(fontsize=7.5, style="italic")
NUM = dict(fontsize=7, color="0.25")

TOP = (4.86, 6.32)
BOT = (2.64, 3.47)
fig, (axt, axb) = plt.subplots(
    2, 1, figsize=(3.375, 3.0), sharex=True,
    gridspec_kw=dict(height_ratios=[TOP[1] - TOP[0], 1.45 * (BOT[1] - BOT[0])],
                     hspace=0.06))
axt.set_ylim(*TOP)
axb.set_ylim(*BOT)
axb.set_xlim(-np.pi, np.pi)

# pastel zones of the doubled zone: the meson half and the folded halves
axb.axvspan(-np.pi / 2, np.pi / 2, color=PALE_M, lw=0, zorder=0)
for s in (-1, 1):
    axb.axvspan(s * np.pi / 2, s * np.pi, color=PALE_P, lw=0, zorder=0)

# two-meson continuum
axt.fill_between(ug, thr, TOP[1], color=PALE_C, lw=0, zorder=0)
axt.plot(ug, thr, color=C_G, lw=0.9, ls=(0, (3.2, 2.0)), zorder=2)

# one-meson dispersion, split into its two branches
u = np.linspace(-np.pi, np.pi, 1441)
E = calE(u)
inner = np.abs(u) <= np.pi / 2 + 1e-12
axb.plot(u[inner], E[inner], color=C_M, lw=1.4, zorder=3)
for s in (-1, 1):
    sel = (s * u >= np.pi / 2 - 1e-12)
    axb.plot(u[sel], E[sel], color=C_P, lw=1.4, zorder=3)

# ED points at three volumes: x = k/2 on branch M, x = pi - k/2 on M'
MS = {12: 4.8, 16: 3.9, 20: 3.1}
for ns, mk in zip(VOLS, MARKERS):
    d = ED[str(ns)]
    k = np.array(d["k"])
    for xx, ee, c in ((k / 2, np.array(d["E1"]), C_M),
                      (np.pi - k / 2, np.array(d["E2"]), C_P)):
        axb.plot(np.concatenate([xx, -xx]), np.concatenate([ee, ee]),
                 ls="none", marker=mk, ms=MS[ns], mfc=c, mec="white",
                 mew=0.5, zorder=4 + VOLS.index(ns), clip_on=False)

# M* band
axt.plot(u, Estar(u), color=C_S, lw=1.4, zorder=3)

# ---------------------------------------------------------------- labels
axb.text(-0.95, 2.80, r"$M_{--}$", color=C_M, ha="right", va="center",
         **LAB)
axb.text(-np.pi + 0.10, Mp0 + 0.04, r"$M_{++}$", color=C_P, ha="left",
         va="bottom", **LAB)
# meeting point of the branches
for s in (-1, 1):
    axb.plot([s * np.pi / 2], [Epi], marker="o", ms=2.4, color="k", zorder=9)
axb.text(np.pi / 2 + 0.12, Epi - 0.01, r"$E(\pi)=3.0778$", ha="left",
         va="top", **NUM)
# top of the band, and the band width at u = 0
axb.plot([-np.pi, np.pi], [Mp0, Mp0], color="0.55", lw=0.5,
         ls=(0, (1.5, 1.5)), zorder=1)
axb.text(np.pi - 0.10, Mp0 + 0.03, r"$3.2853$", ha="right",
         va="bottom", **NUM)
axb.add_patch(FancyArrowPatch((0.0, M), (0.0, Mp0), arrowstyle="<->",
                              mutation_scale=6, lw=0.6, color="0.3",
                              zorder=8, shrinkA=0, shrinkB=0))
axb.text(0.08, 0.5 * (M + Mp0) + 0.04, r"$0.540$", ha="left",
         va="center", **NUM)

# M* pair at zero total momentum
for x, e in ((0.0, Ms_p), (-np.pi, Ms_m), (np.pi, Ms_m)):
    axt.plot([x], [e], marker="o", ms=3.8, mfc=C_S, mec="white", mew=0.5,
             zorder=6, clip_on=False)
axt.text(0.0, Ms_p + 0.07, r"$M^*_{++}$", color=C_S, ha="center",
         va="bottom", **LAB)
axt.text(np.pi - 0.10, Ms_m + 0.07, r"$M^*_{--}$", color=C_S,
         ha="right", va="bottom", **LAB)

# thresholds
axt.plot([0.0], [twoM], marker="o", ms=2.4, color="0.25", zorder=6)
axt.text(0.0, twoM + 0.07, r"$2M=5.490$", ha="center", va="bottom",
         zorder=7, **NUM)
axt.plot([np.pi], [MMp], marker="o", ms=2.4, color="0.25", zorder=6,
         clip_on=False)
axt.text(np.pi - 0.10, MMp + 0.07, r"$E_{MM_{++}}=6.030$", ha="right",
         va="bottom", **NUM)
axt.text(-np.pi + 0.12, 6.22, "two-meson continuum", color="0.35",
         ha="left", va="center", **LAB)

# volume key
y0 = 5.30
axt.text(-np.pi + 0.12, y0, r"ED, $N_s=$", ha="left", va="center", **NUM)
for i, (ns, mk) in enumerate(zip(VOLS, MARKERS)):
    xk = -1.95 + 0.62 * i
    axt.plot([xk], [y0], ls="none", marker=mk, ms=3.9, mfc="0.45",
             mec="white", mew=0.5)
    axt.text(xk + 0.11, y0, rf"${ns}$", ha="left", va="center", **NUM)

# broken-axis styling
axt.spines["bottom"].set_visible(False)
axb.spines["top"].set_visible(False)
axt.tick_params(bottom=False, labelbottom=False)
for ax in (axt, axb):
    ax.tick_params(direction="in", right=True, length=2.5, width=0.5)
axt.tick_params(top=True)
dk = dict(color="k", lw=0.6, clip_on=False)
for ax, yv in ((axt, 0.0), (axb, 1.0)):
    for xv in (0.0, 1.0):
        ax.plot([xv - 0.012, xv + 0.012], [yv - 0.03, yv + 0.03],
                transform=ax.transAxes, **dk)
axt.set_yticks([5.0, 5.5, 6.0])
axb.set_yticks([2.75, 3.0, 3.25])
axb.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
axb.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
axb.set_xlabel(r"doubled-zone momentum $u$")
fig.supylabel(r"$E$", fontsize=8, x=0.02)
fig.subplots_adjust(left=0.13, right=0.97, top=0.985, bottom=0.12)

out = os.path.join(ROOT, "data/fig_spectrum_an27_r3")
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=300)
print("wrote", out + ".{pdf,png}")
