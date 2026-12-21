"""Round 3 figure for the analytic structure of the elastic phase shift
(REVIEW_ROUND2 "Still open" items 4, 11, 14).  Reads

  data/round3_ere_analytic.npz, .json   (scripts/round3_ere_analytic.py)
  data/round3_ere_xcheck.json           (scripts/round3_ere_xcheck.py ns22)

and writes data/round3_ere_analytic.pdf:

  (a) delta(p) over the whole two-meson band: the 34 levels of N_s = 8..20,
      the nine N_s = 22 levels (not in any fit), the global rational
      representation, and the hard core pi/2 - p for reference;
  (b) the singularities of G(s) = p tan(delta) in the s = p^2 plane that the
      levels determine, the M*_+ point, and the two radii of convergence.

  PYTHONPATH=. .venv/bin/python scripts/round3_ere_analytic_fig.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import AAA
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI, MARKERS  # noqa: E402

d = np.load("data/round3_ere_analytic.npz")
J = json.load(open("data/round3_ere_analytic.json"))
X22 = json.load(open("data/round3_ere_xcheck.json"))["ns22"]["matches"]
cc = d["cos_coeffs"]
MM = np.arange(len(cc))


def Eq(q):
    return float(np.cos(q * MM) @ cc)


ok = d["used34"]
NS, P, D = d["ns"][ok], d["p"][ok], d["delta"][ok]
r = AAA(np.cos(P / 2), np.sin(P / 2) * np.tan(D), rtol=3e-4)
pg = np.linspace(1e-3, 2 * np.pi - 1e-3, 3000)
dg = np.unwrap(2 * np.arctan2(np.real(r(np.cos(pg / 2))),
                              np.sin(pg / 2))) / 2
dg += np.pi * np.round((np.pi / 2 - dg[0]) / np.pi)

# N_s = 22 levels from the exact-diagonalization energies
p22, d22 = [], []
for m in X22:
    q = brentq(lambda t: 2 * Eq(t) - m["E_ed"], 1e-9, np.pi - 1e-9)
    p = 2 * q
    dl = (-p * 11 / 2 + np.pi / 2) % np.pi - np.pi / 2
    dl += np.pi * np.round((np.interp(p, pg, dg) - dl) / np.pi)
    p22.append(p)
    d22.append(dl)

js = J["J_summary"]
p0 = np.mean(js["p0"])
ph = np.mean(js["p_delta_minus_half_pi"])
p_mmp = J["G_scales"]["E_MMprime_p"]

fig, (ax, bx) = plt.subplots(
    2, 1, figsize=(3.3, 5.25), constrained_layout=True,
    gridspec_kw=dict(height_ratios=[1.0, 0.92]))

# ------------------------------------------------------------ (a)
ax.axvspan(0, p_mmp, color="0.55", alpha=0.13, lw=0, zorder=0)
ax.plot(pg, np.pi / 2 - pg, "--", color="0.55", lw=0.9, zorder=1)
ax.plot(pg, dg, "-", color="0.2", lw=1.1, zorder=2)
cmap = {ns: (OI[i], MARKERS[i]) for i, ns in enumerate(range(8, 21, 2))}
for ns in sorted(set(int(t) for t in NS)):
    m = NS == ns
    col, mk = cmap[ns]
    ax.plot(P[m], D[m], mk, color=col, ms=4.6, mec="white", mew=0.4,
            label=f"${ns//2}$", zorder=3)
ax.plot(p22, d22, "o", mfc="none", mec="0.0", ms=7.2, mew=0.8,
        label="$11$", zorder=4)
for y in (np.pi / 2, 0.0, -np.pi / 2, -np.pi, -1.5 * np.pi):
    ax.axhline(y, color="0.75", lw=0.5, zorder=0)
for xv in (p0, ph):
    ax.axvline(xv, color=OI[0], lw=0.8, zorder=1)
ax.text(p0 + 0.10, 1.05, rf"$\delta=0$" + "\n" + rf"$p={p0:.3f}$",
        fontsize=6.5, color="0.15", ha="left", va="center")
ax.text(ph + 0.10, 0.25, r"$\delta=-\pi/2$" + "\n" + rf"$p={ph:.3f}$",
        fontsize=6.5, color="0.15", ha="left", va="center")
ax.text(4.9, -1.05, r"$\pi/2-p$", fontsize=6.5, color="0.35", rotation=-41,
        ha="center", va="center")
ax.text(0.5 * p_mmp, -4.72, r"$E<E_{MM'}$", fontsize=6.5, color="0.3",
        ha="center")
ax.set_xlim(0, 2 * np.pi)
ax.set_ylim(-1.5 * np.pi - 0.25, np.pi / 2 + 0.25)
ax.set_xticks([0, np.pi / 2, np.pi, 1.5 * np.pi, 2 * np.pi])
ax.set_xticklabels(["$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
ax.set_yticks([np.pi / 2, 0, -np.pi / 2, -np.pi, -1.5 * np.pi])
ax.set_yticklabels([r"$\pi/2$", "$0$", r"$-\pi/2$", r"$-\pi$", r"$-3\pi/2$"])
ax.set_xlabel(r"$p$")
ax.set_ylabel(r"$\delta(p)$")
ax.grid(False)
ax.legend(title="$N_x$", title_fontsize=6.3, fontsize=6.0, ncol=2,
          loc="lower left", bbox_to_anchor=(0.02, 0.15), framealpha=0.9,
          columnspacing=0.6, handletextpad=0.2, labelspacing=0.35,
          borderpad=0.35, handlelength=1.0)
ax.text(0.975, 0.95, "(a)", transform=ax.transAxes, ha="right", va="top",
        fontsize=8)

# ------------------------------------------------------------ (b)
K = J["K_left_hand"]
s0 = K["s_zero_of_delta"]
sp = np.mean(js["s_delta_minus_half_pi"])
sre, sim = np.mean(js["K_pole_s_re"]), np.mean(js["K_pole_s_im"])
rad = np.hypot(sre, sim)
th = np.linspace(0, 2 * np.pi, 400)
bx.axhline(0, color="0.6", lw=0.6, zorder=0)
bx.axvline(0, color="0.85", lw=0.5, zorder=0)
bx.plot(np.sqrt(s0) ** 2 * np.cos(th), s0 * np.sin(th), "-", color=OI[0],
        lw=0.9, zorder=1)
bx.plot(rad * np.cos(th), rad * np.sin(th), "-", color=OI[1], lw=0.9,
        zorder=1)
# measured range of the levels on the real axis
bx.plot([P.min() ** 2, P.max() ** 2], [0, 0], "-", color="0.25", lw=2.2,
        solid_capstyle="butt", zorder=2, label="levels")
bx.plot([s0], [0], "o", mfc="white", mec=OI[0], ms=6, mew=1.3, zorder=4,
        label=r"zero of $p\tan\delta$")
bx.plot([sre, sre, sp], [sim, -sim, 0], "x", color=OI[1], ms=6, mew=1.5,
        zorder=4, label=r"pole of $p\tan\delta$")
bx.plot([K["s_Mstar_pole"]], [0], "D", color=OI[2], ms=5, mec="white",
        mew=0.4, zorder=4, label=r"$M^*_+$ ($p\tan\delta=\kappa$)")
bx.plot([K["s_from_xi_0p47"], K["s_exchange_M"], K["s_exchange_Mprime"]],
        [0, 0, 0], "|", color="0.25",
        ms=9, mew=1.1, zorder=3, label="left-hand estimates")
bx.text(s0 * 0.72, -s0 * 0.72 - 1.0, rf"$|s|={s0:.2f}$", fontsize=6.3,
        color="0.15", ha="left", va="top")
bx.text(rad * np.cos(2.2), rad * np.sin(2.2) + 0.6, rf"$|s|={rad:.1f}$",
        fontsize=6.3, color="0.15", ha="right", va="bottom")
bx.text(sre + 0.9, sim + 0.3, rf"${sre:.1f}\pm{sim:.1f}\,i$", fontsize=6.3,
        color="0.15", ha="left", va="bottom")
bx.text(sp, 1.2, rf"${sp:.1f}$", fontsize=6.3, color="0.15", ha="center",
        va="bottom")
bx.set_xlim(-13.5, 21.5)
bx.set_ylim(-13.5, 13.5)
bx.set_aspect("equal", adjustable="box")
bx.set_xlabel(r"$\mathrm{Re}\,p^2$")
bx.set_ylabel(r"$\mathrm{Im}\,p^2$")
bx.grid(False)
bx.legend(fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.24),
          ncol=2, frameon=False, handletextpad=0.4, labelspacing=0.35,
          columnspacing=1.0, handlelength=1.2)
bx.text(0.975, 0.95, "(b)", transform=bx.transAxes, ha="right", va="top",
        fontsize=8)

fig.savefig("data/round3_ere_analytic.pdf")
print("wrote data/round3_ere_analytic.pdf")
print(f"p0 = {p0:.4f}, p(-pi/2) = {ph:.4f}, K pole s = {sre:.2f} +- {sim:.2f} i"
      f", |s| = {rad:.2f}; N_s = 22 levels: p = {np.round(p22, 4)}")
res22 = np.array(d22) - np.interp(p22, pg, dg)
print(f"N_s = 22: delta - curve, max |.| = {np.abs(res22).max():.1e} rad")
