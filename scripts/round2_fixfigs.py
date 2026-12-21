"""Round-2 fix pass: the two phase-shift figures, superseding the versions
written by scripts/round2_ere_figures.py.

  data/round2_fixfigs_phase_shift_collapse.pdf -> paper/figures/phase_shift_collapse.pdf
  data/round2_fixfigs_cgkel_phase.pdf          -> paper/figures/cgkel_phase.pdf

Points, dispersions, crossings and windows are read from data/round2_ere.npz
(scripts/round2_ere.py), unchanged.  What changes:

Production figure
  * the threshold fit is the polynomial in p^2 of p tan(delta)
    (data/round2_ptan.json, scripts/round2_ptan.py): cubic on the ten levels
    below the zero of delta; panel (b) shows p tan(delta) against p^2 for
    all 16 levels with the fit drawn inside its window only;
  * the "(a)" label no longer sits on the pi/2 line.

Elastic-point figure (Chai et al., eps = 1.0)
  * the slope segment of the published collision is drawn at the relative
    momentum K = 2 kbar x 2pi/30 = 2.513 (data/round2_delays.json, Part B;
    the previous figure used kbar x 2pi/30 = 1.257);
  * the grey region is labelled MM' (a C-odd threshold, not an inelastic
    channel of the elastic sector).

  PYTHONPATH=. python scripts/round2_fixfigs.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI, MARKERS  # noqa: E402

d = np.load("data/round2_ere.npz")
PT = json.load(open("data/round2_ptan.json"))
DL = json.load(open("data/round2_delays.json"))
NCOS = 12


def dispersion(kk, ee):
    A = np.cos(np.outer(kk / 2, np.arange(NCOS)))
    c, *_ = np.linalg.lstsq(A, ee, rcond=None)
    return lambda k: np.cos(np.outer(np.atleast_1d(k) / 2,
                                     np.arange(NCOS))) @ c


def axis_maps(Ef):
    pg = np.linspace(0.0, np.pi, 4001)
    eg = 2 * Ef(pg)                      # monotone on [0, pi]
    return (lambda x: np.interp(x, pg, eg)), (lambda x: np.interp(x, eg, pg))


def paren(x, e, nd):
    """value(uncertainty), the uncertainty rounded up"""
    return f"{x:.{nd}f}({max(1, int(np.ceil(e * 10**nd - 1e-9)))})"


WIN = dict(color="0.55", alpha=0.16, lw=0, zorder=0)
LEG = dict(fontsize=6.0, ncol=4, loc="lower left",
           bbox_to_anchor=(0.01, 0.015), framealpha=0.9,
           columnspacing=0.55, handletextpad=0.25, labelspacing=0.45,
           borderpad=0.3, handlelength=1.1)

# ============================================================ production
rows = d["prod_ref"]                 # ns, E2, p, n, delta
fit = PT["fits"]["pmax1.6_deg3"]
cf = np.array(fit["coef"])           # polynomial in q = p^2, highest first
a, a_err = PT["adopted"]["a"], PT["adopted"]["max_dev_incl_linear"]
pw = 1.6
E0, E0e = float(d["E0"]), float(d["E0_err"])
p_lo, p0, p_hi = d["prod_cross_p"]
p2E, E2p = axis_maps(dispersion(d["prod_disp_k"], d["prod_disp_E"]))
cmap = {ns: (OI[i], MARKERS[i]) for i, ns in enumerate(range(8, 21, 2))}

fig, (ax, bx) = plt.subplots(
    2, 1, figsize=(3.3, 4.25), constrained_layout=True,
    gridspec_kw=dict(height_ratios=[1.0, 0.62]))
# --- (a) delta(p), all levels
ax.axvspan(0, pw, **WIN)
for ns in sorted(set(int(r[0]) for r in rows)):
    m = rows[:, 0] == ns
    col, mk = cmap[ns]
    ax.plot(rows[m, 2], rows[m, 4], mk, color=col, ms=6,
            label=f"$N_x={ns//2}$")
pf = np.linspace(1e-4, pw, 300)
ax.plot(np.r_[0, pf], np.r_[np.pi / 2, np.arctan2(np.polyval(cf, pf**2), pf)],
        "-", color="0.25", lw=1.3, zorder=3)
ax.axvspan(p_lo, p_hi, color="#0072B2", alpha=0.20, lw=0)
ax.axvline(p0, color="#0072B2", lw=0.9)
ax.text(p0 + 0.09, 0.30, rf"$E_{{\delta=0}} = {paren(E0, E0e, 3)}$",
        fontsize=7, color="#0072B2", ha="left")
ax.axhline(0, color="0.7", lw=0.6)
ax.axhline(np.pi / 2, color="0.7", lw=0.6, ls=":")
ax.text(0.05, np.pi / 2 + 0.05, r"$\pi/2$", fontsize=9, color="0.4")
ax.text(0.42, 0.12, "fit\nwindow", fontsize=6.5, color="0.35",
        ha="center", va="bottom", linespacing=0.95)
ax.set_xlim(-0.13, 2.80)
ax.set_ylim(-0.95, 1.80)
sx = ax.secondary_xaxis("top", functions=(p2E, E2p))
sx.set_xlabel(r"$E$ (two-meson energy)", fontsize=8)
sx.set_xticks([5.5, 5.6, 5.7, 5.8, 5.9, 6.0])
ax.set_xlabel("relative momentum $p$")
ax.set_ylabel(r"elastic phase shift $\delta(p)$")
ax.legend(**LEG)
ax.text(0.975, 0.80, "(a)", transform=ax.transAxes, fontsize=8,
        ha="right", va="top")
# --- (b) p tan(delta) against p^2
G = rows[:, 2] * np.tan(rows[:, 4])
bx.axvspan(0, pw**2, **WIN)
bx.axvspan(p_lo**2, p_hi**2, color="#0072B2", alpha=0.20, lw=0)
bx.axvline(p0**2, color="#0072B2", lw=0.9)
bx.axhline(0, color="0.7", lw=0.6)
qf = np.linspace(0, pw**2, 200)
bx.plot(qf, np.polyval(cf, qf), "-", color="0.25", lw=1.3, zorder=3)
for ns in sorted(set(int(r[0]) for r in rows)):
    m = rows[:, 0] == ns
    col, mk = cmap[ns]
    bx.plot(rows[m, 2] ** 2, G[m], mk, color=col, ms=6)
bx.text(0.50, 0.93,
        r"$p\,\tan\delta = 1/a + b\,p^2 + \ldots$" "\n"
        rf"$a = {paren(a, a_err, 3)}$",
        transform=bx.transAxes, fontsize=7, color="0.2", va="top",
        linespacing=1.5)
bx.set_xlim(0, 7.4)
bx.set_ylim(-2.6, 1.25)
bx.set_xlabel("$p^2$")
bx.set_ylabel(r"$p\,\tan\delta(p)$")
bx.text(0.03, 0.07, "(b)", transform=bx.transAxes, fontsize=8,
        ha="left", va="bottom")
fig.savefig("data/round2_fixfigs_phase_shift_collapse.pdf", dpi=200)
plt.close(fig)
print(f"wrote data/round2_fixfigs_phase_shift_collapse.pdf: {len(rows)} "
      f"levels, cubic p tan(delta) fit on p < {pw} ({fit['n']} levels, rms "
      f"{fit['rms']:.1e}), a = {paren(a, a_err, 3)}, E0 = "
      f"{paren(E0, E0e, 3)} at p0 = {p0:.3f} [{p_lo:.3f}, {p_hi:.3f}]")

# ================================================================= cgkel
pts = d["cgkel_ref"]                 # ns, E2, p, n, delta
inv_a, r_cg, pwc = float(d["cg_inv_a"]), float(d["cg_r"]), \
    float(d["cg_p_window"])
Ec, Ece = float(d["cg_cross"]), float(d["cg_cross_err"])
pc_lo, pc, pc_hi = d["cg_cross_p"]
p_inel = float(d["cg_p_inel"])
p2E, E2p = axis_maps(dispersion(d["cgkel_disp_k"], d["cgkel_disp_E"]))
vols = sorted(set(int(r[0]) for r in pts))
style = {v: (OI[i], MARKERS[i]) for i, v in enumerate(vols)}
dl_all = np.where((pts[:, 1] > 4.95) & (pts[:, 4] > 0), pts[:, 4] - np.pi,
                  pts[:, 4])
# Chai et al. elastic collision: kbar = 6 x 2pi/30 per staggered site,
# i.e. K = 2 kbar per physical site (data/round2_delays.json, Part B)
KBAR = DL["B_elastic_kbar6"]["conventions"]["K_equals_2k"]["K"]
XMAX = np.pi

fig, ax = plt.subplots(figsize=(3.3, 2.7), constrained_layout=True)
ax.axvspan(0, pwc, **WIN)
ax.axvspan(pc_lo, pc_hi, color="#0072B2", alpha=0.20, lw=0)
ax.axvline(pc, color="#0072B2", lw=0.9)
ax.axvspan(p_inel, XMAX, color="0.85", alpha=0.5, lw=0)
for v in vols:
    m = pts[:, 0] == v
    col, mk = style[v]
    ax.plot(pts[m, 2], dl_all[m], mk, color=col, ms=5, lw=0,
            label=f"$N_x={v//2}$")
# threshold effective-range curve, inside its window only:
# -p tan(delta) = 1/|a| + r p^2/2
pf = np.linspace(0.002, pwc, 300)
ax.plot(np.r_[0, pf],
        np.r_[-np.pi / 2,
              np.arctan(pf / (inv_a + r_cg * pf**2 / 2)) - np.pi / 2],
        "-", color="0.25", lw=1.3, zorder=3)
ax.axhline(-np.pi / 2, color="0.7", lw=0.6, ls=":")
ax.text(0.45, -np.pi / 2 + 0.03, r"$-\pi/2$", fontsize=7, color="0.4")
ax.text(pc_lo - 0.06, -0.62,
        rf"$E_{{\delta=-\pi/2}} = {paren(Ec, Ece, 3)}$", fontsize=7,
        color="#0072B2", ha="right")
# slope segment: their measured Wigner advance tau = -9.5(2.8) ->
# ddelta/dE = tau/2, converted to the p axis via the local dE/dp;
# vertical position borrowed from our levels at their momentum
dEdp = float(p2E(KBAR + 0.05) - p2E(KBAR - 0.05)) / 0.1
sl_p = -9.5 / 2 * dEdp
o = np.argsort(pts[:, 2])
d_at = float(np.interp(KBAR, pts[o, 2], dl_all[o]))
seg = np.linspace(KBAR - 0.22, KBAR + 0.22, 60)
dsl = 2.8 / 2 * dEdp
ax.fill_between(seg, d_at + (sl_p - dsl) * (seg - KBAR),
                d_at + (sl_p + dsl) * (seg - KBAR),
                color="#D55E00", alpha=0.22, lw=0, zorder=5)
ax.plot(seg, d_at + sl_p * (seg - KBAR), "-", color="#D55E00",
        lw=1.6, zorder=6)
ax.text(KBAR - 0.20, d_at + 0.33, r"$\tau = -9.5(2.8)$", fontsize=6.6,
        color="#D55E00", ha="left")
ax.text(p_inel + 0.07, -1.05, r"$MM'$", fontsize=6.5, color="0.45",
        rotation=90, va="center")
ax.set_xlim(0.0, XMAX)
ax.set_ylim(-2.25, -0.50)
ax.set_xlabel("relative momentum $p$")
ax.set_ylabel(r"elastic phase shift $\delta(p)$")
sx = ax.secondary_xaxis("top", functions=(p2E, E2p))
sx.set_xlabel(r"$E$ (two-meson energy)", fontsize=8)
sx.set_xticks([4.8, 4.9, 5.0, 5.1])
ax.legend(**LEG)
fig.savefig("data/round2_fixfigs_cgkel_phase.pdf", dpi=200)
print(f"wrote data/round2_fixfigs_cgkel_phase.pdf: {len(pts)} levels, "
      f"window p <= {pwc:.3f}, crossing {paren(Ec, Ece, 3)} at p = {pc:.3f}, "
      f"MM' threshold at p = {p_inel:.3f}, collision at p = {KBAR:.3f}, "
      f"E = {float(p2E(KBAR)):.3f}, delta there {d_at:.3f}")
