"""Round-2 fix pass: regenerate fig:rtlevels (paper/figures/rt_levels_luscher.pdf)
with the refined one-meson dispersion and without the cubic-in-delta curve.

The matrix-pencil levels are NOT recomputed: they are read from
data/rt_levels_luscher.json (scripts/rt_levels_luscher.py, which read the
poles of data/rt_levels_ns{12,16,20}.npz).  What changes is the conversion
E2 -> (p, delta):

  * scripts/rt_levels_luscher.py used the six-knot clamped spline of
    scripts/phase_shifts_v2.py, which is off by up to 4.6e-4 in E for
    k < 1.1 (data/round2_ere.json, prod_dispersion);
  * here the dispersion is the 12-term cosine series in k/2 through the
    unfolded one-meson energies of all volumes, exactly as in
    scripts/round2_ere.py (points read from data/round2_ere.npz), so the
    points are the ones plotted in fig:delta.

P = 0:        p N_x + 2 delta = 2 pi n,  E2 = 2 E(p), branch (-pi/2, pi/2].
P = 2pi/N_x:  E2 = E(k1) + E(P - k1),  k1 N_x + 2 delta = 2 pi n1,
              p_rel = k1 - P/2   (as scripts/rt_levels_luscher.py).

  PYTHONPATH=. python scripts/round2_rtlevels.py
Writes data/round2_rtlevels.json and data/round2_rtlevels.pdf.  Reads only.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI, MARKERS  # noqa: E402

VOLS = (12, 16, 20)
NCOS = 12
ere = np.load("data/round2_ere.npz")
kk, ee = ere["prod_disp_k"], ere["prod_disp_E"]
A = np.cos(np.outer(kk / 2, np.arange(NCOS)))
cc, *_ = np.linalg.lstsq(A, ee, rcond=None)
disp_res = float(np.max(np.abs(A @ cc - ee)))


def E(k):
    return float(np.cos(float(k) / 2 * np.arange(NCOS)) @ cc)


def efold(k):
    """lower branch for any real k (even, 2pi-periodic)."""
    k = abs((float(k) + np.pi) % (2 * np.pi) - np.pi)
    return E(k)


def fold(x):
    return (x + np.pi / 2) % np.pi - np.pi / 2


def delta_p0(E2, L, n):
    p = brentq(lambda q: 2 * E(q) - E2, 1e-9, np.pi)
    return fold((2 * np.pi * n - p * L) / 2), p


def extract_mf(E2, P, L, a):
    lo, hi = P / 2 + 1e-9, P / 2 + np.pi - 1e-9
    f = lambda k: efold(k) + efold(P - k) - E2
    if f(lo) > 0 or f(hi) < 0:
        return None
    k1 = brentq(f, lo, hi, xtol=1e-12)
    return fold((2 * np.pi * a - k1 * L) / 2), k1, 2 * efold(k1 - P / 2)


old = json.load(open("data/rt_levels_luscher.json"))
rows_ed = ere["prod_ref"]                 # ns, E2, p, n, delta (refined)

# ---------------------------------------------------------------- P = 0
pts = []
for q in old["points_p0"]:
    L = q["ns"] // 2
    d_rt, p_rt = delta_p0(q["E2_rt"], L, q["n"])
    d_ed, p_ed = delta_p0(q["E2_ed"], L, q["n"])
    # the ED point must be one of the 16 fig:delta points
    i = int(np.argmin(np.abs(rows_ed[:, 1] - q["E2_ed"])
                      + 10 * (rows_ed[:, 0] != q["ns"])))
    assert abs(rows_ed[i, 2] - p_ed) < 1e-7 and \
        abs(fold(rows_ed[i, 4] - d_ed)) < 1e-7, (q["ns"], q["n"])
    pts.append(dict(ns=q["ns"], n=q["n"], E2_rt=q["E2_rt"], E2_ed=q["E2_ed"],
                    dE=q["E2_rt"] - q["E2_ed"], p_rt=p_rt, p_ed=p_ed,
                    delta_rt=d_rt, delta_ed=d_ed, ddelta=fold(d_rt - d_ed),
                    weight_rel=q["weight_rel"],
                    delta_ed_old=q["delta_ed"], p_ed_old=q["p_ed"]))
dd = np.array([q["ddelta"] for q in pts])
dE = np.array([abs(q["dE"]) for q in pts])
rms = float(np.sqrt(np.mean(dd ** 2)))
worst = int(np.argmax(np.abs(dd)))
rms_wo = float(np.sqrt(np.mean(np.delete(dd, worst) ** 2)))
print(f"dispersion residual {disp_res:.1e}")
print(" ns n  E2_rt      dE         p        delta_rt  delta_ed  diff      w")
for q in pts:
    print(f" {q['ns']:2d} {q['n']}  {q['E2_rt']:.6f}  {q['dE']:+.1e}  "
          f"{q['p_rt']:.5f}  {q['delta_rt']:+.5f}  {q['delta_ed']:+.5f}  "
          f"{q['ddelta']:+.1e}  {q['weight_rel']:.3g}")
print(f"P=0: {len(pts)} levels; max |dE| = {dE.max():.2e}, second largest "
      f"{np.sort(dE)[-2]:.2e}; rms(delta_rt - delta_ed) = {rms:.2e} rad, "
      f"max {np.abs(dd).max():.2e}; rms without the worst level "
      f"(ns={pts[worst]['ns']}, n={pts[worst]['n']}, weight "
      f"{pts[worst]['weight_rel']:.3f}) = {rms_wo:.2e}")
shift = max(abs(fold(q["delta_ed"] - q["delta_ed_old"])) for q in pts)
print(f"largest change of an ED point against the old conversion: "
      f"{shift:.3f} rad")

# ---------------------------------------------------- P = 2pi/N_x (C00)
mf = []
for q in old["points_moving_frame"]:
    L = q["ns"] // 2
    P = 2 * np.pi / L
    r_rt = extract_mf(q["E2_rt"], P, L, q["n1"])
    r_ed = extract_mf(q["E2_ed"], P, L, q["n1"])
    mf.append(dict(ns=q["ns"], P=P, n1=q["n1"], E2_rt=q["E2_rt"],
                   E2_ed=q["E2_ed"], dE=q["E2_rt"] - q["E2_ed"],
                   k1=r_rt[1], p_rel=r_rt[1] - P / 2, Ecm=r_rt[2],
                   delta_rt=r_rt[0], delta_ed=r_ed[0],
                   ddelta=fold(r_rt[0] - r_ed[0]),
                   weight_rel=q["weight_rel"]))
ddm = np.array([q["ddelta"] for q in mf])
print(f"P=2pi/N_x: {len(mf)} levels; max |dE| = "
      f"{max(abs(q['dE']) for q in mf):.2e}; max |ddelta| = "
      f"{np.abs(ddm).max():.2e} (not in the rms)")

# --------------------------------------------------------------- figure
fig, (ax, axr) = plt.subplots(2, 1, figsize=(3.3, 3.9),
                              constrained_layout=True,
                              gridspec_kw=dict(height_ratios=[2.6, 1.0]),
                              sharex=True)
cmap = {ns: (OI[i], MARKERS[i]) for i, ns in enumerate(range(8, 21, 2))}
for ns in sorted(set(rows_ed[:, 0].astype(int))):
    m = rows_ed[:, 0] == ns
    c, mk = cmap[ns]
    ax.plot(rows_ed[m, 2], rows_ed[m, 4], mk, mfc="none", mec=c, ms=6.5,
            mew=0.9, ls="none",
            label=f"ED $N_x={ns//2}$" if ns in VOLS else None, zorder=2)
for ns in VOLS:
    c, mk = cmap[ns]
    sel = [q for q in pts if q["ns"] == ns]
    ax.plot([q["p_rt"] for q in sel], [q["delta_rt"] for q in sel], mk,
            color=c, ms=3.6, ls="none", label=f"$C_{{11}}$ $N_x={ns//2}$",
            zorder=3)
    selm = [q for q in mf if q["ns"] == ns]
    ax.plot([q["p_rel"] for q in selm], [q["delta_rt"] for q in selm], "x",
            color=c, ms=5, mew=1.0, ls="none", zorder=3,
            label=(r"$C_{00}$, $P=2\pi/N_x$" if ns == VOLS[0] else None))
ax.axhline(0, color="0.7", lw=0.6)
ax.axhline(np.pi / 2, color="0.7", lw=0.6, ls=":")
ax.text(2.35, np.pi / 2 - 0.16, r"$\pi/2$", fontsize=9, color="0.4")
ax.set_ylim(-0.95, 1.80)
ax.set_ylabel(r"elastic phase shift $\delta(p)$")
ax.legend(fontsize=5.6, ncol=2, loc="lower left", framealpha=0.9,
          columnspacing=0.6, handletextpad=0.3, labelspacing=0.35,
          borderpad=0.3, handlelength=1.2)
for ns in VOLS:
    c, mk = cmap[ns]
    sel = [q for q in pts if q["ns"] == ns]
    axr.plot([q["p_rt"] for q in sel],
             [max(abs(q["ddelta"]), 1e-12) for q in sel], mk, color=c,
             ms=3.6, ls="none")
    selm = [q for q in mf if q["ns"] == ns]
    axr.plot([q["p_rel"] for q in selm],
             [max(abs(q["ddelta"]), 1e-12) for q in selm], "x", color=c,
             ms=5, mew=1.0, ls="none")
axr.set_yscale("log")
axr.set_ylim(1e-12, 1e-1)
axr.set_yticks([1e-11, 1e-8, 1e-5, 1e-2])
axr.axhline(rms, color="0.35", lw=0.8, ls="--")
mant, expo = f"{rms:.1e}".split("e")
axr.text(0.08, rms / 9,
         rf"rms $= {mant}\times10^{{{int(expo)}}}$ rad", fontsize=6.5,
         color="0.35")
ax.set_xlim(0.0, 2.8)
axr.set_ylabel(r"$|\delta_{\rm rt}-\delta_{\rm ED}|$", fontsize=8)
axr.set_xlabel("relative momentum $p$")
fig.savefig("data/round2_rtlevels.pdf", dpi=200)
print("wrote data/round2_rtlevels.pdf")

json.dump(dict(
    source="levels: data/rt_levels_luscher.json; dispersion and ED points: "
           "data/round2_ere.npz",
    dispersion_max_residual=disp_res, n_p0=len(pts),
    max_abs_dE=float(dE.max()), second_max_abs_dE=float(np.sort(dE)[-2]),
    rms_delta_diff_p0=rms, max_delta_diff_p0=float(np.abs(dd).max()),
    rms_without_worst=rms_wo,
    worst=dict(ns=pts[worst]["ns"], n=pts[worst]["n"],
               weight_rel=pts[worst]["weight_rel"], dE=pts[worst]["dE"],
               p=pts[worst]["p_rt"]),
    max_ed_point_change_vs_old_conversion=float(shift),
    points_p0=pts, points_moving_frame=mf,
    max_abs_ddelta_moving_frame=float(np.abs(ddm).max())),
    open("data/round2_rtlevels.json", "w"), indent=1)
print("wrote data/round2_rtlevels.json")
