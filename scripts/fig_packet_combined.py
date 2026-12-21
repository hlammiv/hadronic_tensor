"""One figure for the wavepacket tensor: hardware, its same-pipeline MPS
reference, and the t <= 8 emulation of the boosted and rest packets
(audit-board card VIZ-02; replaces hw_t3_tensor_v2 and the two
w_meson_ns50_*_v3_W_fullzone panels).

Rows: W00(q0, q1) and its odd-in-q1 projection [W(q1) - W(-q1)]/2.
Columns: ibm_kingston boosted packet (t <= 3) | MPS same times, windows and
mask | MPS boosted t <= 8 | MPS rest t <= 8.  Bottom: fixed-q1 cuts, the
hardware with shot-plus-window bands and the same-pipeline MPS dashed (left),
the t <= 8 emulation with window bands, rest packet dashed (right).

The two pipelines use different time and space windows (sigma_t = 1.5,
sigma_x' = N_x/2 on Re G for the hardware; sigma_t = 8/3, sigma_x' = N_x/6 on
complex G for t <= 8), so W has a different normalization in each, and each
pair of columns has its own colour scale.

Inputs (no phoenix or chicago data):
  data/hw_w00_coarse_t3.npz      hardware tensor, scripts/hw_w00_coarse.py,
                                 from ibm_kingston jobs data/hw/job_tier3*.npz
                                 and data/hw/sq_bits_kingston.npz
  data/w_meson_ns50_k{0.00,1.26}_v3.npz   MPS production correlators

The transform of the t <= 8 maps is that of scripts/analyze_w_meson_fullzone.py
(the old fig:wpheat); A_rest is htensor.asymmetry.amplitude on those maps, and
A is read from the hardware tensor file.

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/fig_packet_combined.py
writes data/fig_packet_combined.{pdf,png}.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from htensor import Z2Lattice, analysis, asymmetry
from htensor.analysis import onesided_ft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI, OI_DIV, dev  # noqa: E402

OUT = "data/fig_packet_combined"

# ---------------- hardware tensor and its same-pipeline reference
w = np.load("data/hw_w00_coarse_t3.npz")
q0h, q1h = w["q0"], w["q1"]
W_hw, W_ref = w["W_hw"], w["W_ref"]
A_hw = (float(w["A_hat"]), float(w["A_err"]), float(w["A_sys"]))

# ---------------- t <= 8 emulation, full staggered zone (as the old fig:wpheat)
FACT = (0.75, 1.0, 1.5)


def mps_fullzone(tag):
    d = np.load(f"data/w_meson_ns50_{tag}_v3.npz")
    ns, vc = int(d["ns"]), int(d["center"])
    lat = Z2Lattice(ns, pbc=True)
    times = d["times"]
    prod_wp = d["one_pt_wp"][:, :ns] * complex(d["insert_1pt_wp"])
    prod_vac = d["one_pt_vac"][:, :ns] * complex(d["insert_1pt_vac"])
    G = (d["corr_wp"][:, :ns] - prod_wp) - (d["corr_vac"][:, :ns] - prod_vac)
    x0 = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)
    q0 = np.arange(-1.0, 6.001, 0.04)
    ks = np.arange(-lat.nx, lat.nx + 1)
    q1 = 2 * np.pi * ks / lat.nx
    Ws = [onesided_ft(times, x0, G, q0, q1, f * times[-1] / 3, f * lat.nx / 6, 0.5, 0.5)
          for f in FACT]
    return dict(q0=q0, q1=q1, ks=ks, W=Ws[1], Ws=Ws, spread=np.ptp(np.stack(Ws), axis=0),
                times=times, nx=lat.nx)


R, B = mps_fullzone("k0.00"), mps_fullzone("k1.26")
q0m, q1m = B["q0"], B["q1"]
inner = np.abs(B["ks"]) <= B["nx"] // 2
# consistency with the stored |q1| <= pi maps of the published analysis
for tag, M in (("k0.00", R), ("k1.26", B)):
    st = np.load(f"data/w_meson_ns50_{tag}_v3_W.npz")["W"].real
    print(f"{tag}: max |W - stored W| on |q1|<=pi = {np.abs(M['W'][:, inner] - st).max():.1e}")
# rest-packet null on the t <= 8 windows (|q1| <= pi, the grid of the published number)
A_rest = [asymmetry.amplitude(R["Ws"][i][:, inner], B["Ws"][i][:, inner], q0m) for i in range(3)]
print("A_rest (t<=8; window x0.75, x1, x1.5):", np.round(A_rest, 3))
# A from the stored hardware tensor, recomputed as a check
print(f"A_hw stored {A_hw[0]:.4f}, recomputed {asymmetry.amplitude(W_hw, W_ref, q0h):.4f}")

odd = asymmetry.odd
V1 = max(np.abs(W_hw).max(), np.abs(W_ref).max())
V8 = max(np.abs(B["W"]).max(), np.abs(R["W"]).max())
O1 = max(np.abs(odd(W_hw)).max(), np.abs(odd(W_ref)).max())
O8 = max(np.abs(odd(B["W"])).max(), np.abs(odd(R["W"])).max())
print(f"scales: W t<=3 {V1:.3f}, W t<=8 {V8:.3f}, odd t<=3 {O1:.3f}, odd t<=8 {O8:.3f}")

# ---------------- figure
FS = 7.5
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS + 0.5,
                     "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5})
fig = plt.figure(figsize=(7.0, 4.5))
outer = fig.add_gridspec(2, 1, height_ratios=[2.0, 0.80], hspace=0.27,
                         left=0.062, right=0.935, top=0.953, bottom=0.078)
gs = outer[0].subgridspec(2, 7, width_ratios=[1, 1, 0.055, 0.30, 1, 1, 0.055],
                          hspace=0.10, wspace=0.10)
gs_cut = outer[1].subgridspec(1, 2, wspace=0.17)
YT = [-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi]
YL = [r"$-2\pi$", r"$-\pi$", r"$0$", r"$\pi$", r"$2\pi$"]
QMAX = np.pi + 0.5 * (q1h[1] - q1h[0])


def heat(ax, q0, q1, Z, vmax, outside=False):
    pm = ax.pcolormesh(q0, q1, Z.T, cmap=OI_DIV, vmin=-vmax, vmax=vmax,
                       shading="nearest", rasterized=True)
    ax.set_ylim(-2 * np.pi - 0.13, 2 * np.pi + 0.13)
    ax.set_xlim(-1.0, 6.0)
    ax.set_yticks(YT)
    ax.grid(False)
    if outside:         # the t <= 3 grid stops at |q1| = pi
        for lo, hi in ((QMAX, 7), (-7, -QMAX)):
            ax.axhspan(lo, hi, facecolor="0.95", edgecolor="0.80", hatch="////", lw=0)
    else:
        for s in (-np.pi, np.pi):
            ax.axhline(s, color="0.35", lw=0.6, ls="--")
    return pm


cols = [(q0h, q1h, W_hw, True), (q0h, q1h, W_ref, True),
        (q0m, q1m, B["W"], False), (q0m, q1m, R["W"], False)]
gcol = [0, 1, 4, 5]
titles = [dev("kingston") + r", $t\leq3$", r"MPS, $t\leq3$",
          r"MPS, $t\leq8$", r"MPS rest, $t\leq8$"]
axes = np.empty((2, 4), object)
for r in range(2):
    for c, (q0, q1, W, hw) in enumerate(cols):
        ax = fig.add_subplot(gs[r, gcol[c]])
        axes[r, c] = ax
        Z = W if r == 0 else odd(W)
        vmax = (V1 if c < 2 else V8) if r == 0 else (O1 if c < 2 else O8)
        pm = heat(ax, q0, q1, Z, vmax, outside=hw)
        if c in (1, 3):
            cb = fig.colorbar(pm, cax=fig.add_subplot(gs[r, gcol[c] + 1]))
            cb.ax.tick_params(labelsize=FS - 1, length=2, pad=1)
            cb.set_label(r"$W^{00}$" if r == 0 else r"$W^{00}_{\rm odd}$", labelpad=1)
        if c == 0:
            ax.set_yticklabels(YL)
            ax.set_ylabel(r"$q^1$", labelpad=0)
        else:
            ax.set_yticklabels([])
        if r == 0:
            ax.set_title(titles[c], pad=3)
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$q^0$", labelpad=1)
        ax.tick_params(length=2, pad=1.5)

box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
axes[1, 0].text(0.04, 0.96, rf"$A={A_hw[0]:.2f}\pm{A_hw[1]:.2f}\pm{A_hw[2]:.2f}$",
                transform=axes[1, 0].transAxes, fontsize=FS - 0.5, va="top", bbox=box)
axes[1, 1].text(0.04, 0.96, r"template, $A\equiv1$", transform=axes[1, 1].transAxes,
                fontsize=FS - 0.5, va="top", bbox=box)
axes[1, 2].text(0.04, 0.96, r"template, $A\equiv1$", transform=axes[1, 2].transAxes,
                fontsize=FS - 0.5, va="top", bbox=box)
axes[1, 3].text(0.04, 0.96, rf"$A_{{\rm rest}}={A_rest[1]:.2f}$", transform=axes[1, 3].transAxes,
                fontsize=FS - 0.5, va="top", bbox=box)

# ---------------- cuts
CC = ["0.40", OI[0], OI[5]]   # q1 = 0.75, 1.26, 2.26
axc = fig.add_subplot(gs_cut[0, 0])
for i, j in enumerate((15, 17, 21)):
    col = CC[i]
    tot = w["W_err"] + w["band"][:, j] / 2
    axc.fill_between(q0h, W_hw[:, j] - tot, W_hw[:, j] + tot, color=col, alpha=0.18, lw=0)
    lab = (rf"$q^1={q1h[j]:.2f}=k_0$" if j == 17 else rf"$q^1={q1h[j]:.2f}$")
    axc.plot(q0h, W_hw[:, j], color=col, lw=1.2, label=lab)
    axc.plot(q0h, W_ref[:, j], color=col, lw=0.9, ls="--")
axc.axhline(0, color="0.6", lw=0.6)
axc.set_xlim(-1, 6)
axc.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])
axc.set_xlabel(r"$q^0$", labelpad=1)
axc.set_ylabel(r"$W^{00}$", labelpad=1)
axc.set_title(r"cuts, $t\leq3$ (solid: " + dev("kingston") + r", dashed: MPS)", pad=3)
axc.legend(fontsize=FS - 1, loc="upper right", handlelength=1.4, framealpha=0.9)

axm = fig.add_subplot(gs_cut[0, 1])
for i, k in enumerate((5, 12, 16, 20)):
    j = int(np.where(B["ks"] == k)[0][0])
    col = [OI[0], OI[2], OI[1], OI[3]][i]   # q1 = 1.26 shares its colour with the left panel
    axm.fill_between(q0m, B["W"][:, j] - B["spread"][:, j] / 2, B["W"][:, j] + B["spread"][:, j] / 2,
                     color=col, alpha=0.18, lw=0)
    axm.plot(q0m, B["W"][:, j], color=col, lw=1.2, label=rf"$q^1={q1m[j]:.2f}$")
    axm.plot(q0m, R["W"][:, j], color=col, lw=0.9, ls="--")
axm.axhline(0, color="0.6", lw=0.6)
axm.set_xlim(-1, 6)
axm.set_yticks([-0.5, 0, 0.5, 1, 1.5])
axm.set_xlabel(r"$q^0$", labelpad=1)
axm.set_title(r"cuts, MPS $t\leq8$ (solid: boosted, dashed: rest)", pad=3)
axm.legend(fontsize=FS - 1, loc="upper right", handlelength=1.4, framealpha=0.9)
for a in (axc, axm):
    a.tick_params(length=2, pad=1.5)

# align the cut panels with the heat-map columns above
fig.canvas.draw()
pL0, pL1, pR0, pR1 = (axes[1, 0].get_position(), axes[1, 1].get_position(),
                      axes[1, 2].get_position(), axes[1, 3].get_position())
for a, x0_, x1_ in ((axc, pL0.x0, pL1.x1), (axm, pR0.x0, pR1.x1)):
    p = a.get_position()
    a.set_position([x0_, p.y0, x1_ - x0_, p.height])

fig.savefig(OUT + ".pdf", dpi=300)
fig.savefig(OUT + ".png", dpi=200)
print("wrote", OUT + ".pdf", OUT + ".png")
