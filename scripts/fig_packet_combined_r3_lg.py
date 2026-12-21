"""One figure for the wavepacket tensor: hardware, its same-pipeline MPS
reference, and the t <= 8 emulation of the boosted and rest packets
(audit-board card VIZ-02 rev 3: rest-packet column dropped, one colour scale per row,
matched cuts; replaces hw_t3_tensor_v2 and the two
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

OUT = "data/fig_packet_combined_r3_lg"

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
V8 = np.abs(B["W"]).max()
O1 = max(np.abs(odd(W_hw)).max(), np.abs(odd(W_ref)).max())
O8 = np.abs(odd(B["W"])).max()
print(f"scales: W t<=3 {V1:.3f}, W t<=8 {V8:.3f}, odd t<=3 {O1:.3f}, odd t<=8 {O8:.3f}")


# ---------------- rev 3: the t <= 8 column through the hardware pipeline
# (scripts/hw_w00_coarse.py: Re G, sigma_x' = N_x/2, sigma_t = t_max/2, Delta t = Delta x = 0.5,
# first time weighted 1/2), so that only t_max differs from the MPS t <= 3 column.
def hw_pipeline_t8():
    d = np.load("data/w_meson_ns50_k1.26_v3.npz")
    ns, vc = int(d["ns"]), int(d["center"])
    lat = Z2Lattice(ns, pbc=True)
    g_vac = analysis.subtract(d["corr_vac"], None, d["one_pt_vac"], complex(d["insert_1pt_vac"]))[:, :ns]
    g_wp = analysis.subtract(d["corr_wp"], None, d["one_pt_wp"], complex(d["insert_1pt_wp"]))[:, :ns]
    G = (g_wp - g_vac).real
    times = d["times"]
    x0 = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)
    ks = np.arange(-lat.nx, lat.nx + 1)
    q1 = 2 * np.pi * ks / lat.nx
    sig_x = lat.nx / 2.0

    def tr(sig_t, tmax, only=None):
        sel = times <= tmax + 1e-9
        if only is not None:
            sel &= np.isin(np.round(times, 6), np.round(only, 6))
        tt = times[sel]
        wt = analysis.time_window(tt, sig_t, "gauss").copy()
        wt[0] *= 0.5
        wx = np.exp(-x0 ** 2 / (2 * sig_x ** 2))[None, :]
        et = np.exp(1j * np.outer(q0h, tt))
        ex = np.exp(-1j * np.outer(x0, q1))
        return 2 * np.real(0.25 * (et @ ((wt[:, None] * wx) * G[sel]) @ ex))
    # check: t <= 3, sigma_t = 1.5, no mask, |q1| <= pi reproduces the stored W_ref where unmasked
    W3 = tr(1.5, 3.0, only=w["times"])
    inn = np.abs(ks) <= lat.nx // 2
    print(f"t<=3 check vs stored W_ref: max |dW| = {np.abs(W3[:, inn] - W_ref).max():.2e} (mask differs)")
    Ws = [tr(f * 4.0, 8.0) for f in (0.75, 1.0, 1.5)]
    return dict(q1=q1, ks=ks, W=Ws[1], spread=np.ptp(np.stack(Ws), axis=0), W3=W3)


P8 = hw_pipeline_t8()
B = dict(B, W=P8["W"], spread=P8["spread"], ks=P8["ks"])
q0m, q1m = q0h, P8["q1"]
V8 = np.abs(B["W"]).max()
O8 = np.abs(odd(B["W"])).max()
print(f"rev3 scales: W t<=8 (hw pipeline) {V8:.3f}, odd {O8:.3f}")

# ---------------- figure (rev 3: one colour scale per row, matched cuts)
VW = max(V1, V8)
VO = max(O1, O8)
FS = 7.5
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS + 0.5,
                     "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5})
fig = plt.figure(figsize=(7.0, 4.9))
outer = fig.add_gridspec(2, 1, height_ratios=[2.0, 0.95], hspace=0.25,
                         left=0.062, right=0.935, top=0.953, bottom=0.075)
gs = outer[0].subgridspec(2, 4, width_ratios=[1, 1, 1, 0.055], hspace=0.10, wspace=0.10)
gs_cut = outer[1].subgridspec(1, 2, wspace=0.08)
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


cols = [(q0h, q1h, W_hw, True), (q0h, q1h, W_ref, True), (q0m, q1m, B["W"], False)]
titles = [dev("kingston") + r", $t\leq3$", r"MPS, $t\leq3$", r"MPS, $t\leq8$"]
axes = np.empty((2, 3), object)
for r in range(2):
    for c, (q0, q1, W, hw) in enumerate(cols):
        ax = fig.add_subplot(gs[r, c])
        axes[r, c] = ax
        Z = W if r == 0 else odd(W)
        pm = heat(ax, q0, q1, Z, VW if r == 0 else VO, outside=hw)
        if c == 2:
            cb = fig.colorbar(pm, cax=fig.add_subplot(gs[r, 3]))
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
for c in (1,):
    axes[1, c].text(0.04, 0.96, r"template, $A\equiv1$", transform=axes[1, c].transAxes,
                    fontsize=FS - 0.5, va="top", bbox=box)

# ---------------- cuts: the same three q1 in both panels, three more beyond pi for t <= 8
KS = [3, 5, 9]                    # q1 = 0.75, 1.26 (= k0), 2.26, on both grids
KX = [14, 16, 20]                # q1 = 3.52, 4.02, 5.03, only on the t <= 8 grid (|q1| > pi)
CC = ["0.40", OI[0], OI[5]]
CX = [OI[2], OI[1], OI[3]]
axc = fig.add_subplot(gs_cut[0, 0])
axm = fig.add_subplot(gs_cut[0, 1], sharey=axc)
for i, k in enumerate(KS):
    j = int(np.argmin(np.abs(q1h - q1m[B["ks"] == k][0])))
    assert abs(q1h[j] - q1m[B["ks"] == k][0]) < 1e-9
    tot = w["W_err"] + w["band"][:, j] / 2
    axc.fill_between(q0h, W_hw[:, j] - tot, W_hw[:, j] + tot, color=CC[i], alpha=0.18, lw=0)
    lab = rf"$q^1={q1h[j]:.2f}$" + (r"$\,=k_0$" if k == 5 else "")
    axc.plot(q0h, W_hw[:, j], color=CC[i], lw=1.2, label=lab)
    axc.plot(q0h, W_ref[:, j], color=CC[i], lw=0.9, ls="--")
for i, k in enumerate(KS + KX):
    j = int(np.where(B["ks"] == k)[0][0])
    col = (CC + CX)[i]
    axm.fill_between(q0m, B["W"][:, j] - B["spread"][:, j] / 2, B["W"][:, j] + B["spread"][:, j] / 2,
                     color=col, alpha=0.18, lw=0)
    axm.plot(q0m, B["W"][:, j], color=col, lw=1.2, label=(rf"$q^1={q1m[j]:.2f}$" if k in KX else None))
    if k in KS:      # same pipeline, same unmasked G, only t_max = 3
        axm.plot(q0m, P8["W3"][:, j], color=col, lw=0.9, ls=":")
for a in (axc, axm):
    a.axhline(0, color="0.6", lw=0.6)
    a.set_xlim(-1, 6)
    a.set_xlabel(r"$q^0$", labelpad=1)
    a.tick_params(length=2, pad=1.5)
axc.set_ylabel(r"$W^{00}$", labelpad=1)
plt.setp(axm.get_yticklabels(), visible=False)
axc.set_title(r"cuts, $t\leq3$ (solid: " + dev("kingston") + r", dashed: MPS)", pad=3)
axm.set_title(r"cuts, MPS (solid: $t\leq8$, dotted: $t\leq3$)", pad=3)
axc.legend(fontsize=FS - 1, loc="upper right", handlelength=1.4, frameon=False)
axm.legend(fontsize=FS - 1, loc="upper right", handlelength=1.4, frameon=False,
           title=r"$|q^1|>\pi$ only", title_fontsize=FS - 1)

# bottom panels: each 1.5 heat-map columns wide, spanning the three maps
fig.canvas.draw()
x0_, x1_ = axes[1, 0].get_position().x0, axes[1, 2].get_position().x1
gap = 0.02
half = (x1_ - x0_ - gap) / 2
for a, xa in ((axc, x0_), (axm, x0_ + half + gap)):
    p = a.get_position()
    a.set_position([xa, p.y0, half, p.height])

fig.savefig(OUT + ".pdf", dpi=300)
fig.savefig(OUT + ".png", dpi=200)
print("wrote", OUT + ".pdf", OUT + ".png")

# ---------------- numbers quoted in the text for the t <= 8 column (written for VIZ-02 rev 3)
Wt, Sp, kk = B["W"], B["spread"], B["ks"]
reg = (q0m > -1.0) & (q0m < 1.2)
lines = []
pk = Wt[reg].max(axis=0)                     # ridge maximum at each q1
qs = q0m[reg][Wt[reg].argmax(axis=0)]
for side in (+1, -1):
    m = (kk * side > 0)
    jj = np.where(m)[0][np.argmax(pk[m])]
    i = np.where(reg)[0][Wt[reg, jj].argmax()]
    lines.append(f"side {side:+d}: ridge max {Wt[i, jj]:.3f} at q1={q1m[jj]:.2f}, q0={q0m[i]:.2f}, "
                 f"band half-width/peak {Sp[i, jj] / 2 / Wt[i, jj]:.3f}")
for k in (3, 5, 9, 12, 14, 16, 20, 25, -25, -20, -16, -14, -12, -9, -5, -3):
    j = int(np.where(kk == k)[0][0])
    i = np.where(reg)[0][Wt[reg, j].argmax()]
    lines.append(f"q1={q1m[j]:+.2f}: ridge peak {Wt[i, j]:.3f} at q0={q0m[i]:+.2f}, "
                 f"band half-width/peak {Sp[i, j] / 2 / Wt[i, j]:.3f}")
edge = max(pk[kk == 25][0], pk[kk == -25][0])
lines.append(f"at |q1|=2pi: {pk[kk == 25][0]:.3f}, {pk[kk == -25][0]:.3f} = "
             f"{pk[kk == 25][0] / pk.max():.3f}, {pk[kk == -25][0] / pk.max():.3f} of max {pk.max():.3f}")
big = pk > 0.5 * pk.max()
lines.append("ridge q0 of peaks where peak > half max: " + f"{qs[big].min():+.2f} .. {qs[big].max():+.2f}")
lines.append(f"half-width/peak at each q1 ridge maximum, peak > half max: "
             f"{min(Sp[np.where(reg)[0][Wt[reg, j].argmax()], j] / 2 / pk[j] for j in np.where(big)[0]):.3f} .. "
             f"{max(Sp[np.where(reg)[0][Wt[reg, j].argmax()], j] / 2 / pk[j] for j in np.where(big)[0]):.3f}")
open(OUT + "_numbers.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
