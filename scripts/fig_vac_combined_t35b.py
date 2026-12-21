# t35b copy of fig_vac_combined_t35.py (2026-12-21): BOTH sizes to t <= 3.5 (each merged with its
# 2026-12-21 t = 3.5 run, scripts/kingston_j1vac_t35b_common.py), panel (c) from vac_tensor_direct_zc00_t35b.npz.  Styling as v2 (frameless in-axis legends, grid on (b), no MPS map).
"""Combined vacuum figure (paper fig:hwvac): hardware with its emulated reference.

(a) ibm_kingston zero-momentum G(t) = sum_{|b-c|<=3} C11(b, t) at N_s = 20 and 50 with the
    damped-cosine fits, and the ideal circuit (as scripts/kingston_j1vac_figure.py).
(b) Dispersion.  Background: MPS (t <= 8, dt = 0.1) W00_vac(q0, q1) at N_s = 50, normalized to its
    maximum at each q1 (window as scripts/plot_w00_vacuum.py, sigma_t = t_max / 3, sigma_x = N_x / 6),
    now over 0 <= q1 <= 2 pi.  On top: hardware omega(q1) from the damped-cosine fits, the ideal
    circuit through the same fits, and the ED single-meson energies at N_s = 8 and 10
    (data/kingston_j1vac_2026-12-20/vac_j1_spectral_weights_ns{8,10}.txt, largest-weight state).
    q1 is per spatial site in both, q1 = 2 pi j / N_x.
(c) Re sigma(omega).  Hardware W11(omega, 0) / (2 omega) at N_s = 20 and 50 (68 % bands, from
    data/kingston_j1vac_2026-12-20/vac_tensor_direct_zc00.npz as scripts/kingston_vac_sigma.py),
    the ideal circuit through the same window (dashed), and the MPS t <= 8 conductivity
    omega W00 / (2 qhat^2) at the three smallest nonzero momenta, no spatial window
    (as scripts/kubo_conductivity_allowedq.py --xwindow none --norm kubo).

Inputs: raw bits data/hw/runs/kingston/2026-12-20/raw/, MPS data/mps/runs/vacuum/2026-12-18_tmax8/
w00_vac_ns50_tmax8.npz.  Outputs: OUT.{pdf,png} and OUT_numbers.txt (refuses to overwrite).

usage: PYTHONPATH=. python scripts/fig_vac_combined.py [OUT_STEM]
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI, dev  # noqa: E402
import kingston_j1vac_figure as K  # noqa: E402  (damped, WIN)
import kingston_j1vac_t35b_common as KC  # noqa: E402  (per_bond, fit on per-N_s grids)
from htensor import Z2Lattice, analysis  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "data/kingston_j1vac_2026-12-20/fig_vac_combined_t35b"
for ext in (".pdf", ".png", "_numbers.txt"):
    if os.path.exists(OUT + ext):
        sys.exit(f"{OUT + ext} exists; not overwriting")
D = "data/kingston_j1vac_2026-12-20"
MPS = "data/mps/runs/vacuum/2026-12-18_tmax8/w00_vac_ns50_tmax8.npz"
M_ED = 2.7452
BLUE, ORANGE = OI[0], OI[1]
HW = dict(ms=3.4, mec="white", mew=0.5, elinewidth=0.7, capsize=1.2, lw=0)
MPSC = "0.45"
log = []

# ---------------------------------------------------------------- MPS emulation
d = np.load(MPS)
ns_m, vc = int(d["ns"]), int(d["vc"])
lat = Z2Lattice(ns_m, pbc=True)
times = d["times"]
c_conn = analysis.subtract(d["corr"], None, d["probe_1pt"], complex(d["insert_1pt"]))
x = analysis.ring_fold((np.arange(ns_m) - vc) / 2, lat.nx)
tf, cf = analysis.complete_time(analysis.CorrelatorGrid(times, x, c_conn))
st, sx = times[-1] / 3.0, lat.nx / 6.0
# (b) map over the full zone, production window
q0m = np.arange(1.9, 3.701, 0.01)
q1m = 2 * np.pi * np.arange(0, lat.nx + 1) / lat.nx
Wm = analysis.windowed_ft(tf, x, cf, q0m, q1m, st, sx).real
Wn = Wm / Wm.max(axis=0, keepdims=True)
i_ = Wm.argmax(axis=0)                     # parabolic refinement of the grid maximum
y0, y1, y2 = (Wm[i_ + o, np.arange(len(q1m))] for o in (-1, 0, 1))
ridge = q0m[i_] + 0.5 * (q0m[1] - q0m[0]) * (y0 - y2) / (y0 - 2 * y1 + y2)
log.append("MPS W00 ridge (normalized map maximum) q1 -> q0: "
           + ", ".join(f"{a:.3f}:{b:.2f}" for a, b in zip(q1m, ridge)))
# (c) conductivity, no spatial window, kubo normalization
q0s = np.arange(0.9, 4.601, 0.005)
ks = np.array([1, 2, 3])
q1s = 2 * np.pi * ks / lat.nx
qh2 = 4 * np.sin(q1s / 4) ** 2
Ws = analysis.windowed_ft(tf, x, cf, q0s, q1s, st, 1e9).real
sig_m = 0.5 * q0s[:, None] * Ws / qh2[None, :]
log.append("MPS sigma peaks (k=1,2,3): " + ", ".join(
    f"{sig_m[:, j].max():.4f} at {q0s[sig_m[:, j].argmax()]:.3f}" for j in range(3)))

# ---------------------------------------------------------------- ED meson energies
ed = {}
for n in (8, 10):
    for line in open(f"{D}/vac_j1_spectral_weights_ns{n}.txt"):
        if "q1 =" in line:
            q = float(line.split("q1 =")[1].split(":")[0])
            ed[round(q, 3)] = float(line.split(":")[1].split("(")[0])
q_ed = np.array(sorted(ed))
e_ed = np.array([ed[q] for q in q_ed])
log.append("ED (N_s=8, 10) q1:E " + ", ".join(f"{a:.3f}:{b:.3f}" for a, b in zip(q_ed, e_ed)))

# ---------------------------------------------------------------- figure
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 2.45), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1.08, 1]})
tt = np.linspace(0, 3.55, 350)
for ns, col, mk in ((20, BLUE, "o"), (50, ORANGE, "s")):
    Cm, Vm, Ce, dd, TS = KC.per_bond(ns)
    win = np.abs(dd) <= K.WIN
    G, Ge, Gx = Cm[:, win].sum(1), np.sqrt(Vm[:, win].sum(1)), Ce[:, win].sum(1)
    p, sw = KC.fit(G, Ge, TS)
    off = -0.04 if ns == 20 else 0.04
    a1.errorbar(TS + off, G, Ge, fmt=mk, color=col, zorder=4, **HW)
    a1.plot(tt, K.damped(tt, *p), "--", color=col, lw=1.0, zorder=3)
    log.append(f"N_s={ns} (t<={TS[-1]}): G(t) fit omega = {p[1]:.4f}({sw:.4f}), gamma = {p[3]:.3f}")
    if ns == 20:
        pe, _ = KC.fit(Gx, None, TS)
        a1.plot(tt, K.damped(tt, *pe), "-", color="k", lw=1.1, zorder=2)
        log.append(f"ideal circuit G(t) omega = {pe[1]:.4f}")
    qs, w_hw, w_err, w_ex = [], [], [], []
    for m in range(0, ns // 2 + 1):
        q = 2 * np.pi * m / ns
        ph = np.cos(q * dd) * win
        ph_, se_ = KC.fit(Cm @ ph, np.sqrt(Vm @ ph ** 2), TS)
        pe_, _ = KC.fit(Ce @ ph, None, TS)
        qs.append(2 * q); w_hw.append(abs(ph_[1])); w_err.append(se_); w_ex.append(abs(pe_[1]))
    qs = np.array(qs)
    a2.errorbar(qs, w_hw, w_err, fmt=mk, color=col, zorder=5, **HW)
    if ns == 50:
        a2.plot(qs, w_ex, "-", color="k", lw=1.1, zorder=4)
        log.append("ideal circuit omega(q1): " + ", ".join(f"{a:.3f}:{b:.3f}" for a, b in zip(qs, w_ex)))
    log.append(f"hardware N_s={ns} omega(q1): " + ", ".join(
        f"{a:.3f}:{b:.3f}({c:.3f})" for a, b, c in zip(qs, w_hw, w_err)))

# (a)
a1.axhline(0, color="0.6", lw=0.6, zorder=1)
a1.set_xlabel(r"$t$")
a1.set_ylabel(r"$\Sigma_{b}\,C^{11}(b,t)$", labelpad=1)
a1.set_xlim(0.2, 3.7)
a1.set_ylim(-0.6, 0.45)   # t35b: room for the legend below the curves
a1.text(0.03, 0.96, "(a)", transform=a1.transAxes, va="top")
a1.text(0.97, 0.96, dev("kingston"), transform=a1.transAxes, va="top", ha="right", fontsize=7)

# (b)
# v2 (2026-12-21): MPS map dropped; at t<=8 the line is wider than the panel, so it read as a shadow
a2.plot(q1m, ridge, "-", color=MPSC, lw=0.8, zorder=3)
a2.plot(q_ed, e_ed, "D", ms=3.6, mfc="white", mec="0.25", mew=0.8, lw=0, zorder=6)
a2.set_xlim(-0.15, 2 * np.pi + 0.15)
a2.set_ylim(2.62, 3.36)
a2.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
a2.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
a2.set_xlabel(r"$q^1$")
a2.set_ylabel(r"$\omega$", labelpad=1)
a2.text(0.03, 0.96, "(b)", transform=a2.transAxes, va="top")

# (c)
z = np.load(f"{D}/vac_tensor_direct_zc00_t35b.npz")
q0h = z["q0"]
for j in range(3):
    a3.plot(q0s, sig_m[:, j], "-", color=MPSC, lw=0.6, zorder=2)
for ns, col in ((20, BLUE), (50, ORANGE)):
    w, lo, hi, iw = (z[f"{k}_ns{ns}_k0"] for k in ("w11", "lo11", "hi11", "i11"))
    s, slo, shi, si = w / (2 * q0h), lo / (2 * q0h), hi / (2 * q0h), iw / (2 * q0h)
    a3.fill_between(q0h, slo, shi, color=col, alpha=0.25, lw=0, zorder=3)
    a3.plot(q0h, s, "-", color=col, lw=1.2, zorder=4)
    i, ii = s.argmax(), si.argmax()
    log.append(f"hardware sigma N_s={ns}: max {s[i]:.4f} [{slo[i]:.4f},{shi[i]:.4f}] at {q0h[i]:.3f}; "
               f"ideal {si[ii]:.4f} at {q0h[ii]:.3f}; ratio {s[i] / si[ii]:.3f}; "
               f"integral {np.trapezoid(s, q0h):.4f} (ideal {np.trapezoid(si, q0h):.4f})")
    if ns == 20:
        a3.plot(q0h, si, "--", color="k", lw=1.0, zorder=5)
a3.axvline(M_ED, color="0.3", lw=0.7, ls=":", zorder=1)
a3.text(M_ED - 0.07, 0.228, r"$\omega=M$", color="0.25", fontsize=7, va="top", ha="right")
a3.set_xlim(1.0, 4.5)
a3.set_ylim(0, 0.235)
a3.set_xlabel(r"$\omega$")
a3.set_ylabel(r"$\mathrm{Re}\,\sigma(\omega)$", labelpad=1)
a3.text(0.03, 0.96, "(c)", transform=a3.transAxes, va="top")
log.append("MPS sigma integral over the hardware range (k=1): "
           f"{np.trapezoid(sig_m[(q0s >= 1) & (q0s <= 4.5), 0], q0s[(q0s >= 1) & (q0s <= 4.5)]):.4f}")

L = plt.Line2D
handles = [
    L([], [], marker="o", color=BLUE, mec="white", mew=0.5, ms=4.2, lw=0),
    L([], [], marker="s", color=ORANGE, mec="white", mew=0.5, ms=4.2, lw=0),
    L([], [], color="0.35", lw=1.0, ls="--"),
    L([], [], color="k", lw=1.1),
    L([], [], color="k", lw=1.0, ls="--"),
    L([], [], color=MPSC, lw=0.8),
    L([], [], marker="D", mfc="white", mec="0.25", mew=0.8, ms=3.6, lw=0),
]
kw = dict(frameon=False, fontsize=6.6, handletextpad=0.4, handlelength=1.6, borderaxespad=0.3, labelspacing=0.3)
a1.legend(handles[:4], [r"$N_s=20$", r"$N_s=50$", "fit", "ideal circuit"], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=0.9, **kw)  # t35b: below the curves
a2.legend([handles[3], handles[5], handles[6]], ["ideal circuit", r"MPS peak, $t\leq8$", r"ED $E(q^1)$"],
          loc="lower right", **kw)
a3.legend([handles[4], handles[5]], ["ideal circuit", r"MPS, $t\leq8$"], loc="upper right", **kw)
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=200)
open(OUT + "_numbers.txt", "w").write("# fig_vac_combined_t35b.py\n" + "\n".join(log) + "\n")
print("\n".join(log))
print("wrote", OUT + ".pdf", OUT + ".png", OUT + "_numbers.txt")
