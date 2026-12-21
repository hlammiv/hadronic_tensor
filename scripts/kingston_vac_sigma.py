"""Optical conductivity of the vacuum from the ibm_kingston J1J1 data (2026-12-20 runs).

Kubo (paper eq:kubo): Re sigma(omega) = lim_{q->0} omega W00 / (2 qhat^2) = W11(omega, q1 -> 0) / (2 omega),
using W11 = omega^2 W00 / qhat^2.  The J1J1 run measures W11 at q1 = 0 directly, so no limit is taken.

Input: data/kingston_j1vac_2026-12-20/vac_tensor_direct_zc00.npz from scripts/kingston_vac_tensor_direct.py
(W11 at q1 = 0: windowed transform, sigma_t = 1, t <= 3, t = 0 from the per-draw damped-cosine fit;
bands 16-84 % of 200 Monte Carlo draws).  The ideal circuit (dashed) goes through the same route.
Outputs: data/kingston_j1vac_2026-12-20/fig_vac_sigma.{pdf,png}, vac_sigma.txt.
usage: python scripts/kingston_vac_sigma.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI, dev  # noqa: E402

D = "data/kingston_j1vac_2026-12-20"
M_ED = 2.7452          # meson mass, exact diagonalization (paper Sec. II)
z = np.load(f"{D}/vac_tensor_direct_zc00.npz")
q0 = z["q0"]

fig, ax = plt.subplots(figsize=(3.4, 2.5), constrained_layout=True)
lines = []
for ns, c, mk in ((20, OI[0], "o"), (50, OI[1], "s")):
    w, lo, hi, iw = (z[f"{k}_ns{ns}_k0"] for k in ("w11", "lo11", "hi11", "i11"))
    s, slo, shi, si = w / (2 * q0), lo / (2 * q0), hi / (2 * q0), iw / (2 * q0)
    ax.fill_between(q0, slo, shi, color=c, alpha=0.22, lw=0)
    ax.plot(q0, s, "-", color=c, lw=1.3, label=dev("kingston") + rf", $N_s={ns}$")
    if ns == 20:   # the ideal circuit is the same at both sizes to 1e-6 (local correlator)
        ax.plot(q0, si, "--", color="k", lw=1.0, zorder=4)
    i, ii = np.argmax(s), np.argmax(si)
    # error of the peak position from the band edges
    pk = [q0[np.argmax(b)] for b in (slo, shi)]
    lines.append(f"N_s={ns}: peak {s[i]:.4f} [{slo[i]:.4f},{shi[i]:.4f}] at omega={q0[i]:.3f}"
                 f" (band-edge peaks at {pk[0]:.3f}, {pk[1]:.3f}); ideal circuit {si[ii]:.4f} at {q0[ii]:.3f};"
                 f" ratio hw/ideal at peak {s[i] / si[ii]:.3f}")
ax.axvline(M_ED, color="0.4", lw=0.8, ls=":", zorder=0)
ax.text(M_ED + 0.05, 0.01, r"$\omega=M$", color="0.3", fontsize=8)
ax.set_xlim(q0[0], q0[-1])
ax.set_ylim(bottom=0)
ax.set_xlabel(r"$\omega$")
ax.set_ylabel(r"$\mathrm{Re}\,\sigma(\omega)$")
h, l = ax.get_legend_handles_labels()
h += [plt.Line2D([], [], color="k", lw=1.0, ls="--")]
l += ["ideal circuit"]
ax.legend(h, l, frameon=False, fontsize=7, loc="upper right")
fig.savefig(f"{D}/fig_vac_sigma.pdf")
fig.savefig(f"{D}/fig_vac_sigma.png", dpi=200)
open(f"{D}/vac_sigma.txt", "w").write("# Re sigma(omega) = W11(omega, q1=0)/(2 omega), ibm_kingston vacuum J1J1\n"
                                      + "\n".join(lines) + "\n")
print("\n".join(lines))
