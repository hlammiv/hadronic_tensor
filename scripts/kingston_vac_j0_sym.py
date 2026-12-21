"""Vacuum J0J0 (ibm_kingston, 2026-12-20) symmetrized about the insertion, with the
reflection asymmetry as a per-site calibration systematic.

The vacuum C00(d, t) is even in d = x - x0 (ideal-circuit asymmetry < 0.003).  For each
pair (x0 + d, x0 - d) we keep the members with mirror damping kappa >= KMIN, average them,
and take |C(d) - C(-d)| / 2 as the systematic of that pair (pairs with one usable member get
the median asymmetry).  Shot and systematic errors add in quadrature after the Fourier sum.

Inputs as in scripts/kingston_vac_ward_figures.py (j0j0_an20x11, j0j0_an50).
usage: PYTHONPATH=. python scripts/kingston_vac_j0_sym.py OUT_STEM [KMIN]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_vac_ward_figures_lg as W  # noqa: E402
from paper_style import OI, MARKERS, dev  # noqa: E402


FALLBACK = os.environ.get("J0SYM_FALLBACK", "1") == "1"


def sym_data(ns, kmin):
    cname, an = W.J0[ns]
    c = W.J.Cc.load_card(cname)["center"]
    H, E, X, c0, d = W.j0_data(ns)
    Hs, Es, Ss = [], [], []
    for k, t in enumerate(W.T0):
        z = np.load(f"{an}/00_{t}.npz", allow_pickle=True)
        kv = np.array(z["kappa_v"]).ravel()
        if kv.size != ns:
            kv = np.ones(ns)
        bad = kv < kmin
        h, e, s = np.zeros(ns), np.zeros(ns), np.zeros(ns)
        one = np.zeros(ns, bool)
        for x in range(ns):
            xr = (2 * c - x) % ns
            g = sorted({y for y in (x, xr) if not bad[y]})
            if not g and FALLBACK:          # both weak: keep the better member if kappa >= 0.05
                yb = max((x, xr), key=lambda y: kv[y])
                g = [yb] if kv[yb] >= 0.05 else []
            if not g:
                continue
            h[x] = H[k][g].mean()
            e[x] = np.sqrt((E[k][g] ** 2).sum()) / len(g)
            if len(g) == 2:
                s[x] = abs(H[k][x] - H[k][xr]) / 2
            elif x != xr:
                one[x] = True
        if one.any():
            s[one] = np.median(s[~one & (s > 0)])
        Hs.append(h); Es.append(e); Ss.append(s)
        print(f"N_s={ns} t={t:g}: dropped d = {sorted(int(v) for v in d[bad])}, "
              f"median asym {np.median(s[s > 0]):.3f}, median shot {np.median(e[e > 0]):.3f}")
    return np.array(Hs), np.array(Es), np.array(Ss), X, c0, d


def main(out, kmin=0.4):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    for ax, ns, lab in zip(axs, (20, 50), ("(a)", "(b)")):
        H, E, S, X, c0, d0 = sym_data(ns, kmin)
        ms = np.arange(0, ns // 2)
        q1 = 4 * np.pi * ms / ns
        ph = np.exp(-1j * np.outer(2 * np.pi * ms / ns, d0))
        for k, t in enumerate(W.T0):
            y = (H[k] @ ph.T).real
            ey = np.hypot(np.sqrt((E[k] ** 2) @ np.abs(ph.T) ** 2), np.sqrt((S[k] ** 2) @ np.abs(ph.T) ** 2))
            ex = (X[k] @ ph.T).real
            ax.plot(q1, ex, "-", color=OI[k], lw=1.0, zorder=2)
            ax.errorbar(q1 + (k - 1.5) * 0.03, y, ey, fmt=MARKERS[k], color=OI[k], zorder=4,
                        **dict(W.HW, ms=3.0), label=rf"$t={t:g}$")
            yl = axs[0].get_ylim() if ns == 50 else None
            if yl is not None:
                off = (y < yl[0]) | (y > yl[1])
                print(f"  N_s=50 t={t:g}: {off.sum()} points outside the N_s=20 range")
            p = ((y - ex) / ey)[1:]
            print(f"  N_s={ns} t={t:g}: pull rms {np.sqrt(np.mean(p ** 2)):.2f}, mean err {ey.mean():.3f}")
        ax.plot([], [], "-", color="0.35", lw=1.0, label="ideal circuit")
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        ax.set_xlim(-0.15, 2 * np.pi)
        ax.set_xlabel(r"$q^1$ (per spatial site)")
        ax.text(0.02, 0.96, rf"{lab}  $N_s={ns}$, site {c0}", transform=ax.transAxes, va="top")
    axs[1].set_ylim(axs[0].get_ylim())      # same y range at both sizes (a few N_s=50 points run off)
    axs[0].set_ylabel(r"$C^{00}(q^1,t)$")
    h, l = axs[1].get_legend_handles_labels()
    axs[0].legend(h, l, frameon=False, fontsize=6.5, loc="lower left", ncol=2, handlelength=1.5,
                  columnspacing=0.8, labelspacing=0.25, handletextpad=0.4)
    axs[1].text(0.03, 0.04, dev("kingston"), transform=axs[1].transAxes, ha="left", va="bottom", fontsize=7)
    for ext in ("pdf", "png"):
        if os.path.exists(f"{out}.{ext}"):
            sys.exit(f"refusing to overwrite {out}.{ext}")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.4)
