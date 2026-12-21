"""Vacuum J0J0 at N_s = 20, insertion site 10 (ibm_kingston, 2026-12-20), and the even-odd
average with site 11, as asked in the N_s = 20 production recommendation.

Site 10 ran on its own layout (preset kingston-vac20-x10, jobs dcjk5fm3, dcjk5g4s..ldg,
dcjk5i4s) at t = 0, 0.5, 1, 1.5, 2.  Analysis outputs made with
  python -m htq_hw --ns 20 --card kgv_vac_ns20_x10 analyze <three bits files>
      --ideal "htq_hw/cards/kgv_vac_ns20_x10/ideal_{family}.npz" --by-card
      --out data/kingston_j1vac_2026-12-20/j0j0_an20x10/{comp}_{t}
Same estimator as scripts/kingston_vac_j0_sym.py (pair symmetrization about the insertion,
kappa < KMIN dropped with the better-member fallback, half the pair asymmetry as a
systematic).  Each site is compared with its own ideal circuit, and the even-odd average with
the average of the two ideals (in C00(q1) about the insertion the two ideals agree to < 1e-3).

usage: PYTHONPATH=.:scripts python scripts/kingston_vac_j0_site10.py OUT_STEM [KMIN]
Writes OUT_STEM.{pdf,png} and OUT_STEM_numbers.txt, refuses to overwrite.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_vac_ward_figures_lg as W  # noqa: E402
import kingston_vac_j0_sym as S  # noqa: E402
from paper_style import OI, MARKERS, dev  # noqa: E402

D = "data/kingston_j1vac_2026-12-20"
SITES = {10: ("kgv_vac_ns20_x10", f"{D}/j0j0_an20x10", (0.0, 0.5, 1.0, 1.5, 2.0)),
         11: ("kgv_vac_ns20_x11", f"{D}/j0j0_an20x11", (0.0, 0.5, 1.0, 2.0))}
NS = 20


def site_q(site, kmin):
    """Symmetrized C00(q1, t), its error and the ideal circuit, for one insertion site."""
    cname, an, T = SITES[site]
    W.J0[NS] = (cname, an)
    W.T0 = T
    S.W.J0[NS] = (cname, an)
    S.W.T0 = T
    H, E, Sy, X, c0, d = S.sym_data(NS, kmin)
    assert c0 == site, (c0, site)
    ms = np.arange(0, NS // 2)
    ph = np.exp(-1j * np.outer(2 * np.pi * ms / NS, d))
    y = (H @ ph.T).real
    ey = np.hypot(np.sqrt((E ** 2) @ np.abs(ph.T) ** 2), np.sqrt((Sy ** 2) @ np.abs(ph.T) ** 2))
    ex = (X @ ph.T).real
    return dict(T=T, y=y, ey=ey, ex=ex, q1=4 * np.pi * ms / NS)


def main(out, kmin=0.4):
    for ext in ("pdf", "png"):
        if os.path.exists(f"{out}.{ext}"):
            sys.exit(f"refusing to overwrite {out}.{ext}")
    if os.path.exists(f"{out}_numbers.txt"):
        sys.exit(f"refusing to overwrite {out}_numbers.txt")
    lines = []
    R = {s: site_q(s, kmin) for s in (10, 11)}

    def pulls(y, ey, ex):
        p = ((y - ex) / ey)[1:]                 # q1 = 0 left out, as in the paper
        return np.sqrt(np.mean(p ** 2))

    for s in (10, 11):
        r = R[s]
        for k, t in enumerate(r["T"]):
            lines.append(f"site {s} t={t:g}: pull rms {pulls(r['y'][k], r['ey'][k], r['ex'][k]):.2f}, "
                         f"mean err {r['ey'][k].mean():.3f}, q1=0 value {r['y'][k][0]:+.3f}")
    # even-odd average at the shared times
    common = [t for t in R[11]["T"] if t in R[10]["T"]]
    A = {}
    for t in common:
        i, j = R[10]["T"].index(t), R[11]["T"].index(t)
        y = (R[10]["y"][i] + R[11]["y"][j]) / 2
        ey = np.hypot(R[10]["ey"][i], R[11]["ey"][j]) / 2
        ex = (R[10]["ex"][i] + R[11]["ex"][j]) / 2
        dsite = R[10]["y"][i] - R[11]["y"][j]
        dideal = R[10]["ex"][i] - R[11]["ex"][j]
        A[t] = (y, ey, ex)
        lines.append(f"even-odd t={t:g}: pull rms {pulls(y, ey, ex):.2f}, mean err {ey.mean():.3f}; "
                     f"site10 - site11 data rms {np.sqrt(np.mean(dsite[1:] ** 2)):.3f} "
                     f"(ideal {np.sqrt(np.mean(dideal[1:] ** 2)):.3f})")
    for l in lines:
        print(l)

    fig, axs = plt.subplots(1, 3, figsize=(10.0, 2.6), constrained_layout=True, sharey=True)
    panels = [(axs[0], "(a)  site 10", R[10]["T"], lambda k: (R[10]["y"][k], R[10]["ey"][k], R[10]["ex"][k])),
              (axs[1], "(b)  site 11", R[11]["T"], lambda k: (R[11]["y"][k], R[11]["ey"][k], R[11]["ex"][k])),
              (axs[2], "(c)  even-odd average", tuple(common), lambda k: A[common[k]])]
    q1 = R[10]["q1"]
    allT = R[10]["T"]
    for ax, lab, T, get in panels:
        for k, t in enumerate(T):
            ci = allT.index(t)
            y, ey, ex = get(k)
            ax.plot(q1, ex, "-", color=OI[ci], lw=1.0, zorder=2)
            ax.errorbar(q1 + (ci - 2) * 0.03, y, ey, fmt=MARKERS[ci], color=OI[ci], zorder=4,
                        **dict(W.HW, ms=3.0), label=rf"$t={t:g}$")
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        ax.set_xlim(-0.15, 2 * np.pi)
        ax.set_xlabel(r"$q^1$ (per spatial site)")
        ax.text(0.02, 0.96, rf"{lab},  $N_s={NS}$", transform=ax.transAxes, va="top")
    axs[0].plot([], [], "-", color="0.35", lw=1.0, label="ideal circuit")
    axs[0].set_ylabel(r"$C^{00}(q^1,t)$")
    axs[0].legend(frameon=False, fontsize=6.5, loc="lower left", ncol=2, handlelength=1.5,
                  columnspacing=0.8, labelspacing=0.25, handletextpad=0.4)
    axs[2].text(0.97, 0.04, dev("kingston"), transform=axs[2].transAxes, ha="right", va="bottom", fontsize=7)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    with open(out + "_numbers.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out}.pdf/.png and {out}_numbers.txt")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.4)
