"""Two draft figures for the 2026-12-20 ibm_kingston vacuum runs (HV-01 follow-up).

1. fig_j1vac_ward:  panels (a), (b) of scripts/kingston_j1vac_figure.py plus
   (c) the vacuum C00(q^1, t) at N_s = 20 (J0J0 run, site 11) against the integrated
   Ward identity  C00(q, t) = C00(q, 0) - qhat^2 int_0^t (t - u) C11(q, u) du,
   with C11 the damped-cosine fit to the J1J1 run at the same site and on the same qubits
   (Re dC00/dt = 0 at t = 0 in the vacuum).  qhat = 2 sin(q / 2), q per staggered site,
   plotted against q^1 = 2q.
2. fig_j0vac:  the full vacuum J0J0 data, C00(q^1, t) at t = 0, 0.5, 1, 2 for N_s = 20
   and 50 against the ideal circuit.

J0J0 inputs are the htq_hw analyze outputs in data/kingston_j1vac_2026-12-20/j0j0_an*/,
made from the raw bits in data/hw/runs/kingston/2026-12-20/raw/ with
  python -m htq_hw --ns 20 --card kgv_vac_ns20_x11 analyze <dcjk5fcf.. dcjk5fu3.. dcjk5g4s..le0>
      --ideal "htq_hw/cards/kgv_vac_ns20_x11/ideal_{family}.npz" --by-card --out ".../j0j0_an20x11/{comp}_{t}"
  python -m htq_hw --ns 50 --card kgv_vac_ns50_x24 analyze <dcjk36e3.. dcjk36sf.. dcjk38m3..>
      --ideal "htq_hw/cards/kgv_vac_ns50_x24/ideal_{family}.npz" --by-card --out ".../j0j0_an50/{comp}_{t}"
(the logs sit next to the outputs).

usage: PYTHONPATH=. python scripts/kingston_vac_ward_figures.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_j1vac_figure as J  # noqa: E402  (also loads paper_style)
from paper_style import OI, MARKERS, dev  # noqa: E402

from htq_hw.analyze import IdealGrid, rebuild_C  # noqa: E402

D = "data/kingston_j1vac_2026-12-20"
J0 = {20: ("kgv_vac_ns20_x11", f"{D}/j0j0_an20x11"), 50: ("kgv_vac_ns50_x24", f"{D}/j0j0_an50")}
T0 = (0.0, 0.5, 1.0, 2.0)
MASKED = {}
HW = J.HW


def j0_data(ns):
    """Hardware C00(x, t) with errors and the ideal-circuit C00(x, t) at T0, x = site."""
    cname, an = J0[ns]
    g = IdealGrid(f"htq_hw/cards/{cname}/ideal_j0.npz")
    H, E, X = [], [], []
    for t in T0:
        z = np.load(f"{an}/00_{t}.npz", allow_pickle=True)
        h, e = np.real(z["C_cal"][0]).copy(), z["C_err"][0].copy()
        msk = np.asarray(z["mask"][0], bool)          # sites the analyzer flags (bad qubit / tiny kappa)
        if msk.any():                                 # fill from the reflection partner about the insertion
            c_ = J.Cc.load_card(cname)["center"]
            for x in np.where(msk)[0]:
                xr = (2 * c_ - x) % ns
                if not msk[xr]:
                    h[x], e[x] = h[xr], e[xr]
                else:
                    h[x], e[x] = 0.0, 0.0
            MASKED.setdefault(ns, set()).update(int(((x - c_ + ns // 2) % ns) - ns // 2) for x in np.where(msk)[0])
        H.append(h)
        E.append(e)
        X.append(rebuild_C(-0.5 * g.s_ideal("X", t, "J0"), g.b_plain(t), g.id_a, g.id_b(), g.A0))
    H, E, X = map(np.array, (H, E, X))
    c = J.Cc.load_card(cname)["center"]          # insertion site, the phase origin
    d = np.array([((x - c + ns // 2) % ns) - ns // 2 for x in range(ns)])
    return H, E, X, c, d


def ft(C, ph):
    return (C @ ph).real


def ft_err(E, ph):
    return np.sqrt((E ** 2) @ np.abs(ph) ** 2)


def dint(p, t):
    """int_0^t int_0^s f = int_0^t (t - u) f(u) du for the damped cosine f."""
    return quad(lambda u: (t - u) * J.damped(u, *p), 0, t)[0]


def ward_panel(ax, keep):
    ns = 20
    Cm, Vm, Ce, d1 = keep[ns]
    win = np.abs(d1) <= J.WIN
    H, E, X, c0, d0 = j0_data(ns)
    assert c0 == J.Cc.load_card("kgv_j1_ns20_x11")["center"], c0
    rng = np.random.default_rng(1)
    ms = np.arange(1, ns // 2)          # q^1 = 2 pi excluded (J0 data biased there)
    rows, pulls = [], []
    for k, (t, col, mk) in enumerate(((1.0, OI[2], "^"), (2.0, OI[5], "v"))):
        it = T0.index(t)
        y, ey, pr, pe, ex = [], [], [], [], []
        for m in ms:
            q = 2 * np.pi * m / ns
            qh = 2 * np.sin(q / 2)
            ph = np.exp(-1j * q * d0)
            ph11 = np.exp(-1j * q * d1) * win
            p, _, cv = J.fit(ft(Cm, ph11), np.sqrt(Vm @ np.abs(ph11) ** 2), cov=True)
            c00 = ft(H[0], ph)
            pred = c00 - qh ** 2 * dint(p, t)
            samp = [c00 - qh ** 2 * dint(rng.multivariate_normal(p, cv), t) for _ in range(60)]
            perr = np.hypot(np.std(samp), ft_err(E[0], ph))
            y.append(ft(H[it], ph)); ey.append(ft_err(E[it], ph))
            pr.append(pred); pe.append(perr); ex.append(ft(X[it], ph))
            pulls.append((y[-1] - pred) / np.hypot(ey[-1], perr))
            rows.append((t, m, 2 * q, y[-1], ey[-1], pred, perr, ex[-1]))
        q1 = 4 * np.pi * ms / ns
        pr, pe = np.array(pr), np.array(pe)
        ax.fill_between(q1, pr - pe, pr + pe, color=col, alpha=0.22, lw=0, zorder=1)
        ax.plot(q1, pr, "--", color=col, lw=1.0, zorder=2)
        ax.plot(q1, ex, "-", color="k", lw=1.0, zorder=2, label="ideal circuit" if k == 0 else None)
        ax.errorbar(q1 + (k - 0.5) * 0.06, y, ey, fmt=mk, color=col, zorder=4, **HW, label=rf"$t={t:g}$")
    ax.plot([], [], "--", color="0.35", lw=1.0, label=r"Ward, from $C^{11}$")
    ax.axhline(0, color="0.6", lw=0.6, zorder=0)
    ax.set_xlabel(r"$q^1$ (per spatial site)")
    ax.set_ylabel(r"$C^{00}(q^1,t)$")
    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(-0.36, 0.26)
    ax.legend(frameon=False, fontsize=6, loc="lower left", handlelength=1.6, labelspacing=0.3)
    ax.text(0.02, 0.96, r"(c)  $N_s=20$", transform=ax.transAxes, va="top")
    pulls = np.array(pulls)
    return rows, pulls


def fig_ward():
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True)
    keep = {}
    J.j1_panels(a1, a2, keep)
    a1.get_legend().remove()
    h, l = a2.get_legend_handles_labels()
    a2.get_legend().remove()
    fig.legend(h, l, frameon=False, fontsize=6.5, loc="outside upper center", ncol=3)
    a1.texts[-1].set_text("")                 # device label moves to (b)
    a2.text(0.98, 0.04, dev("kingston"), transform=a2.transAxes, ha="right", va="bottom", fontsize=6.5)
    rows, pulls = ward_panel(a3, keep)
    out = f"{D}/fig_j1vac_ward_mask"
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    np.savetxt(out + "_rows.txt", np.array(rows), fmt="%.5f",
               header="t m q1 C00_hw err pred_ward(hw C11 fit + hw C00(t=0)) err C00_ideal   (N_s = 20)")
    print(f"wrote {out}.pdf/.png; Ward pulls rms {np.sqrt(np.mean(pulls ** 2)):.2f}, "
          f"mean {pulls.mean():+.2f} over {len(pulls)} points (t = 1, 2)")


def fig_j0():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    for ax, ns, lab in zip(axs, (20, 50), ("(a)", "(b)")):
        H, E, X, c0, d0 = j0_data(ns)
        ms = np.arange(0, ns // 2)          # q^1 = 2 pi (staggered q = pi) left out: biased J0
        q1 = 4 * np.pi * ms / ns
        for k, t in enumerate(T0):
            ph = np.exp(-1j * np.outer(2 * np.pi * ms / ns, d0))
            y = (H[k] @ ph.T).real
            ey = np.sqrt((E[k] ** 2) @ np.abs(ph.T) ** 2)
            ex = (X[k] @ ph.T).real
            ax.plot(q1, ex, "-", color=OI[k], lw=1.0, zorder=2)
            ax.errorbar(q1 + (k - 1.5) * 0.03, y, ey, fmt=MARKERS[k], color=OI[k], zorder=4,
                        **dict(HW, ms=3.0), label=rf"$t={t:g}$")
        ax.plot([], [], "-", color="0.35", lw=1.0, label="ideal circuit")
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        ax.set_xlim(-0.15, 2 * np.pi)
        ax.set_xlabel(r"$q^1$ (per spatial site)")
        ax.text(0.02, 0.96, rf"{lab}  $N_s={ns}$, site {c0}", transform=ax.transAxes, va="top")
        print(f"N_s = {ns}: phase origin site {c0}; hardware C00(q=0) at t = {T0}: "
              + ", ".join(f"{(H[k]).sum():+.3f}({np.sqrt((E[k] ** 2).sum()):.3f})" for k in range(len(T0))))
    axs[0].set_ylabel(r"$C^{00}(q^1,t)$")
    h, l = axs[1].get_legend_handles_labels()
    axs[0].legend(h, l, frameon=False, fontsize=6.5, loc="lower left", ncol=2, handlelength=1.5,
                  columnspacing=0.8, labelspacing=0.25, handletextpad=0.4)
    axs[1].text(0.98, 0.96, dev("kingston"), transform=axs[1].transAxes, ha="right", va="top", fontsize=7)
    out = f"{D}/fig_j0vac_mask"
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    print(f"wrote {out}.pdf/.png")


def fig_j0_t():
    """Same J0J0 data against t at three momenta, q^1 = 4 pi m / N_s with the same q^1 at both sizes."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    for ax, ns, lab in zip(axs, (20, 50), ("(a)", "(b)")):
        cname, _ = J0[ns]
        H, E, X, c0, d0 = j0_data(ns)
        g = IdealGrid(f"htq_hw/cards/{cname}/ideal_j0.npz")
        tg = [t for t in g.times if t <= 2.0 + 1e-9]
        Xg = np.array([rebuild_C(-0.5 * g.s_ideal("X", t, "J0"), g.b_plain(t), g.id_a, g.id_b(), g.A0) for t in tg])
        for k, mm in enumerate((1, 2, 4)):
            m = mm * ns // 10
            ph = np.exp(-1j * 2 * np.pi * m / ns * d0)
            col, mk = (OI[2], OI[3], OI[5])[k], ("^", "D", "v")[k]
            ax.plot(tg, (Xg @ ph).real, ":", marker="o", ms=3.2, mfc="white", mec=col, mew=0.8,
                    color=col, lw=0.9, zorder=2)     # the circuit exists only at multiples of dt
            ax.errorbar(np.array(T0) + (k - 1) * 0.025, [ft(h, ph) for h in H], [ft_err(e, ph) for e in E],
                        fmt=mk, color=col, zorder=4, **dict(HW, ms=3.0),
                        label=rf"$q^1={4 * np.pi * m / ns:.2f}$")
        ax.plot([], [], ":", marker="o", ms=3.2, mfc="white", mec="0.35", color="0.35", lw=0.9,
                label="ideal circuit")
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        ax.set_xlabel(r"$t$")
        ax.set_xlim(-0.1, 2.1)
        ax.text(0.02, 0.96, rf"{lab}  $N_s={ns}$, site {c0}", transform=ax.transAxes, va="top")
    axs[0].set_ylabel(r"$C^{00}(q^1,t)$")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, loc="outside upper center", ncol=4)
    axs[1].text(0.98, 0.96, dev("kingston"), transform=axs[1].transAxes, ha="right", va="top", fontsize=7)
    out = f"{D}/fig_j0vac_t_mask"
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["j0", "ward"]
    if "j0" in which:
        fig_j0()
    if "j0t" in which or not sys.argv[1:]:
        fig_j0_t()
    if "ward" in which:
        fig_ward()
