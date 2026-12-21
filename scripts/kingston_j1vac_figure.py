"""Figure for the 2026-12-20 ibm_kingston vacuum J1J1 pilot.

(a) zero-momentum G(t) = sum_{|b-c|<=3} C11(b, t), N_s = 20 and 50 hardware against the
    exact grid, with the damped-cosine fits;
(b) dispersion omega(q^1) (q^1 = 2q per spatial site, the paper convention) from damped-cosine fits of C11(q, t) per lattice momentum,
    hardware against exact.

Calibration as in scripts/kingston_j1_q0_analysis.py (own-insertion mirrors, one kappa
per XY setting from the insertion bond).  Raw bits: data/hw/runs/kingston/2026-12-20/raw/.

usage: PYTHONPATH=. python scripts/kingston_j1vac_figure.py [OUT_STEM]
"""
import glob
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import OI, dev  # noqa: E402  (paper fonts, grid, Okabe-Ito order)
from scipy.optimize import curve_fit

from htq_hw import circuits as Cc
from htq_hw.analyze import FAMILY_COEFF, IdealGrid, load_job_bits, pub_name
from htq_hw.model import Lattice

OUT = sys.argv[1] if len(sys.argv) > 1 else "data/kingston_j1vac_2026-12-20/fig_j1vac"
RAW = "data/hw/runs/kingston/2026-12-20/raw"
RUNS = {20: ("kgv_j1_ns20_x11", "htq_bits_dck2c*.npz"), 50: ("kgv_j1_ns50_x25", "htq_bits_dck2[ef]*.npz")}
BLUE, ORANGE, BLACK = OI[0], OI[1], "k"
HW = dict(ms=3.4, mec="white", mew=0.5, elinewidth=0.7, capsize=1.2, lw=0)
WIN, DT = 3, 0.5
TS = np.arange(0.5, 3.01, 0.5)


def per_bond(cname, ns, files):
    """Calibrated C11(b, t) and variance (hardware) and the exact C11(b, t)."""
    card = Cc.load_card(cname)
    eta = card["couplings"]["eta"]
    c = card["center"]
    jobs = [load_job_bits(p, Lattice(ns), eta=eta, card=cname) for p in files]
    g = {f: IdealGrid(f"htq_hw/cards/{cname}/ideal_{f}.npz") for f in ("j1p1", "j1p2")}
    Cm, Vm, Ce = [], [], []
    for t in TS:
        C, V = np.zeros(ns), np.zeros(ns)
        for s in ("XYA", "XYB"):
            for job in jobs:
                mn = pub_name("j1p1", t, True, s, "X", DT)
                if not job.has(mn):
                    continue
                m = job.est(mn, s)
                a = g["j1p1"].sx_ideal0("J1", int(m["term"][c]))[c]
                k, ke = m["xT"][c] / a, m["xT_err"][c] / abs(a)
                for f in g:
                    p = job.est(pub_name(f, t, False, s, "X", DT), s)
                    co = FAMILY_COEFF[f] * eta * eta / 4 * np.where(p["term"] == 1, 1.0, -1.0)
                    C += co * p["xT"] / k
                    V += co ** 2 * (p["xT_err"] ** 2 + (p["xT"] * ke / k) ** 2) / k ** 2
        Cm.append(C)
        Vm.append(V)
        Ce.append(sum(FAMILY_COEFF[f] * eta * eta / 4 * (g[f].vec("XT1", t) - g[f].vec("XT2", t)) for f in g))
    d = np.array([((b - c + ns // 2) % ns) - ns // 2 for b in range(ns)])
    return np.array(Cm), np.array(Vm), np.array(Ce), d


def damped(t, A, w, ph, gm):
    return A * np.exp(-gm * t) * np.cos(w * t + ph)


def fit(y, e, cov=False):
    """Damped cosine, omega bounded below the sampling limit pi / dt (no aliases)."""
    best = None
    lo, hi = [-2, 0.5, -2 * np.pi, -1], [2, np.pi / DT, 2 * np.pi, 2]
    for w0 in np.linspace(1.5, 5.5, 9):
        try:
            p, cv = curve_fit(damped, TS, y, p0=[np.abs(y).max(), w0, 0, 0.05], sigma=e,
                              absolute_sigma=e is not None, bounds=(lo, hi), maxfev=20000)
        except RuntimeError:
            continue
        r = np.sum(((damped(TS, *p) - y) / (e if e is not None else 1)) ** 2)
        if best is None or r < best[2]:
            best = (p, cv, r)
    p, cv, r = best
    sc = max(1.0, r / (len(TS) - 4))
    return (p, np.sqrt(cv[1, 1] * sc), cv * sc) if cov else (p, np.sqrt(cv[1, 1] * sc))


def j1_panels(a1, a2, keep=None):
    """Panels (a) and (b).  keep[ns] receives (Cm, Vm, Ce, d) for later use."""
    tt = np.linspace(0, 3.05, 300)
    rows = []
    for ns, col, mk in ((20, BLUE, "o"), (50, ORANGE, "s")):
        cname, pat = RUNS[ns]
        Cm, Vm, Ce, d = per_bond(cname, ns, sorted(glob.glob(f"{RAW}/{pat}")))
        if keep is not None:
            keep[ns] = (Cm, Vm, Ce, d)
        win = np.abs(d) <= WIN
        G, Ge, Gx = Cm[:, win].sum(1), np.sqrt(Vm[:, win].sum(1)), Ce[:, win].sum(1)
        p, sw = fit(G, Ge)
        off = -0.04 if ns == 20 else 0.04
        a1.errorbar(TS + off, G, Ge, fmt=mk, color=col, zorder=4, **HW,
                    label=rf"$N_s={ns}$, $\omega={p[1]:.3f}({int(round(sw * 1000))})$")
        a1.plot(tt, damped(tt, *p), "--", color=col, lw=1.0, zorder=3)
        if ns == 20:
            pe, _ = fit(Gx, None)
            a1.plot(tt, damped(tt, *pe), "-", color=BLACK, lw=1.2, zorder=2,
                    label=rf"ideal circuit, $\omega={pe[1]:.3f}$")
        qs, w_hw, w_err, w_ex = [], [], [], []
        for m in range(0, ns // 2 + 1):
            q = 2 * np.pi * m / ns
            ph = np.cos(q * d) * win
            ph_, se_ = fit(Cm @ ph, np.sqrt(Vm @ ph ** 2))
            pe_, _ = fit(Ce @ ph, None)
            qs.append(q); w_hw.append(abs(ph_[1])); w_err.append(se_); w_ex.append(abs(pe_[1]))
            rows.append((ns, m, 2 * q, abs(ph_[1]), se_, abs(pe_[1])))
        a2.errorbar(2 * np.array(qs), w_hw, w_err, fmt=mk, color=col, zorder=3, **HW,
                    label=rf"$N_s={ns}$")
        if ns == 50:
            a2.plot(2 * np.array(qs), w_ex, "-", color=BLACK, lw=1.2, zorder=2, label="ideal circuit")
    a1.axhline(0, color="0.6", lw=0.6, zorder=1)
    a1.set_xlabel(r"$t$")
    a1.set_ylabel(r"$G(t)$")
    a1.set_ylim(-0.45, 0.45)
    a1.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.2)
    a1.set_xlim(0.2, 3.2)
    a1.text(0.02, 0.96, "(a)", transform=a1.transAxes, va="top")
    a1.text(0.98, 0.96, dev("kingston"), transform=a1.transAxes, va="top", ha="right", fontsize=7)
    a2.set_xlabel(r"$q^1$ (per spatial site)")
    a2.set_ylabel(r"$\omega(q^1)$")
    a2.set_xlim(-0.2, 2 * np.pi + 0.2)
    a2.legend(frameon=False, fontsize=6.5, loc="lower right")
    a2.text(0.02, 0.96, "(b)", transform=a2.transAxes, va="top")
    return rows


def main():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    rows = j1_panels(a1, a2)
    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=200)
    np.savetxt(OUT + "_dispersion.txt", np.array(rows), fmt="%.5f",
               header="ns m q1(=2q, per spatial site) omega_hw omega_hw_err omega_exact (damped-cosine fits, window |b-c|<=3)")
    print("wrote", OUT + ".pdf", OUT + ".png", OUT + "_dispersion.txt")


if __name__ == "__main__":
    main()
