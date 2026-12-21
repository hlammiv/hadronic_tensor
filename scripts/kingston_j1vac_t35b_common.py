"""Shared helpers for the t <= 3.5 rebuild of the vacuum figures (2026-12-21).

_t35b copy (2026-12-21): both sizes now run to t = 3.5.  N_s = 50 merges the 2026-12-20 run
(card kgv_j1_ns50_x25) with the 2026-12-21 t = 3.5 run (jobs dck8v4s.., dck8v5s.., card
kgv_j1_ns50_x25_ext, ideal grids equal to the old card's at t <= 3, adding t = 3.5), exactly as for N_s = 20.

N_s = 20 merges the 2026-12-20 ibm_kingston J1J1 run (t = 0.5 .. 3, card kgv_j1_ns20_x11) with the
2026-12-21 run at t = 3.5 (card kgv_j1_ns20_x11_ext, same couplings and layout rules; its ideal
grids equal the old card's at t <= 3 exactly and add t = 3.5).  Every job is calibrated with its
own insertion-bond damping factor from its own mirror pub, exactly as kingston_j1vac_figure.per_bond
and kingston_j1vac_tensor.raw do.

The transform window follows t_max as in the paper, sigma_t = t_max / 3: 1 at t_max = 3 (as before),
7/6 at t_max = 3.5.
"""
import glob
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_j1vac_figure as J  # noqa: E402

from htq_hw import circuits as Cc  # noqa: E402
from htq_hw.analyze import FAMILY_COEFF, IdealGrid, load_job_bits, pub_name  # noqa: E402
from htq_hw.model import Lattice  # noqa: E402

DT = 0.5
NEW20 = ["data/hw/htq_bits_dck80ie3bgfs73dq0ss0.npz", "data/hw/htq_bits_dck80isf4m3s73cfq0t0.npz"]
EXT = "kgv_j1_ns20_x11_ext"
NEW50 = ["data/hw/htq_bits_dck8v4sf4m3s73cfrdig.npz", "data/hw/htq_bits_dck8v5sf4m3s73cfrdjg.npz"]
EXT50 = "kgv_j1_ns50_x25_ext"
NEW = {20: (NEW20, EXT), 50: (NEW50, EXT50)}


def grid(ns, t35=True):
    """Hardware times for N_s (both sizes extended to 3.5 unless t35 is False)."""
    return np.arange(0.5, (3.51 if t35 else 3.01), 0.5)


def jobs_and_ideal(ns, t35=True):
    """[(job, card)], ideal-grid card name, centre, eta, bond offsets d."""
    cname, pat = J.RUNS[ns]
    card = Cc.load_card(cname)
    eta, c = card["couplings"]["eta"], card["center"]
    files = [(p, cname) for p in sorted(glob.glob(f"{J.RAW}/{pat}"))]
    gcard = cname
    if t35:
        new, ext = NEW[ns]
        files += [(p, ext) for p in new]
        gcard = ext                               # identical to the old card at t <= 3, adds t = 3.5
    jobs = [load_job_bits(p, Lattice(ns), eta=eta, card=cn) for p, cn in files]
    d = np.array([((b - c + ns // 2) % ns) - ns // 2 for b in range(ns)])
    return jobs, gcard, c, eta, d


def ideal_grids(gcard):
    return {f: IdealGrid(f"htq_hw/cards/{gcard}/ideal_{f}.npz") for f in ("j1p1", "j1p2")}


def ideal_c11(g, eta, t):
    return sum(FAMILY_COEFF[f] * eta * eta / 4 * (g[f].vec("XT1", t) - g[f].vec("XT2", t)) for f in g)


def per_bond(ns, t35=True):
    """As kingston_j1vac_figure.per_bond on the merged run: Cm, Vm, Ce at grid(ns), offsets d, times."""
    ts = grid(ns, t35)
    jobs, gcard, c, eta, d = jobs_and_ideal(ns, t35)
    g = ideal_grids(gcard)
    Cm, Vm, Ce = [], [], []
    for t in ts:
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
        Ce.append(ideal_c11(g, eta, t))
    return np.array(Cm), np.array(Vm), np.array(Ce), d, ts


def raw(ns, t35=True):
    """As kingston_j1vac_tensor.raw on the merged run, plus the time grid."""
    ts = grid(ns, t35)
    jobs, gcard, c, eta, d = jobs_and_ideal(ns, t35)
    g = ideal_grids(gcard)
    out = []
    for t in ts:
        parts = []
        for s in ("XYA", "XYB"):
            for job in jobs:
                mn = pub_name("j1p1", t, True, s, "X", DT)
                if not job.has(mn):
                    continue
                m = job.est(mn, s)
                a = g["j1p1"].sx_ideal0("J1", int(m["term"][c]))[c]
                sig, err = np.zeros(ns), np.zeros(ns)
                for f in g:
                    p = job.est(pub_name(f, t, False, s, "X", DT), s)
                    co = FAMILY_COEFF[f] * eta * eta / 4 * np.where(p["term"] == 1, 1.0, -1.0)
                    sig += co * p["xT"]
                    err = np.hypot(err, co * p["xT_err"])
                parts.append((m["xT"][c] / a, m["xT_err"][c] / abs(a), sig, err))
        out.append(parts)
    ideal = np.array([ideal_c11(g, eta, t) for t in [0.0] + list(ts)])
    return out, ideal, d, ts


def fit(y, e, ts, cov=False):
    """kingston_j1vac_figure.fit with the time grid passed explicitly."""
    best = None
    lo, hi = [-2, 0.5, -2 * np.pi, -1], [2, np.pi / DT, 2 * np.pi, 2]
    for w0 in np.linspace(1.5, 5.5, 9):
        try:
            p, cv = curve_fit(J.damped, ts, y, p0=[np.abs(y).max(), w0, 0, 0.05], sigma=e,
                              absolute_sigma=e is not None, bounds=(lo, hi), maxfev=20000)
        except RuntimeError:
            continue
        r = np.sum(((J.damped(ts, *p) - y) / (e if e is not None else 1)) ** 2)
        if best is None or r < best[2]:
            best = (p, cv, r)
    p, cv, r = best
    sc = max(1.0, r / (len(ts) - 4))
    return (p, np.sqrt(cv[1, 1] * sc), cv * sc) if cov else (p, np.sqrt(cv[1, 1] * sc))
