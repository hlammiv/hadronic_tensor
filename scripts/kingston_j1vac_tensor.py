"""Vacuum tensor from the 2026-12-20 ibm_kingston J1J1 runs, two ways, same transform.

Both use the windowed transform of the paper (eq:ft-reg): Gaussian time window
sigma_t = t_max / 3 = 1, Delta t = 0.5, Delta x = 1/2, bonds |b - b0| <= 3, and
C(-t) = C(t)* so that, for q0 > 0 and E > 0,
    W11(q0, q1) = 2 Delta x sum_{t in Z Delta t} Delta t e^{-t^2/2 sigma_t^2} cos(q0 t) Re G11(q1, |t|).
  method 1 (pole model):  G11 replaced by the damped-cosine fit A e^{-gamma t} cos(omega t + phi),
                          summed out to |t| = 6 (the window is 1e-8 there);
  method 2 (direct):      the measured G11 at t = 0.5 .. 3.  The J1J1 run has no t = 0 point,
                          so t = 0 is the fit value (its error is in the band).
Both panels show W11.  W00 = (qhat / omega)^2 W11 on the line by the Ward identity, qhat = 2 sin(q1 / 4).

Errors: Monte Carlo over the raw measured quantities.  Each sample redraws, per time, per readout
setting and per job, the insertion-bond damping factor (one draw shared by all bonds, as it is in
the calibration) and every bond signal; both methods are evaluated on the same samples, the fit
redone per sample.  Bands are the 16-84% range.

Inputs: raw bits data/hw/runs/kingston/2026-12-20/raw/, ideal grids in htq_hw/cards/kgv_j1_*/.
usage: PYTHONPATH=. python scripts/kingston_j1vac_tensor.py [NSAMP]
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_j1vac_figure as J  # noqa: E402
from paper_style import OI, dev  # noqa: E402

from htq_hw import circuits as Cc  # noqa: E402
from htq_hw.analyze import FAMILY_COEFF, IdealGrid, load_job_bits, pub_name  # noqa: E402
from htq_hw.model import Lattice  # noqa: E402

NS_MC = int(sys.argv[1]) if len(sys.argv) > 1 else 300
D = "data/kingston_j1vac_2026-12-20"
DX, DT, SIG = 0.5, 0.5, 1.0
TS = J.TS
TALL = np.arange(-6.0, 6.0 + 1e-9, DT)
Q0 = np.linspace(1.0, 4.5, 141)
E_ED = {0.0: 2.7452, 12 * np.pi / 25: 2.848, 24 * np.pi / 25: 3.061}   # paper, sec:vacpol


def raw(ns):
    """Per time: list of (k, k_err, signal vector co*xT, its sigma) for every setting and job."""
    cname, pat = J.RUNS[ns]
    card = Cc.load_card(cname)
    eta, c = card["couplings"]["eta"], card["center"]
    jobs = [load_job_bits(p, Lattice(ns), eta=eta, card=cname) for p in sorted(glob.glob(f"{J.RAW}/{pat}"))]
    g = {f: IdealGrid(f"htq_hw/cards/{cname}/ideal_{f}.npz") for f in ("j1p1", "j1p2")}
    out = []
    for t in TS:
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
    tg = [0.0] + list(TS)
    ideal = np.array([sum(FAMILY_COEFF[f] * eta * eta / 4 * (g[f].vec("XT1", t) - g[f].vec("XT2", t)) for f in g)
                      for t in tg])
    d = np.array([((b - c + ns // 2) % ns) - ns // 2 for b in range(ns)])
    return out, ideal, d


def sample(parts, rng):
    """One Monte Carlo draw of C11(b, t) at TS (rng None: central values)."""
    C = []
    for pt in parts:
        x = 0.0
        for k, ke, sig, err in pt:
            if rng is not None:
                k = k + ke * rng.standard_normal()
                sig = sig + err * rng.standard_normal(sig.shape)
            x = x + sig / k
        C.append(x)
    return np.array(C)


WIN = np.exp(-TALL ** 2 / (2 * SIG ** 2))
COS = np.cos(np.outer(Q0, TALL))


def transform(Gabs):
    """W11(Q0) from Re G11 on |TALL| (function of |t|), eq:ft-reg with the factor 2 for E > 0."""
    return 2 * DX * DT * (COS * (WIN * Gabs)) .sum(1)


def both(G, e=None, cov=False):
    """Method 1 and method 2 transforms from G(q1, t) at TS."""
    p, *_ = J.fit(G, e)
    at = np.abs(TALL)
    g1 = J.damped(at, *p)
    g2 = np.where(at <= TS[-1] + 1e-9, np.interp(at, np.r_[0.0, TS], np.r_[J.damped(0.0, *p), G]), 0.0)
    return transform(g1), transform(g2), p


def run(ns, qlist, rng):
    parts, ideal, d = raw(ns)
    win = np.abs(d) <= J.WIN
    res = {}
    C0 = sample(parts, None)
    Cs = [sample(parts, rng) for _ in range(NS_MC)]
    for q1 in qlist:
        ph = np.cos(q1 / 2 * d) * win              # q1 x_b with x_b = d / 2; Re part (reflection symmetric)
        G = C0 @ ph
        e = np.sqrt(np.var([c @ ph for c in Cs], axis=0))
        w1, w2, p = both(G, e)
        S1, S2, Om, Am = [], [], [], []
        for c in Cs:
            a, b, ps = both(c @ ph, e)
            S1.append(a); S2.append(b); Om.append(ps[1]); Am.append(ps[0] * np.cos(ps[2]))
        Gi = ideal @ ph
        pi_, *_ = J.fit(Gi[1:], None)
        at = np.abs(TALL)
        wi2 = transform(np.where(at <= TS[-1] + 1e-9, np.interp(at, np.r_[0.0, TS], Gi), 0.0))
        wi1 = transform(J.damped(at, *pi_))
        res[q1] = dict(w1=w1, w2=w2, b1=np.percentile(S1, [16, 84], axis=0), b2=np.percentile(S2, [16, 84], axis=0),
                       wi1=wi1, wi2=wi2, om=(p[1], np.std(Om)), A=(p[0] * np.cos(p[2]), np.std(Am)),
                       om_i=pi_[1], A_i=pi_[0] * np.cos(pi_[2]))
    return res


def ward(q1):
    """Kept at 1: dividing the windowed line by q0^2 distorts its low side, so W00 is quoted
    from the pole, W00 = (qhat / omega)^2 W11, in the text and not plotted."""
    return 1.0


def main():
    rng = np.random.default_rng(20261220)
    R = {20: run(20, [0.0], rng), 50: run(50, [0.0, 12 * np.pi / 25, 24 * np.pi / 25], rng)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)
    rows = []
    for ax, items, ylab in ((a1, [(20, 0.0, OI[0], "o"), (50, 0.0, OI[1], "s")], r"$W^{11}_{\rm vac}(q^0,0)$"),
                            (a2, [(50, 12 * np.pi / 25, OI[2], "^"), (50, 24 * np.pi / 25, OI[5], "v")],
                             r"$W^{11}_{\rm vac}(q^0,q^1)$")):
        for k, (ns, q1, col, mk) in enumerate(items):
            r = R[ns][q1]
            f = ward(q1)
            sel = slice(4 + 2 * k, None, 10)
            ax.fill_between(Q0, r["b1"][0] * f, r["b1"][1] * f, color=col, alpha=0.25, lw=0, zorder=1)
            ax.plot(Q0, r["w1"] * f, "--", color=col, lw=1.0, zorder=2)
            ax.errorbar(Q0[sel], (r["w2"] * f)[sel], [((r["w2"] - r["b2"][0]) * f)[sel], ((r["b2"][1] - r["w2"]) * f)[sel]],
                        fmt=mk, color=col, zorder=4, **J.HW,
                        label=(rf"$N_s={ns}$" if q1 == 0 else rf"$q^1={q1 / np.pi * 25:.0f}\pi/25$"))
            if not (q1 == 0 and ns == 20):
                ax.plot(Q0, r["wi2"] * f, "-", color="k", lw=1.1, zorder=3,
                        label="ideal circuit" if k == len(items) - 1 else None)
            ax.axvline(E_ED[q1], color=col, lw=0.6, ls=":", zorder=0)
            i1, i2 = np.argmax(r["w1"] * f), np.argmax(r["w2"] * f)
            rows.append((ns, q1, Q0[i1], (r["w1"] * f)[i1], Q0[i2], (r["w2"] * f)[i2],
                         r["om"][0], r["om"][1], r["A"][0], r["A"][1], r["om_i"], r["A_i"]))
        ax.plot([], [], "--", color="0.35", lw=1.0, label="pole model")
        ax.set_xlabel(r"$q^0$")
        ax.set_ylabel(ylab)
        ax.set_xlim(Q0[0], Q0[-1])
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    a1.text(0.98, 0.96, "(a)", transform=a1.transAxes, ha="right", va="top")
    a2.text(0.98, 0.96, r"(b)  $N_s=50$", transform=a2.transAxes, ha="right", va="top")
    a2.text(0.98, 0.84, dev("kingston"), transform=a2.transAxes, ha="right", va="top", fontsize=6.5)
    out = f"{D}/fig_j1vac_tensor"
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)
    np.savetxt(out + ".txt", np.array(rows), fmt="%.5f",
               header="ns q1 peak1_q0 peak1_W peak2_q0 peak2_W omega_fit err A_cos(phi) err omega_ideal A_ideal"
                      f"   (W11; {NS_MC} MC samples)")
    for r in rows:
        print("ns %d q1 %.3f | pole peak %.3f at q0 %.3f | direct peak %.3f at q0 %.3f | omega %.3f(%.3f) A %.3f(%.3f) | ideal omega %.3f A %.3f"
              % (r[0], r[1], r[3], r[2], r[5], r[4], r[6], r[7], r[8], r[9], r[10], r[11]))
    print("wrote", out + ".pdf/.png/.txt")


if __name__ == "__main__":
    main()
