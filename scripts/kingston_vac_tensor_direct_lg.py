"""Model-free vacuum W11 and W00 from the 2026-12-20 ibm_kingston runs (N_s = 20 and 50).

  W11: windowed transform (eq:ft-reg, sigma_t = 1, Delta t = 0.5, Delta x = 1/2) of the measured
       C11(q1, t), t = 0.5 .. 3.  t = 0 was not measured: it is the damped-cosine fit value
       (redone per Monte Carlo draw, so its error is carried).
  W00: integrated Ward identity, C00(t) = C00(0) - qhat^2 int_0^t (t - u) C11(u) du, with C11 a
       cubic spline through t = 0 .. 3 and C00(0) the equal-time correlator read from the Z-basis
       t = 0 shots of the J0J0 jobs (scripts/kingston_vac_c00_static.py: Q = 0 and Gauss
       post-selection, all checks at N_s = 20, +-4 around each site at N_s = 50, averaged over
       insertion sites), then the same transform.
       Left out at q1 = 2 pi, where C00 is dominated by the static staggered component.
Errors: 16-84% of 200 Monte Carlo draws over the raw J1J1 signals and damping factors
(kingston_j1vac_tensor.raw/sample) and the calibrated C00(0) per site, combined in quadrature with
the route systematic: |route - exact| for the ideal circuit at N_s = 50, where the ideal C00 grid
runs to t = 6 (scripts/vac_w00_methods_check.py; 6-9 % of the peak for W00).
The ideal circuit (dashed) goes through the same route.
usage: PYTHONPATH=. python scripts/kingston_vac_tensor_direct.py [NSAMP | replot]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

REPLOT = len(sys.argv) > 1 and sys.argv[1] == "replot"
NSAMP = int(sys.argv[1]) if len(sys.argv) > 1 and not REPLOT else 200
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_j1vac_figure as J  # noqa: E402
import kingston_j1vac_tensor as T  # noqa: E402
import kingston_vac_ward_figures as V  # noqa: E402
from paper_style import OI, dev  # noqa: E402
from htq_hw import circuits as Cc  # noqa: E402
from htq_hw.analyze import FAMILY_COEFF, IdealGrid, rebuild_C  # noqa: E402

D = "data/kingston_j1vac_2026-12-20"
KS = (0, 1, 2, 3, 4, 5)                      # q1 = 2 pi k / 5, shared by both sizes
COL = dict(zip(KS, ("0.6", OI[0], OI[1], OI[2], OI[3], OI[5])))
T01 = np.r_[0.0, J.TS]
AT = np.abs(T.TALL)
TF = np.linspace(0, 3, 601)


def c00_from_c11(c00_0, g11, qh):
    sp = CubicSpline(T01, g11)
    inner = [np.trapezoid((t - TF[TF <= t]) * sp(TF[TF <= t]), TF[TF <= t]) if t > 0 else 0.0 for t in T01]
    return c00_0 - qh ** 2 * np.array(inner)


def on_tall(vals):
    """Function of |t| on TALL from values at T01, zero beyond t = 3."""
    return np.where(AT <= 3 + 1e-9, np.interp(AT, T01, vals), 0.0)


def routes(g11_ts, c00_0, qh):
    p, _ = J.fit(g11_ts, None)
    g11 = np.r_[J.damped(0.0, *p), g11_ts]
    return T.transform(on_tall(g11)), T.transform(on_tall(c00_from_c11(c00_0, g11, qh)))


def raw_ideal(ns):
    """Ideal C11(b, t) at T01 and bond offsets, from the J1 card grids (no hardware bits)."""
    cname = J.RUNS[ns][0]
    card = Cc.load_card(cname)
    eta, c = card["couplings"]["eta"], card["center"]
    g = {f: IdealGrid(f"htq_hw/cards/{cname}/ideal_{f}.npz") for f in ("j1p1", "j1p2")}
    ideal = np.array([sum(FAMILY_COEFF[f] * eta * eta / 4 * (g[f].vec("XT1", t) - g[f].vec("XT2", t)) for f in g)
                      for t in T01])
    d = np.array([((b - c + ns // 2) % ns) - ns // 2 for b in range(ns)])
    return None, ideal, d


def systematic():
    """|route - exact| for the ideal circuit at N_s = 50, per k (W00 and W11)."""
    g0 = IdealGrid("htq_hw/cards/kgv_vac_ns50_x24/ideal_j0.npz")
    t0 = np.array([t for t in g0.times if t <= 6 + 1e-9])
    C00 = np.array([rebuild_C(-0.5 * g0.s_ideal("X", t, "J0"), g0.b_plain(t), g0.id_a, g0.id_b(), g0.A0) for t in t0])
    c0 = Cc.load_card("kgv_vac_ns50_x24")["center"]
    d0 = np.array([((x - c0 + 25) % 50) - 25 for x in range(50)])
    _, ideal11, d1 = raw_ideal(50)
    win = np.abs(d1) <= J.WIN
    out = {}
    for k in KS:
        q = 2 * np.pi * 5 * k / 50
        qh = 2 * np.sin(q / 2)
        y00 = C00 @ np.cos(q * d0)
        ref00 = T.transform(np.where(AT <= 6 + 1e-9, np.interp(AT, t0, y00), 0.0))
        g11 = ideal11 @ (np.cos(q * d1) * win)
        r00 = T.transform(on_tall(c00_from_c11(y00[0], g11, qh)))
        out[k] = np.abs(r00 - ref00)
    return out


def run(ns, sys00, rng):
    parts, ideal11, d1 = T.raw(ns)
    win = np.abs(d1) <= J.WIN
    H, E, X, c0, d0 = V.j0_data(ns)
    C0 = T.sample(parts, None)
    S11 = [T.sample(parts, rng) for _ in range(NSAMP)]
    # C00(q1, 0) from Z-basis shots (Q = 0 + Gauss post-selection), not the Hadamard test
    import kingston_vac_c00_static as ST
    st_mu, st_er = ST.c00_static(ns, None if ns == 20 else 4)
    S00 = [st_mu + st_er * rng.standard_normal(len(st_mu)) for _ in range(NSAMP)]
    res = {}
    for k in KS:
        m = 2 * k if ns == 20 else 5 * k
        q = 2 * np.pi * m / ns
        qh = 2 * np.sin(q / 2)
        p11, p00 = np.cos(q * d1) * win, np.cos(q * d0)
        w11, w00 = routes(C0 @ p11, st_mu[m], qh)
        B = [routes(s1 @ p11, s0[m], qh) for s1, s0 in zip(S11, S00)]
        B11, B00 = np.array([b[0] for b in B]), np.array([b[1] for b in B])
        lo11, hi11 = np.percentile(B11, [16, 84], axis=0)
        lo00, hi00 = np.percentile(B00, [16, 84], axis=0)
        sy = sys00[k]
        i11 = T.transform(on_tall(ideal11 @ p11))
        i00 = T.transform(on_tall(c00_from_c11(X[0] @ p00, ideal11 @ p11, qh)))
        res[k] = dict(w11=w11, lo11=lo11, hi11=hi11, w00=w00,
                      lo00=w00 - np.hypot(w00 - lo00, sy), hi00=w00 + np.hypot(hi00 - w00, sy),
                      stat00=(lo00, hi00), i11=i11, i00=i00)
    return res


def load(path):
    """Rebuild R from the saved npz (keys like w11_ns20_k3)."""
    z = np.load(path)
    R = {}
    for name in z.files:
        if name == "q0":
            continue
        key, ns, k = name.rsplit("_", 2)
        R.setdefault(int(ns[2:]), {}).setdefault(int(k[1:]), {})[key] = z[name]
    return R


def main():
    if REPLOT:
        R, sys00 = load(f"{D}/vac_tensor_direct_zc00.npz"), None
    else:
        rng = np.random.default_rng(20261221)
        sys00 = systematic()
        R = {ns: run(ns, sys00, rng) for ns in (20, 50)}
        np.savez(f"{D}/vac_tensor_direct_zc00.npz", q0=T.Q0,
                 **{f"{key}_ns{ns}_k{k}": np.asarray(v) for ns in R for k in R[ns] for key, v in R[ns][k].items()})
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.8), constrained_layout=True, sharex=True)
    for i, ns in enumerate((20, 50)):
        for j, comp in enumerate(("11", "00")):
            ax = axs[i, j]
            for k in KS:
                if comp == "00" and k in (0, 5):
                    continue
                r, c = R[ns][k], COL[k]
                ax.fill_between(T.Q0, r["lo" + comp], r["hi" + comp], color=c, alpha=0.22, lw=0, zorder=1)
                ax.plot(T.Q0, r["w" + comp], "-", color=c, lw=1.2, zorder=3,
                        label=("$q^1=0$" if k == 0 else (rf"$q^1={2 * k}\pi/5$" if k < 5 else r"$q^1=2\pi$")))
                ax.plot(T.Q0, r["i" + comp], "--", color=c, lw=1.0, zorder=2)
            ax.axhline(0, color="0.6", lw=0.6, zorder=0)
            ax.set_xlim(T.Q0[0], T.Q0[-1])
            ax.set_ylabel(rf"$W^{{{comp}}}_{{\rm vac}}(q^0,q^1)$")
            ax.text(0.03, 0.95, f"({'abcd'[2 * i + j]})  $N_s={ns}$", transform=ax.transAxes, va="top")
            if i == 1:
                ax.set_xlabel(r"$q^0$")
    for j in range(2):
        hi = max(axs[0, j].get_ylim()[1], axs[1, j].get_ylim()[1])
        lo = min(axs[0, j].get_ylim()[0], axs[1, j].get_ylim()[0])
        for i in range(2):
            axs[i, j].set_ylim(lo, hi)
    h, l = axs[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="k", lw=1.2), plt.Line2D([], [], color="k", lw=1.0, ls="--")]
    l += [dev("kingston"), "ideal circuit"]
    kw = dict(frameon=False, fontsize=6.3, handlelength=1.5, columnspacing=0.8, labelspacing=0.25,
              handletextpad=0.4, borderaxespad=0.2)
    axs[0, 1].legend(h[:-2], l[:-2], loc="upper left", bbox_to_anchor=(0.0, 0.88), ncol=2, **kw)
    axs[1, 1].legend(h[-2:], l[-2:], loc="upper left", bbox_to_anchor=(0.0, 0.88), **kw)
    o = f"{D}/fig_vac_tensor_direct_zc00_lg"
    fig.savefig(o + ".pdf")
    fig.savefig(o + ".png", dpi=200)
    for ns in R if sys00 is not None else ():
        for k in KS:
            r = R[ns][k]
            i1, i0 = np.argmax(r["w11"]), np.argmax(r["w00"])
            print(f"N_s={ns} q1={2 * k}pi/5: W11 peak {r['w11'][i1]:.3f} [{r['lo11'][i1]:.3f},{r['hi11'][i1]:.3f}] at {T.Q0[i1]:.2f}"
                  f" (ideal {r['i11'].max():.3f} at {T.Q0[np.argmax(r['i11'])]:.2f}) | W00 peak {r['w00'][i0]:.4f}"
                  f" [{r['lo00'][i0]:.4f},{r['hi00'][i0]:.4f}] stat [{r['stat00'][0][i0]:.4f},{r['stat00'][1][i0]:.4f}]"
                  f" (ideal {r['i00'].max():.4f}) sys {sys00[k][i0]:.4f}")
    print("wrote", o + ".pdf/.png")


if __name__ == "__main__":
    main()
