"""Fig. 5 (fig:hwvac-tensor) rebuilt with BOTH sizes to t <= 3.5 (2026-12-21, _t35b).

Copy of scripts/kingston_vac_tensor_direct_t35.py.  N_s = 20 and N_s = 50 each merge the
2026-12-20 run (t = 0.5 .. 3) with their 2026-12-21 t = 3.5 run (scripts/kingston_j1vac_t35b_common.py).
Window sigma_t = t_max / 3 = 7/6 at both sizes.  The route systematic is redone at t_max = 3.5
(ideal circuit at N_s = 50, whose J1 card kgv_j1_ns50_x25_ext now has rows to t = 3.5).
The random draws follow the old order: N_s = 20 first, then N_s = 50, from seed 20261221.

usage: PYTHONPATH=. python scripts/kingston_vac_tensor_direct_t35b.py [check]
  check: (1) both sizes at t <= 3 with the old systematic vs data/.../vac_tensor_direct_zc00.npz;
         (2) N_s = 20 at t <= 3.5 with the old systematic vs data/.../vac_tensor_direct_zc00_t35.npz.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

CHECK = len(sys.argv) > 1 and sys.argv[1] == "check"
NSAMP = 200
sys.argv = sys.argv[:1]          # kingston_j1vac_tensor parses argv at import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_j1vac_figure as J  # noqa: E402
import kingston_j1vac_tensor as T  # noqa: E402
import kingston_vac_ward_figures as V  # noqa: E402
import kingston_j1vac_t35b_common as K  # noqa: E402
from paper_style import OI, dev  # noqa: E402
from htq_hw import circuits as Cc  # noqa: E402
from htq_hw.analyze import FAMILY_COEFF, IdealGrid, rebuild_C  # noqa: E402

D = "data/kingston_j1vac_2026-12-20"
OLD = f"{D}/vac_tensor_direct_zc00.npz"
OLD35 = f"{D}/vac_tensor_direct_zc00_t35.npz"
NPZ = f"{D}/vac_tensor_direct_zc00_t35b.npz"
FIG = f"{D}/fig_vac_tensor_direct_zc00_t35b"
KS = (0, 1, 2, 3, 4, 5)
COL = dict(zip(KS, ("0.6", OI[0], OI[1], OI[2], OI[3], OI[5])))
AT = np.abs(T.TALL)
COS = np.cos(np.outer(T.Q0, T.TALL))


class Grid:
    """Everything that depends on t_max."""

    def __init__(self, ts):
        self.ts = np.asarray(ts)
        self.tmax = float(self.ts[-1])
        self.t01 = np.r_[0.0, self.ts]
        self.tf = np.linspace(0, self.tmax, int(round(self.tmax / 0.005)) + 1)   # 0.005 spacing, as before
        self.win = np.exp(-T.TALL ** 2 / (2 * (self.tmax / 3) ** 2))

    def transform(self, Gabs):
        return 2 * T.DX * T.DT * (COS * (self.win * Gabs)).sum(1)

    def on_tall(self, vals):
        return np.where(AT <= self.tmax + 1e-9, np.interp(AT, self.t01, vals), 0.0)

    def c00_from_c11(self, c00_0, g11, qh):
        sp = CubicSpline(self.t01, g11)
        tf = self.tf
        inner = [np.trapezoid((t - tf[tf <= t]) * sp(tf[tf <= t]), tf[tf <= t]) if t > 0 else 0.0
                 for t in self.t01]
        return c00_0 - qh ** 2 * np.array(inner)

    def routes(self, g11_ts, c00_0, qh):
        p, _ = K.fit(g11_ts, None, self.ts)
        g11 = np.r_[J.damped(0.0, *p), g11_ts]
        return self.transform(self.on_tall(g11)), self.transform(self.on_tall(self.c00_from_c11(c00_0, g11, qh)))


def systematic(tmax=3.0):
    """Route systematic |route - exact| for the N_s = 50 ideal circuit at t_max (3 = the old one)."""
    G3 = Grid(np.arange(0.5, tmax + 0.01, 0.5))
    g0 = IdealGrid("htq_hw/cards/kgv_vac_ns50_x24/ideal_j0.npz")
    t0 = np.array([t for t in g0.times if t <= 6 + 1e-9])
    C00 = np.array([rebuild_C(-0.5 * g0.s_ideal("X", t, "J0"), g0.b_plain(t), g0.id_a, g0.id_b(), g0.A0) for t in t0])
    c0 = Cc.load_card("kgv_vac_ns50_x24")["center"]
    d0 = np.array([((x - c0 + 25) % 50) - 25 for x in range(50)])
    cname = J.RUNS[50][0] if tmax <= 3.0 + 1e-9 else K.EXT50
    card = Cc.load_card(cname)
    eta, c = card["couplings"]["eta"], card["center"]
    g = {f: IdealGrid(f"htq_hw/cards/{cname}/ideal_{f}.npz") for f in ("j1p1", "j1p2")}
    ideal11 = np.array([K.ideal_c11(g, eta, t) for t in G3.t01])
    d1 = np.array([((b - c + 25) % 50) - 25 for b in range(50)])
    win = np.abs(d1) <= J.WIN
    out = {}
    for k in KS:
        q = 2 * np.pi * 5 * k / 50
        qh = 2 * np.sin(q / 2)
        y00 = C00 @ np.cos(q * d0)
        ref00 = G3.transform(np.where(AT <= 6 + 1e-9, np.interp(AT, t0, y00), 0.0))
        g11 = ideal11 @ (np.cos(q * d1) * win)
        r00 = G3.transform(G3.on_tall(G3.c00_from_c11(y00[0], g11, qh)))
        out[k] = np.abs(r00 - ref00)
    return out


def run(ns, sys00, rng, t35):
    parts, ideal11, d1, ts = K.raw(ns, t35)
    G = Grid(ts)
    win = np.abs(d1) <= J.WIN
    H, E, X, c0, d0 = V.j0_data(ns)
    C0 = T.sample(parts, None)
    S11 = [T.sample(parts, rng) for _ in range(NSAMP)]
    import kingston_vac_c00_static as ST
    st_mu, st_er = ST.c00_static(ns, None if ns == 20 else 4)
    S00 = [st_mu + st_er * rng.standard_normal(len(st_mu)) for _ in range(NSAMP)]
    res = {}
    for k in KS:
        m = 2 * k if ns == 20 else 5 * k
        q = 2 * np.pi * m / ns
        qh = 2 * np.sin(q / 2)
        p11, p00 = np.cos(q * d1) * win, np.cos(q * d0)
        w11, w00 = G.routes(C0 @ p11, st_mu[m], qh)
        B = [G.routes(s1 @ p11, s0[m], qh) for s1, s0 in zip(S11, S00)]
        B11, B00 = np.array([b[0] for b in B]), np.array([b[1] for b in B])
        lo11, hi11 = np.percentile(B11, [16, 84], axis=0)
        lo00, hi00 = np.percentile(B00, [16, 84], axis=0)
        sy = sys00[k]
        i11 = G.transform(G.on_tall(ideal11 @ p11))
        i00 = G.transform(G.on_tall(G.c00_from_c11(X[0] @ p00, ideal11 @ p11, qh)))
        res[k] = dict(w11=w11, lo11=lo11, hi11=hi11, w00=w00,
                      lo00=w00 - np.hypot(w00 - lo00, sy), hi00=w00 + np.hypot(hi00 - w00, sy),
                      stat00=(lo00, hi00), i11=i11, i00=i00)
    return res


def load(path):
    z = np.load(path)
    R = {}
    for name in z.files:
        if name == "q0":
            continue
        key, ns, k = name.rsplit("_", 2)
        R.setdefault(int(ns[2:]), {}).setdefault(int(k[1:]), {})[key] = z[name]
    return R


KEYS = ("w11", "lo11", "hi11", "w00", "lo00", "hi00", "i11", "i00")


def maxdiff(Ra, Rb):
    return max(np.abs(np.asarray(Ra[k][key]) - np.asarray(Rb[k][key])).max() for k in KS for key in KEYS)


def main():
    old = load(OLD)
    if CHECK:
        sys3 = systematic(3.0)
        rng = np.random.default_rng(20261221)
        R20 = run(20, sys3, rng, t35=False)
        R50 = run(50, sys3, rng, t35=False)
        print(f"check 1: t <= 3 through the t35b code vs vac_tensor_direct_zc00.npz: "
              f"N_s = 20 max |diff| {maxdiff(R20, old[20]):.2e}, N_s = 50 max |diff| {maxdiff(R50, old[50]):.2e}")
        rng = np.random.default_rng(20261221)
        R20b = run(20, sys3, rng, t35=True)
        print(f"check 2: N_s = 20 t <= 3.5 (old systematic) vs vac_tensor_direct_zc00_t35.npz: "
              f"max |diff| {maxdiff(R20b, load(OLD35)[20]):.2e}")
        return
    for p in (NPZ, FIG + ".pdf", FIG + ".png"):
        if os.path.exists(p):
            sys.exit(f"{p} exists; not overwriting")
    sys00 = systematic(3.5)
    s3 = systematic(3.0)
    for k in KS:
        print(f"route systematic k={k}: t_max=3 max {s3[k].max():.4f}, t_max=3.5 max {sys00[k].max():.4f}")
    rng = np.random.default_rng(20261221)
    R = {20: run(20, sys00, rng, t35=True)}
    R[50] = run(50, sys00, rng, t35=True)
    np.savez(NPZ, q0=T.Q0,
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
    fig.savefig(FIG + ".pdf")
    fig.savefig(FIG + ".png", dpi=200)
    for ns in (20, 50):
        for tag, RR in (("old t<=3", old[ns]), ("new t<=3.5", R[ns])):
            for k in KS:
                r = RR[k]
                i1, i0 = np.argmax(r["w11"]), np.argmax(r["w00"])
                print(f"[{tag}] N_s={ns} q1={2 * k}pi/5: W11 peak {r['w11'][i1]:.3f} [{r['lo11'][i1]:.3f},{r['hi11'][i1]:.3f}] at {T.Q0[i1]:.3f}"
                      f" (ideal {r['i11'].max():.3f} at {T.Q0[np.argmax(r['i11'])]:.3f})"
                      + ("" if k in (0, 5) else f" | W00 peak {r['w00'][i0]:.4f} [{r['lo00'][i0]:.4f},{r['hi00'][i0]:.4f}] at {T.Q0[i0]:.3f}"
                                                 f" (ideal {r['i00'].max():.4f} at {T.Q0[np.argmax(r['i00'])]:.3f})"))
    print("wrote", NPZ, FIG + ".pdf/.png")


if __name__ == "__main__":
    main()
