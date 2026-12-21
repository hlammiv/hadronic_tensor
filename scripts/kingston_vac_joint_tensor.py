"""Vacuum W11 and W00 at N_s = 20 from a joint fit of the J1J1 and J0J0 ibm_kingston runs
(2026-12-20, insertion at site / bond 11, same qubits), at every lattice momentum.

In 1+1D the vacuum tensor has one structure function, so on the meson line both correlators
share the pole omega(q), the phase and the damping, and the Ward identity fixes the ratio of
residues:
    G11(q, t) = A e^{-gamma t} cos(omega t + phi)                       (J1J1, t = 0.5 .. 3)
    G00(q, t) = (qhat^2 / omega^2) A e^{-gamma t} cos(omega t + phi)    (J0J0, t = 0, 0.5, 1, 2)
with qhat = 2 sin(q / 2), q = q1 / 2 per staggered site (the Ward convention of
scripts/kingston_vac_ward_figures.py: both transforms without Delta x).  The J0J0 rows are left
out at q1 = 0 (G00 vanishes, the data show only the calibration offset) and at q1 = 2 pi
(J0 data biased).  G11 is the cosine transform over bonds |b - b0| <= 3, G00 over all sites.

W^{mu nu} is the windowed transform of the fitted forms (eq:ft-reg, sigma_t = 1,
Delta t = 0.5, Delta x = 1/2, factor 2 for E > 0), as in scripts/kingston_j1vac_tensor.py.
Errors: Monte Carlo, 200 draws.  J1J1: raw damping factors and bond signals redrawn as in
kingston_j1vac_tensor.py.  J0J0: each site redrawn from its calibrated error (per-site damping,
so independent across sites).  The joint fit is redone per draw; bands are 16-84%.
The ideal circuit goes through the same fit (exact grids, t = 0 .. 3 for J1J1, 0 .. 2 for J0J0).

usage: PYTHONPATH=. python scripts/kingston_vac_joint_tensor.py [NSAMP]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

NSAMP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
NS_ARG = int(sys.argv[2]) if len(sys.argv) > 2 else 20
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_j1vac_figure as J  # noqa: E402
import kingston_j1vac_tensor as T  # noqa: E402
import kingston_vac_ward_figures as V  # noqa: E402
from paper_style import dev  # noqa: E402

NS = NS_ARG                    # 20: all momenta and the figures; 50: the momenta shared with N_s = 20
D = "data/kingston_j1vac_2026-12-20"
T11 = J.TS                               # 0.5 .. 3
T00 = np.array(V.T0)                     # 0, 0.5, 1, 2
T11I = np.r_[0.0, J.TS]                  # ideal grid includes t = 0
LO, HI = [-2, 0.5, -2 * np.pi, -1], [2, np.pi / J.DT, 2 * np.pi, 2]


def model(p, t, r=1.0):
    A, w, ph, g = p
    return r * A * np.exp(-g * t) * np.cos(w * t + ph)


def jfit(y11, e11, t11, y00, e00, qh):
    """Joint fit; y00 None -> J1J1 only."""
    best = None
    for w0 in np.linspace(1.5, 5.5, 9):
        def res(p):
            r = [(model(p, t11) - y11) / e11]
            if y00 is not None:
                r.append((model(p, T00, (qh / p[1]) ** 2) - y00) / e00)
            return np.concatenate(r)
        try:
            s = least_squares(res, [np.abs(y11).max(), w0, 0.0, 0.05], bounds=(LO, HI), max_nfev=4000)
        except ValueError:
            continue
        if best is None or s.cost < best.cost:
            best = s
    return best.x, 2 * best.cost


def tensors(p, qh):
    at = np.abs(T.TALL)
    return T.transform(model(p, at)), T.transform(model(p, at, (qh / p[1]) ** 2))


G = {}


def one(m):
    """Everything for one momentum (runs in a worker; inputs in the module global G)."""
    S11, S00, C11, H, E, X, ideal11, d1, d0, win = (G[k] for k in
        ("S11", "S00", "C11", "H", "E", "X", "ideal11", "d1", "d0", "win"))
    q = 2 * np.pi * m / NS
    qh = 2 * np.sin(q / 2)
    p11, p00 = np.cos(q * d1) * win, np.cos(q * d0)
    use00 = 0 < m < NS // 2
    e11 = np.std([s @ p11 for s in S11], axis=0)
    e00 = np.sqrt((E ** 2) @ p00 ** 2)
    y00 = (H @ p00) if use00 else None
    p, chi2 = jfit(C11 @ p11, e11, T11, y00, e00, qh)
    w11, w00 = tensors(p, qh)
    B11, B00, OM, Z = [], [], [], []
    for s1, s0 in zip(S11, S00):
        ps, _ = jfit(s1 @ p11, e11, T11, (s0 @ p00) if use00 else None, e00, qh)
        a, b = tensors(ps, qh)
        B11.append(a); B00.append(b); OM.append(ps[1]); Z.append(ps[0] * np.cos(ps[2]))
    yi00 = X @ p00 if use00 else None                     # ideal circuit, same fit, uniform weights
    pi_, _ = jfit(ideal11 @ p11, np.full(len(T11I), 0.01), T11I, yi00, np.full(len(T00), 0.01), qh)
    wi11, wi00 = tensors(pi_, qh)
    pj, _ = jfit(C11 @ p11, e11, T11, None, None, qh)     # J1J1-only pole, for comparison
    dof = len(T11) + (len(T00) if use00 else 0) - 4
    res = dict(q1=2 * q, w11=w11, w00=w00, b11=np.percentile(B11, [16, 84], axis=0),
               b00=np.percentile(B00, [16, 84], axis=0), wi11=wi11, wi00=wi00)
    row = (m, 2 * q, p[1], np.std(OM), p[0] * np.cos(p[2]), np.std(Z), chi2 / dof, pj[1], pi_[1],
           pi_[0] * np.cos(pi_[2]))
    return m, res, row, use00


def main():
    rng = np.random.default_rng(1220)
    parts, ideal11, d1 = T.raw(NS)
    H, E, X, c0, d0 = V.j0_data(NS)
    G.update(S11=[T.sample(parts, rng) for _ in range(NSAMP)], C11=T.sample(parts, None),
             H=H, E=E, X=X, ideal11=ideal11, d1=d1, d0=d0, win=np.abs(d1) <= J.WIN)
    G["S00"] = [H + E * rng.standard_normal(H.shape) for _ in range(NSAMP)]
    ms = np.arange(0, NS // 2 + 1) if NS == 20 else np.array(COMMON50)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(4) as pool:
        got = pool.map(one, ms)
    out, rows = {}, []
    for m, res, row, use00 in got:
        out[m] = res
        rows.append(row)
        print(f"m={m:2d} q1={row[1]:5.3f}  joint omega {row[2]:.3f}({row[3]:.3f}) Z {row[4]:.3f}({row[5]:.3f})"
              f"  chi2/dof {row[6]:.2f}  | J1-only omega {row[7]:.3f} | ideal omega {row[8]:.3f} Z {row[9]:.3f}"
              + ("" if use00 else "   (J1J1 only)"))

    np.savez(f"{D}/vac_joint_tensor_fits_ns{NS}.npz", q0=T.Q0,
             **{f"{k}_{m}": np.asarray(v) for m in out for k, v in out[m].items()})
    if NS != 20:
        np.savetxt(f"{D}/vac_joint_tensor_ns{NS}.txt", np.array(rows), fmt="%.5f",
                   header=f"m q1 omega_joint err Z_joint err chi2/dof omega_J1only omega_ideal Z_ideal  ({NSAMP} MC draws)")
        fig_common()
        return
    fig_five(out)
    cmap = plt.get_cmap("Blues")
    col = {m: cmap(0.35 + 0.65 * m / ms[-1]) for m in ms}
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), constrained_layout=True, sharex=True)
    for j, (key, bkey, ikey, lab) in enumerate((("w11", "b11", "wi11", r"$W^{11}_{\rm vac}(q^0,q^1)$"),
                                                ("w00", "b00", "wi00", r"$W^{00}_{\rm vac}(q^0,q^1)$"))):
        for m in ms:
            r = out[m]
            axs[0, j].fill_between(T.Q0, r[bkey][0], r[bkey][1], color=col[m], alpha=0.25, lw=0)
            axs[0, j].plot(T.Q0, r[key], "-", color=col[m], lw=1.0)
            axs[1, j].plot(T.Q0, r[ikey], "-", color=col[m], lw=1.0)
        for i in range(2):
            axs[i, j].set_ylabel(lab)
            axs[i, j].axhline(0, color="0.6", lw=0.6, zorder=0)
            axs[i, j].set_xlim(T.Q0[0], T.Q0[-1])
        axs[1, j].set_xlabel(r"$q^0$")
    for i, name in enumerate((dev("kingston"), "ideal circuit")):
        for j in range(2):
            axs[i, j].text(0.03, 0.95, f"({'abcd'[2 * i + j]})  {name}", transform=axs[i, j].transAxes,
                           va="top", fontsize=7.5)
    for j in range(2):
        top = max(axs[0, j].get_ylim()[1], axs[1, j].get_ylim()[1])
        axs[0, j].set_ylim(top=top); axs[1, j].set_ylim(top=top)
    sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap([col[m] for m in ms]),
                               norm=matplotlib.colors.BoundaryNorm(np.r_[ms - 0.5, ms[-1] + 0.5], len(ms)))
    cb = fig.colorbar(sm, ax=axs, shrink=0.8, pad=0.01, ticks=ms[::2])
    cb.ax.set_yticklabels([rf"${m}\pi/5$" if m else "$0$" for m in ms[::2]], fontsize=7)
    cb.set_label(r"$q^1$  ($N_s=20$)")
    o = f"{D}/fig_vac_joint_tensor"
    fig.savefig(o + ".pdf")
    fig.savefig(o + ".png", dpi=200)
    np.savetxt(o + ".txt", np.array(rows), fmt="%.5f",
               header=f"m q1 omega_joint err Z_joint err chi2/dof omega_J1only omega_ideal Z_ideal  ({NSAMP} MC draws)")
    print("wrote", o + ".pdf/.png/.txt")


COMMON50 = (5, 10, 15, 20, 25)            # q1 = 2 pi k / 5, shared by N_s = 20 (m = 2k) and 50 (m = 5k)
FIVE = (1, 3, 5, 7, 9)                    # evenly spaced, all with the joint fit


def fig_five(out):
    """Hardware (solid, 16-84% band) and ideal circuit (dashed) on the same axes, five momenta."""
    from paper_style import OI
    cols = dict(zip(FIVE, (OI[0], OI[1], OI[2], OI[3], OI[5])))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)
    for ax, key, bkey, ikey, lab in ((axs[0], "w11", "b11", "wi11", r"$W^{11}_{\rm vac}(q^0,q^1)$"),
                                     (axs[1], "w00", "b00", "wi00", r"$W^{00}_{\rm vac}(q^0,q^1)$")):
        for m in FIVE:
            r, c = out[m], cols[m]
            ax.fill_between(T.Q0, r[bkey][0], r[bkey][1], color=c, alpha=0.22, lw=0, zorder=1)
            ax.plot(T.Q0, r[key], "-", color=c, lw=1.2, zorder=3, label=rf"$q^1={m}\pi/5$")
            ax.plot(T.Q0, r[ikey], "--", color=c, lw=1.0, zorder=2)
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        ax.set_xlim(T.Q0[0], T.Q0[-1])
        ax.set_xlabel(r"$q^0$")
        ax.set_ylabel(lab)
    axs[0].set_ylim(bottom=0)
    axs[1].set_ylim(bottom=-0.005)
    h, l = axs[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="0.3", lw=1.2), plt.Line2D([], [], color="0.3", lw=1.0, ls="--")]
    l += [dev("kingston"), "ideal circuit"]
    fig.legend(h, l, frameon=False, fontsize=6.5, loc="outside upper center", ncol=7, handlelength=1.8,
               columnspacing=1.0)
    axs[0].text(0.03, 0.95, r"(a)  $N_s=20$", transform=axs[0].transAxes, va="top")
    axs[1].text(0.03, 0.95, "(b)", transform=axs[1].transAxes, va="top")
    o = f"{D}/fig_vac_joint_tensor_five"
    fig.savefig(o + ".pdf")
    fig.savefig(o + ".png", dpi=200)
    print("wrote", o + ".pdf/.png")


def fig_common():
    """N_s = 20 and 50 at the shared momenta q1 = 2 pi k / 5: hardware solid with band, ideal dashed."""
    from paper_style import OI
    z = {20: np.load(f"{D}/vac_joint_tensor_fits_ns20.npz"), 50: np.load(f"{D}/vac_joint_tensor_fits_ns50.npz")}
    ks = (1, 2, 3, 4, 5)
    cols = dict(zip(ks, (OI[0], OI[1], OI[2], OI[3], OI[5])))
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), constrained_layout=True, sharex=True)
    for i, ns in enumerate((20, 50)):
        for j, (key, bkey, ikey, lab) in enumerate((("w11", "b11", "wi11", r"$W^{11}_{\rm vac}(q^0,q^1)$"),
                                                    ("w00", "b00", "wi00", r"$W^{00}_{\rm vac}(q^0,q^1)$"))):
            ax = axs[i, j]
            for k in ks:
                m = 2 * k if ns == 20 else 5 * k
                c = cols[k]
                b = z[ns][f"{bkey}_{m}"]
                ax.fill_between(T.Q0, b[0], b[1], color=c, alpha=0.22, lw=0, zorder=1)
                ax.plot(T.Q0, z[ns][f"{key}_{m}"], "-", color=c, lw=1.2, zorder=3,
                        label=rf"$q^1={2 * k}\pi/5$" if k < 5 else r"$q^1=2\pi$")
                ax.plot(T.Q0, z[ns][f"{ikey}_{m}"], "--", color=c, lw=1.0, zorder=2)
            ax.axhline(0, color="0.6", lw=0.6, zorder=0)
            ax.set_xlim(T.Q0[0], T.Q0[-1])
            ax.set_ylabel(lab)
            ax.text(0.03, 0.95, f"({'abcd'[2 * i + j]})  $N_s={ns}$", transform=ax.transAxes, va="top")
            if i == 1:
                ax.set_xlabel(r"$q^0$")
    for j in range(2):
        lo = min(axs[0, j].get_ylim()[0], axs[1, j].get_ylim()[0])
        hi = max(axs[0, j].get_ylim()[1], axs[1, j].get_ylim()[1])
        for i in range(2):
            axs[i, j].set_ylim(lo, hi)
    h, l = axs[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="0.3", lw=1.2), plt.Line2D([], [], color="0.3", lw=1.0, ls="--")]
    l += [dev("kingston"), "ideal circuit"]
    fig.legend(h, l, frameon=False, fontsize=6.5, loc="outside upper center", ncol=7, handlelength=1.8,
               columnspacing=1.0)
    o = f"{D}/fig_vac_joint_tensor_ns20_ns50"
    fig.savefig(o + ".pdf")
    fig.savefig(o + ".png", dpi=200)
    print("wrote", o + ".pdf/.png")


if __name__ == "__main__":
    main()
