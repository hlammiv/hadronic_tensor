"""Round-2 review items E2 / RW-7: the folded second branch M'.

Reads the stored exact-diagonalization levels data/deep_levels[_<tag>]_ns*.npz
(gaps, T2 phases) and assigns the two branches of the single-meson band with
the fine-zone picture documented in scripts/coupling_scan.py:14-23:

    one smooth band E(p), p in (-pi, pi];  T2 momentum k = 2p mod 2pi
    branch 1: E1(k) = E(k/2)          (|p| <= pi/2)
    branch 2: E2(k) = E(pi - k/2)     (|p| >= pi/2)
    E2(k = pi) = E1(k = pi) exactly (S-doublet)

Assignment rule (signed T2 momentum, NOT |phase| buckets): at each signed k
the two lowest non-vacuum levels below 2M are E1(k) and E2(k); at k = pi
they are the degenerate doublet.  The rule is then CHECKED against the
fine-zone picture: the cosine-series interpolant (coupling_scan.trig_coeffs
logic, re-implemented here to avoid importing a script with side effects)
of the N_x = 10 fine band is evaluated on every other volume's fine grid.

For comparison it also reproduces the scripts/predict_tables.py band-2 rule
(|phase| buckets, g > E1 + 1e-6, levels below 2M) to identify how the M' row
of Table tab:points was produced, and both candidate thresholds:
    M + E2(0)   and   min_k [E1(k) + E2(k)]  (grid and clamped-spline).

Read-only on existing data; writes data/round2_spectrum_bands.json.

  PYTHONPATH=. .venv/bin/python scripts/round2_spectrum_bands.py
"""
import json

import numpy as np
from scipy.interpolate import CubicSpline

VOLS = (8, 10, 12, 14, 16, 18, 20)
TAGS = {"production": "", "dhk": "_dhk", "cgkel": "_cgkel",
        "cgkinA": "_cgkinA", "cgkinB": "_cgkinB"}
TOL = 2e-5          # eigsh splits degenerate +-k pairs by up to ~1e-5


def trig_coeffs(pabs, E):
    n = np.arange(len(pabs))
    return np.linalg.solve(np.cos(np.outer(pabs, n)), E)


def trig_eval(a, p):
    n = np.arange(len(a))
    return np.cos(np.outer(np.atleast_1d(p), n)) @ a


def branches(tag, ns):
    """Return dict k_j -> (E1, E2) for j = 0..nx//2 (|k| <= pi), using the
    signed-momentum rule, plus M and 2M."""
    d = np.load(f"data/deep_levels{TAGS[tag]}_ns{ns}.npz")
    g, ph = d["gaps"], d["phases"]
    nx = ns // 2
    j = np.rint(ph * nx / (2 * np.pi)).astype(int) % nx      # signed k index
    M = np.sort(g[(j == 0) & (g > 0.1)])[0]
    # the stored phases must sit on the T2 grid for every level used below
    # (levels in clusters truncated by the eigsh cutoff, far above 2M, need
    # not: see coupling_scan.resolve_t2)
    low = g < 2 * M
    assert np.allclose(np.exp(1j * ph[low]),
                       np.exp(2j * np.pi * j[low] / nx), atol=1e-4)
    out = {}
    for jj in range(nx):
        lv = np.sort(g[(j == jj) & (g > 0.1) & (g < 2 * M - 1e-6)])
        out[jj] = lv
    return out, float(M), nx, (g, ph)


def predict_tables_rule(g, ph):
    """scripts/predict_tables.py lines 39-62, verbatim logic."""
    ks = np.unique(np.round(np.abs(ph), 6))
    band1 = []
    for kk in ks:
        m = np.isclose(np.abs(ph), kk) & (g > 0.1)
        band1.append((kk, g[m].min()))
    band1 = np.array(sorted(band1))
    M = band1[0, 1]
    b1 = band1[band1[:, 1] < 2 * M - 1e-6]
    b2 = []
    for kk, e1 in b1:
        m = np.isclose(np.abs(ph), kk) & (g > e1 + 1e-6) & (g < 2 * M - 1e-6)
        if m.any():
            b2.append((kk, g[m].min()))
    b2 = np.array(sorted(b2))
    thr = None
    if len(b2) >= len(b1) - 1:
        E1 = CubicSpline(b1[:, 0], b1[:, 1], bc_type=((1, 0.0), (1, 0.0)))
        E2 = CubicSpline(b2[:, 0], b2[:, 1], bc_type=((1, 0.0), (1, 0.0)))
        pg = np.linspace(0, np.pi, 400)
        s = E1(pg) + E2(pg)
        thr = (float(s.min()), float(pg[np.argmin(s)]))
    return b1, b2, thr


res = {}
for tag in TAGS:
    print(f"\n{'=' * 72}\n{tag}")
    res[tag] = {}
    fine = {}
    for ns in VOLS:
        lv, M, nx, (g, ph) = branches(tag, ns)
        row = dict(nx=nx, M=M, twoM=2 * M)
        ks, E1, E2 = [], [], []
        ok = True
        for jj in range(nx // 2 + 1):
            k = 2 * np.pi * jj / nx
            a = lv[jj]
            if jj == 0:
                # k = 0: singlets, band 1 then band 2
                if len(a) < 2:
                    ok = False
                    break
                e1, e2 = a[0], a[1]
            elif 2 * jj == nx:
                # k = pi: S-doublet
                if len(a) < 2:
                    ok = False
                    break
                e1, e2 = a[0], a[1]
            else:
                b = lv[nx - jj]                 # the -k partner
                if len(a) < 2 or len(b) < 2:
                    ok = False
                    break
                assert abs(a[0] - b[0]) < TOL and abs(a[1] - b[1]) < TOL, \
                    (tag, ns, jj, a[:2], b[:2])
                e1, e2 = a[0], a[1]
            ks.append(k), E1.append(e1), E2.append(e2)
        if not ok:
            print(f"  ns={ns}: fewer than two levels below 2M at some k; "
                  f"branch 2 not fully below 2M")
            res[tag][str(ns)] = dict(row, complete=False)
            continue
        ks, E1, E2 = map(np.array, (ks, E1, E2))
        # fine band: p = k/2 (branch 1) and p = pi - k/2 (branch 2)
        p = np.concatenate([ks / 2, np.pi - ks / 2])
        E = np.concatenate([E1, E2])
        o = np.argsort(p)
        p, E = p[o], E[o]
        if nx % 2 == 0:
            # p = pi/2 appears twice (the doublet): keep one, record splitting
            i = np.flatnonzero(np.isclose(p, np.pi / 2))
            row["doublet_split_kpi"] = float(abs(E[i[0]] - E[i[1]]))
            p, E = np.delete(p, i[1]), np.delete(E, i[1])
        fine[ns] = (p, E)
        row.update(
            complete=True, k=ks.tolist(), E1=E1.tolist(), E2=E2.tolist(),
            E1_pi=float(E1[-1]) if nx % 2 == 0 else None,
            E2_0=float(E2[0]),
            E2_min_grid=float(E2.min()), k_at_E2_min=float(ks[np.argmin(E2)]),
            E2_max_grid=float(E2.max()), k_at_E2_max=float(ks[np.argmax(E2)]),
            E2_monotone_down=bool(np.all(np.diff(E2) < 0)),
            thr_M_plus_E2_0=float(M + E2[0]),
            thr_min_grid=float((E1 + E2).min()),
            k_at_thr_min_grid=float(ks[np.argmin(E1 + E2)]),
        )
        b1, b2, thr = predict_tables_rule(g, ph)
        row["predict_tables_b2_min"] = float(b2[:, 1].min()) if len(b2) else None
        row["predict_tables_b2_k_at_min"] = (
            float(b2[np.argmin(b2[:, 1]), 0]) if len(b2) else None)
        row["predict_tables_b2_n"] = int(len(b2))
        row["predict_tables_b1_n"] = int(len(b1))
        row["predict_tables_thr_spline"] = thr
        res[tag][str(ns)] = row
        dbl = (f"  doublet split {row['doublet_split_kpi']:.1e}"
               if nx % 2 == 0 else "  (odd N_x: no k = pi)")
        print(f"  ns={ns:2d} N_x={nx:2d}  M={M:.7f}  "
              f"E2(0)={E2[0]:.7f}  min_grid E2={E2.min():.7f} at "
              f"k={ks[np.argmin(E2)]/np.pi:.3f}pi  "
              f"down={row['E2_monotone_down']}{dbl}")
        print(f"         thr: M+E2(0)={M+E2[0]:.4f}  min_k[E1+E2] grid="
              f"{(E1+E2).min():.4f} at k={ks[np.argmin(E1+E2)]/np.pi:.3f}pi"
              f"  | predict_tables rule: b2 min={row['predict_tables_b2_min']}"
              f" at |k|={row['predict_tables_b2_k_at_min']}, "
              f"{len(b2)}/{len(b1)} momenta, spline thr={thr}")
    # fine-zone smoothness: N_x = 10 interpolant against every other volume
    if 20 in fine:
        a = trig_coeffs(*fine[20])
        chk = {}
        for ns, (p, E) in fine.items():
            if ns == 20:
                continue
            dev = float(np.abs(trig_eval(a, p) - E).max())
            chk[str(ns)] = dev
        res[tag]["fine_band_interp_ns20_maxdev"] = chk
        pg = np.linspace(0, np.pi, 2001)
        Ef = trig_eval(a, pg)
        # one-band fold: E1(k) = E(k/2), E2(k) = E(pi - k/2)
        kg = np.linspace(0, np.pi, 2001)
        s = trig_eval(a, kg / 2) + trig_eval(a, np.pi - kg / 2)
        res[tag]["fine_band_ns20"] = dict(
            E_p0=float(Ef[0]), E_phalf=float(trig_eval(a, np.pi / 2)[0]),
            E_ppi=float(Ef[-1]), E_max=float(Ef.max()),
            p_at_max=float(pg[np.argmax(Ef)]),
            monotone_up=bool(np.all(np.diff(Ef) > -1e-12)),
            thr_min_interp=float(s.min()), k_at_thr=float(kg[np.argmin(s)]),
            E2_min_interp=float(trig_eval(a, np.pi - kg / 2).min()),
            k_at_E2_min_interp=float(
                kg[np.argmin(trig_eval(a, np.pi - kg / 2))]),
        )
        print(f"  fine band (N_x=10 cosine interpolant): E(0)={Ef[0]:.6f} "
              f"E(pi/2)={trig_eval(a, np.pi/2)[0]:.6f} E(pi)={Ef[-1]:.6f} "
              f"max={Ef.max():.6f} at p={pg[np.argmax(Ef)]/np.pi:.3f}pi "
              f"monotone={res[tag]['fine_band_ns20']['monotone_up']}")
        print(f"  folded threshold min_k[E(k/2)+E(pi-k/2)] = {s.min():.4f} "
              f"at k={kg[np.argmin(s)]/np.pi:.3f}pi;  min_k E2 (interp) = "
              f"{res[tag]['fine_band_ns20']['E2_min_interp']:.6f} at "
              f"k={res[tag]['fine_band_ns20']['k_at_E2_min_interp']/np.pi:.3f}pi")
        print(f"  max |interp(N_x=10) - level| on other volumes' fine grids: "
              + ", ".join(f"ns={k}: {v:.1e}" for k, v in chk.items()))

json.dump(res, open("data/round2_spectrum_bands.json", "w"), indent=1)
print("\nwrote data/round2_spectrum_bands.json")
