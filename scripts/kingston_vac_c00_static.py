"""Equal-time vacuum C00(q1, t=0) read directly from Z-basis shots (no ancilla, no damping factor).

The J0J0 jobs of 2026-12-20 carry two t = 0 pubs per job measured in the Z setting (matter Z,
links X): plain_t0.0_Z (the prepared vacuum) and j0_t0.0_Z (a J0 insertion, diagonal in Z, so
the system bits are distributed as in the vacuum).  From the matter bits,
    J0_x = ((-1)^x - Z_x) / 2,   C00(x, x0) = < J0_x J0_x0 >.
Variants: raw; post-selected on total charge Q = 0 (sum_x Z_x = 0); Q = 0 plus every Gauss check;
and the last averaged over all insertion sites x0 of the same parity as the card's (the vacuum
is invariant under shifts by two staggered sites).  Compared, at q1 = 4 pi m / N_s, with the
Hadamard-test value (j0j0_an*/00_0.0.npz, C_cal) and the ideal circuit.
Errors: standard error over shots (bootstrap-free: C00(q) is a per-shot mean).
usage: PYTHONPATH=. python scripts/kingston_vac_c00_static.py
"""
import glob
import os
import sys

import numpy as np

sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kingston_vac_ward_figures as V  # noqa: E402
from htq_hw.analyze import gauss_keep_mask  # noqa: E402
from htq_hw.model import Lattice  # noqa: E402

RAW = "data/hw/runs/kingston/2026-12-20/raw"
JOBS = {20: ["dcjk5fcf4m3s73cf0930", "dcjk5fu3bgfs73dp7j8g", "dcjk5g4s3rfc73bb5le0"],
        50: ["dcjk36e3bgfs73dp7fa0", "dcjk36sf4m3s73cf05g0", "dcjk38m3bgfs73dp7fe0"]}
OUT = "data/kingston_j1vac_2026-12-20"


def shots(ns):
    lat = Lattice(ns)
    rows = []
    for j in JOBS[ns]:
        z = np.load(f"{RAW}/htq_bits_{j}.npz", allow_pickle=True)
        for k in z.files:
            if k.endswith("_t0.0_Z") and (":plain_" in k or ":j0_" in k):
                rows.append(z[k])
    return lat, np.concatenate(rows)


def per_shot_q(J0, x0s, d_of, ns, m):
    """Per-shot estimate of sum_x cos(q d) J0_x J0_x0, averaged over the x0 in x0s."""
    q = 2 * np.pi * m / ns
    acc = 0.0
    for x0 in x0s:
        acc = acc + (J0 * np.cos(q * d_of(x0))) .sum(1) * J0[:, x0]
    return acc / len(x0s)


def c00_static(ns, window=None):
    """C00(q1, t=0) per lattice momentum m from Z-basis shots: Q = 0 and the Gauss checks within
    `window` of each x0 (None: all), averaged over x0 of the insertion parity.  -> (mean, err) arrays."""
    lat, b = shots(ns)
    _, _, _, c0, _ = V.j0_data(ns)
    Z = 1 - 2 * b[:, [lat.site_qubit(n) for n in range(ns)]].astype(np.int8)
    J0 = ((-1) ** np.arange(ns) - Z) / 2
    q0 = Z.sum(1) == 0
    same = [x for x in range(ns) if x % 2 == c0 % 2]
    w = ns // 2 if window is None else window
    keep = {x0: q0 & gauss_keep_mask(b, lat, x0, w) for x0 in same} if window is not None else None
    allk = q0 & gauss_keep_mask(b, lat, c0, w) if window is None else None
    mu, er = np.zeros(ns // 2 + 1), np.zeros(ns // 2 + 1)
    for m in range(ns // 2 + 1):
        q = 2 * np.pi * m / ns
        if keep is None:          # one mask: average over x0 per shot, then the standard error
            d_of = lambda x0: np.array([((x - x0 + ns // 2) % ns) - ns // 2 for x in range(ns)])
            v = per_shot_q(J0[allk], same, d_of, ns, m)
            mu[m], er[m] = v.mean(), v.std() / np.sqrt(len(v))
            continue
        vals = []                 # one mask per x0, shots shared: fully correlated error bound
        for x0 in same:
            d = np.array([((x - x0 + ns // 2) % ns) - ns // 2 for x in range(ns)])
            v = (J0[keep[x0]] * np.cos(q * d)).sum(1) * J0[keep[x0], x0]
            vals.append((v.mean(), v.std() / np.sqrt(len(v))))
        mu[m] = np.mean([a for a, _ in vals])
        er[m] = np.mean([e for _, e in vals])
    return mu, er


def main():
    for ns in (20, 50):
        lat, b = shots(ns)
        H, E, X, c0, d0 = V.j0_data(ns)
        sites = [lat.site_qubit(n) for n in range(ns)]
        Z = 1 - 2 * b[:, sites].astype(np.int8)
        J0 = ((-1) ** np.arange(ns) - Z) / 2
        q0 = Z.sum(1) == 0
        gauss = gauss_keep_mask(b, lat, c0, ns // 2)
        d_of = lambda x0: np.array([((x - x0 + ns // 2) % ns) - ns // 2 for x in range(ns)])
        same = [x for x in range(ns) if x % 2 == c0 % 2]
        sel = {"raw": np.ones(len(b), bool), "Q=0": q0, "Q=0+Gauss": q0 & gauss}
        print(f"\nN_s = {ns}: {len(b)} shots; kept Q=0 {q0.mean():.3f}, Q=0+Gauss {(q0 & gauss).mean():.3f}; "
              f"insertion site {c0}")
        print("   m    q1   ideal  | Hadamard       | raw            | Q=0            | Q=0+Gauss      | +avg x0")
        rows = []
        for m in range(0, ns // 2 + 1, 1 if ns == 20 else 5):
            q = 2 * np.pi * m / ns
            ph = np.cos(q * d0)
            ideal, had, her = X[0] @ ph, H[0] @ ph, np.sqrt((E[0] ** 2) @ ph ** 2)
            vals = []
            for key in ("raw", "Q=0", "Q=0+Gauss"):
                v = per_shot_q(J0[sel[key]], [c0], d_of, ns, m)
                vals.append((v.mean(), v.std() / np.sqrt(len(v))))
            v = per_shot_q(J0[sel["Q=0+Gauss"]], same, d_of, ns, m)
            vals.append((v.mean(), v.std() / np.sqrt(len(v))))
            rows.append([m, 4 * np.pi * m / ns, ideal, had, her] + [x for p in vals for x in p])
            print(f"  {m:2d}  {4 * np.pi * m / ns:5.3f}  {ideal:+.4f} | {had:+.4f}({her:.4f}) | "
                  + " | ".join(f"{a:+.4f}({e:.4f})" for a, e in vals))
        np.savetxt(f"{OUT}/vac_c00_static_ns{ns}.txt", np.array(rows), fmt="%.5f",
                   header="m q1 ideal hadamard err raw err Q0 err Q0gauss err Q0gauss_avgx0 err   (C00(q1, t=0))")


if __name__ == "__main__":
    main()
