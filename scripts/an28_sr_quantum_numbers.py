"""(S, R) quantum numbers of the named P = 0 states (board card AN-28, rev 2).

S = one-staggered-site shift combined with charge conjugation (S^2 = T2^dag),
R = spatial reflection of the Gauss-law-resolved Q = 0 sector.  Both are
built exactly as in scripts/round2_mstar.py (S: signed permutation with signs
fixed on a spanning tree of the hop graph, [H, S] = 0 asserted; R:
PhysicalBasis.reflection of htensor/gaugefixed.py).  Every reflection variant
(centre shift 0, 1, 2 staggered sites, with and without the staggered phase)
is tested against H, and the eigenvalues are reported for each variant that
commutes, so the site- versus bond-centred convention is explicit.

Eigenvalues are quoted relative to the vacuum.  At P = 0, S^2 = 1, and
R S R = S^dag = S, so (S, R) are simultaneous labels there.

Named states (P = 0 gaps at the production couplings):
  M     2.7452   meson, k = 0
  M'    3.2853   folded branch at k = 0
  M*+   5.0003   M* pair, lower
  M*-   5.0079   M* pair, upper
  MM'   ~6.03    lowest levels near E_M + E_M'(0) = 6.030

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/an28_sr_quantum_numbers.py \
      > data/an28_sr_quantum_numbers.txt      (about 30 s, N_s = 8..16)
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np                                             # noqa: E402
import scipy.sparse as sp                                      # noqa: E402
import scipy.sparse.linalg as spla                             # noqa: E402
from scipy.sparse.csgraph import breadth_first_order           # noqa: E402

from htensor import Z2Lattice                                  # noqa: E402
from htensor.gaugefixed import PhysicalBasis                   # noqa: E402
from htensor.gf_engine import (GFHamiltonian, GFSpace,         # noqa: E402
                               _bloch_to_sector, _sector_hamiltonian)

PROD = (0.7, 1.1, 1.3)
VOLS = [int(a) for a in sys.argv[1:]] or [8, 10, 12, 14, 16]
NLEV = 16
T0 = time.time()


def build(ns, coup=PROD):
    lat = Z2Lattice(ns, pbc=True)
    s = GFSpace(lat)
    H = GFHamiltonian(s, *coup)
    dim = s.dim
    hop = []
    for b in range(ns):
        I, J, sh, _ = s.bond_pairs(b)
        Mh = sp.coo_matrix((0.5 * sh.astype(float), (I, J)), shape=(dim, dim))
        hop.append((Mh + Mh.T).tocsr())
    Hhop = sum(hop).tocsr()
    Hmat = (sp.diags(H.diag) + coup[2] * Hhop).tocsr()
    t, phi = s.translation()
    T2 = sp.coo_matrix((phi.astype(float), (t, np.arange(dim))),
                       shape=(dim, dim)).tocsr()
    # S = T1 C: z'_n = 1 - z_{n-1}, e'_n = e_{n-1}, signs from a spanning tree
    mask = (1 << ns) - 1
    zc = (~s.z) & mask
    z2 = ((zc << 1) | (zc >> (ns - 1))) & mask
    h2 = ((1 - s.es[ns - 1]) // 2).astype(np.int64)
    tt = s.lut[(z2 << 1) | h2]
    assert np.all(tt >= 0)
    P = sp.coo_matrix((np.ones(dim), (tt, np.arange(dim))), shape=(dim, dim)).tocsr()
    Hp = (P @ Hhop @ P.T).tocsr()
    order, pred = breadth_first_order(abs(Hhop), 0, directed=False)
    assert len(order) == dim
    o = order[1:]
    ratio = np.asarray(Hhop[o, pred[o]]).ravel() / np.asarray(Hp[o, pred[o]]).ravel()
    d = np.zeros(dim)
    d[order[0]] = 1.0
    for j, pj, r in zip(o, pred[o], ratio):
        d[j] = d[pj] * r
    S = (sp.diags(d) @ P).tocsr()
    chk = dict(comm_HS=abs(S @ Hmat - Hmat @ S).max(),
               S2_T2dag=abs(S @ S - T2.T).max())
    # every reflection variant that commutes with H
    b = PhysicalBasis(lat)
    sel = np.flatnonzero(b.q == 0)
    assert np.array_equal(b.z[sel], s.z) and np.array_equal(b.h[sel], s.h)
    Rs = {}
    for shift in (0, 1, 2, 3):
        for stag in (False, True):
            R = b.reflection(shift, stag)[sel][:, sel].tocsr()
            if abs(R).sum(axis=1).min() < 0.5:
                continue
            if abs(Hmat @ R - R @ Hmat).max() > 1e-9:
                continue
            if abs(R @ T2 @ R.T - T2.T).max() > 1e-9:
                continue
            Rs[(shift, stag)] = R
    return s, H, S, Rs, chk


def p0_levels(s, H, nlev):
    Hk, _, idx = _sector_hamiltonian(s, H, 0.0)
    if Hk.shape[0] <= 2500:
        w, v = np.linalg.eigh(Hk.toarray())
        w, v = w[:nlev], v[:, :nlev]
    else:
        w, v = spla.eigsh(Hk, k=nlev, which="SA", tol=1e-13, ncv=max(3 * nlev, 40))
        o = np.argsort(w)
        w, v = w[o], v[:, o]
    return w, [_bloch_to_sector(s, v[:, i], 0.0, idx) for i in range(len(w))]


def ev(op, v):
    return np.vdot(v, op @ v).real


def name(g):
    for lab, e, tol in (("M", 2.7452, 2e-3), ("M'", 3.2853, 2e-3),
                        ("M*-", 5.0079, 1.5e-3), ("M*+", 5.0003, 7e-3)):
        if abs(g - e) < tol:
            return lab
    return ""


print(__doc__.split("\n\n")[0])
print(f"couplings (m0, g2, eta) = {PROD}; volumes N_s = {VOLS}\n")
summary = {}
for ns in VOLS:
    s, H, S, Rs, chk = build(ns)
    w, vecs = p0_levels(s, H, NLEV)
    v0 = vecs[0]
    s0 = ev(S, v0)
    r0 = {k: ev(R, v0) for k, R in Rs.items()}
    keys = sorted(Rs)
    print(f"N_s = {ns} (N_x = {ns // 2}): Q=0 physical dim {s.dim}, "
          f"|[H,S]| {chk['comm_HS']:.1e}, |S^2 - T2^dag| {chk['S2_T2dag']:.1e}")
    print("  reflection variants commuting with H (centre shift in staggered "
          "sites, staggered phase): " + ", ".join(str(k) for k in keys))
    print(f"  vacuum absolute eigenvalues: S {s0:+.6f}, " +
          ", ".join(f"R{k} {r0[k]:+.6f}" for k in keys))
    hdr = "  ".join(f"R{k}" for k in keys)
    print(f"  {'gap':>12s}  {'state':5s}  S/S_vac  {hdr}")
    for e, v in zip(w, vecs):
        g = e - w[0]
        sv = ev(S, v) / s0
        rv = [ev(Rs[k], v) / r0[k] for k in keys]
        nm = name(g)
        if 5.9 < g < 6.2 and sv < 0:
            nm = "MM'?"
        print(f"  {g:12.7f}  {nm:5s}  {sv:+7.3f}  " +
              "  ".join(f"{r:+{len('R' + str(k))}.3f}" for k, r in zip(keys, rv)))
        if nm and nm != "MM'?":
            summary.setdefault(nm, []).append((ns, g, sv, rv[0]))
        elif nm == "MM'?":
            mm = summary.setdefault("MM' lowest", [])
            if sum(x[0] == ns for x in mm) < 2:
                mm.append((ns, g, sv, rv[0]))
    print(flush=True)
    del s, H, S, Rs

print("Summary (S, R relative to the vacuum; R = first commuting variant):")
for nm in ("M", "M'", "M*+", "M*-", "MM' lowest"):
    for ns, g, sv, rv in summary.get(nm, []):
        print(f"  {nm:10s} N_s={ns:2d}  gap {g:.6f}  S {sv:+.0f}  R {rv:+.0f}")
print(f"\nruntime {time.time() - T0:.1f} s")
