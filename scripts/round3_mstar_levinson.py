"""Round-3 analysis of REVIEW_ROUND2 "Still open" item 13 (Levinson counting,
compositeness of M*_+, the M*_- partner, the flat levels near 6.87, and the
coupling of the one-meson level M'(0) to the elastic channel).

Exact diagonalization in the Gauss-law-resolved Q = 0 sector, N_s = 8..20,
production couplings.  Nothing existing is modified.  Outputs:
data/round3_mstar_levinson.json and data/round3_mstar_levinson.npz.

Conventions.  Energies are gaps above the vacuum.  S = T1 C is the
one-staggered-site shift with particle-hole conjugation (S^2 = T2^dagger);
(R, S) are eigenvalues relative to the vacuum.  x is the doubled-zone
(S) momentum of one meson with M at x = 0 and M'(0) at x = pi (the labelling
of round2_mstar.py; the S eigenvalue of the meson at x is -e^{ix}).  For two
mesons at (x, -x) the relative momentum per spatial site is p = 2x and the
finite-volume condition for a level of the (R, S) = (+, +) sector is

    p N_x / 2 + delta(p) = pi n .

G = p tan(delta) is analytic in p^2 at the bottom of the band; at the top
(p' = 2 pi - p) the corresponding function is G_top = p' tan(delta'),
delta' = -delta, analytic in p'^2.  Below the band p = i kappa and
G = kappa tanh(kappa N_x / 2); above it p' = i kappa' and
G_top = kappa' tanh(kappa' N_x / 2).

Stages
  levels   : P = 0 levels with (R, S) up to about 7.9, every volume.
  disp     : single-meson dispersion as a cosine series (N_s = 20), with the
             size of the terms at the imaginary momenta used below.
  levinson : delta for every in-band (+, +) level with the branch fixed by
             the level index; G and G_top; the level above the top of the
             band; counting in the (+, +), (-, -) and (+, -) channels.
  fv       : finite-volume decay rates of every volume-independent level
             against the binding momenta of the two-meson channel it sits in.
  pairs    : two-meson product states A^dag(x1) A^dag(x2)|0> (A^dag the
             one-bond operator that best creates the exact band state),
             Fourier transformed to the separation r of the two bonds;
             weights of every level, and their distribution in r.
  strings  : weights in the span of string bilinears of length 1, 3, 5 on the
             vacuum; Hellmann-Feynman content; the band of the 6.87 pair.
  toy      : check, on two hard-core bosons with the fitted dispersion, of
             the relation between the finite-volume coefficient and the
             normalization of the tail used in the compositeness estimate.

  extra    : state counting in every (R, S) sector against the free-boson
             and strong-coupling towers; one-meson levels as poles of
             two-meson channels (finite-volume rates, spatial decay of
             two-operator amplitudes against the vacuum correlator);
             finite-volume shifts and thresholds of the levels near 6.87;
             the lattice Levinson relation checked on the toy.

Runtime: about one minute on four threads.

  PYTHONPATH=. .venv/bin/python scripts/round3_mstar_levinson.py
"""
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np                                             # noqa: E402
import scipy.sparse as sp                                      # noqa: E402
import scipy.sparse.linalg as spla                             # noqa: E402
from scipy.optimize import brentq                              # noqa: E402
from scipy.sparse.csgraph import breadth_first_order           # noqa: E402

from htensor import Z2Lattice                                  # noqa: E402
from htensor.gaugefixed import PhysicalBasis                   # noqa: E402
from htensor.gf_engine import (GFHamiltonian, GFSpace,         # noqa: E402
                               _bloch_to_sector, _sector_hamiltonian)
from htensor.pauli import pauli_sum                            # noqa: E402

PROD = (0.7, 1.1, 1.3)
VOLS = (8, 10, 12, 14, 16, 18, 20)
NLEV = {8: 20, 10: 24, 12: 26, 14: 28, 16: 30, 18: 32, 20: 36}
PAIR_VOLS = (12, 14, 16, 18, 20)
T0 = time.time()
OUT = {}
NPZ = {}


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ context
class Ctx:
    """Q = 0 gauge-fixed sector of one ring with H, T2, the shift symmetry S
    and the reflection R as sparse matrices (as in scripts/round2_mstar.py)."""

    def __init__(self, ns, coup=PROD):
        self.ns, self.nx, self.coup = ns, ns // 2, coup
        self.lat = Z2Lattice(ns, pbc=True)
        self.sp = s = GFSpace(self.lat)
        self.H = GFHamiltonian(s, *coup)
        dim = self.dim = s.dim
        self.hopb, self.curb = [], []
        for b in range(ns):
            I, J, sh, sc = s.bond_pairs(b)
            Mh = sp.coo_matrix((0.5 * sh.astype(float), (I, J)), shape=(dim, dim))
            self.hopb.append((Mh + Mh.T).tocsr())          # hop_term(eta = 1)
            Mc = sp.coo_matrix((0.5j * sc.astype(float), (I, J)), shape=(dim, dim))
            self.curb.append((Mc + Mc.conj().T).tocsr())   # -bond_current(eta = 1)
        self.Hhop = sum(self.hopb).tocsr()
        self.Hmat = (sp.diags(self.H.diag) + coup[2] * self.Hhop).tocsr()
        t, phi = s.translation()
        self.T2 = sp.coo_matrix((phi.astype(float), (t, np.arange(dim))),
                                shape=(dim, dim)).tocsr()
        self.d_m0 = -0.5 * s.stag_z.astype(float)
        self.d_g2 = 0.5 * s.e_sum.astype(float)
        self.S = self._build_S()
        self.R = self._build_R()

    def _build_S(self):
        s, ns, dim = self.sp, self.ns, self.dim
        mask = (1 << ns) - 1
        zc = (~s.z) & mask
        z2 = ((zc << 1) | (zc >> (ns - 1))) & mask      # z'_n = 1 - z_{n-1}
        h2 = ((1 - s.es[ns - 1]) // 2).astype(np.int64)  # e'_n = e_{n-1}
        t = s.lut[(z2 << 1) | h2]
        assert np.all(t >= 0), "S left the sector"
        P = sp.coo_matrix((np.ones(dim), (t, np.arange(dim))), shape=(dim, dim)).tocsr()
        Hh = self.Hhop
        Hp = (P @ Hh @ P.T).tocsr()
        assert abs(abs(Hp) - abs(Hh)).max() < 1e-12, "S does not map hops to hops"
        order, pred = breadth_first_order(abs(Hh), 0, directed=False)
        assert len(order) == dim, "hop graph disconnected"
        o = order[1:]
        p = pred[o]
        ratio = np.asarray(Hh[o, p]).ravel() / np.asarray(Hp[o, p]).ravel()
        d = np.zeros(dim)
        d[order[0]] = 1.0
        for j, pj, r in zip(o, p, ratio):
            d[j] = d[pj] * r
        S = (sp.diags(d) @ P).tocsr()
        assert abs(S @ self.Hmat - self.Hmat @ S).max() < 1e-10
        assert abs(S @ S - self.T2.T).max() < 1e-12
        return S

    def _build_R(self):
        b = PhysicalBasis(self.lat)
        sel = np.flatnonzero(b.q == 0)
        assert np.array_equal(b.z[sel], self.sp.z) and np.array_equal(b.h[sel], self.sp.h)
        Td = self.T2.T.tocsr()
        for shift in (0, 1, 2):
            for stag in (False, True):
                R = b.reflection(shift, stag)[sel][:, sel].tocsr()
                if abs(R).sum(axis=1).min() < 0.5:
                    continue
                if abs(self.Hmat @ R - R @ self.Hmat).max() > 1e-9:
                    continue
                if abs(R @ self.T2 @ R.T - Td).max() > 1e-9:
                    continue
                return R
        raise ValueError("no reflection variant commutes with H")

    def sector(self, k, nlev, tol=1e-13, sigma=None):
        """Lowest nlev levels of the T2 = e^{ik} sector (or the nlev nearest
        to sigma): (energies, gf-basis vectors)."""
        Hk, _, idx = _sector_hamiltonian(self.sp, self.H, k)
        if Hk.shape[0] <= 2500:
            w, v = np.linalg.eigh(Hk.toarray())
            if sigma is not None:
                o = np.argsort(abs(w - sigma))[:nlev]
                o = o[np.argsort(w[o])]
                w, v = w[o], v[:, o]
            else:
                w, v = w[:nlev], v[:, :nlev]
        elif sigma is not None:
            w, v = spla.eigsh(Hk.tocsc(), k=nlev, sigma=sigma, which="LM", tol=tol)
            o = np.argsort(w)
            w, v = w[o], v[:, o]
        else:
            w, v = spla.eigsh(Hk, k=nlev, which="SA", tol=tol, ncv=max(3 * nlev, 60))
            o = np.argsort(w)
            w, v = w[o], v[:, o]
        return w, [_bloch_to_sector(self.sp, v[:, i], k, idx) for i in range(len(w))]

    def labels(self, w, vecs):
        v0 = vecs[0]
        r0 = np.vdot(v0, self.R @ v0).real
        s0 = np.vdot(v0, self.S @ v0).real
        return [(float(e - w[0]), float(np.vdot(v, self.R @ v).real / r0),
                 float(np.vdot(v, self.S @ v).real / s0)) for e, v in zip(w, vecs)]

    def hf(self, v, v0):
        """Hellmann-Feynman derivatives of the gap (dm0, dg2, deta)."""
        ev = lambda x, d: float(np.real(np.vdot(x, d * x)))     # noqa: E731
        hv = lambda x: float(np.real(np.vdot(x, self.Hhop @ x)))  # noqa: E731
        return (ev(v, self.d_m0) - ev(v0, self.d_m0),
                ev(v, self.d_g2) - ev(v0, self.d_g2), hv(v) - hv(v0))


def string_op(lat, n, length, kind):
    qa, qb = lat.site_qubit(n), lat.site_qubit(n + length)
    assert n + length <= lat.ns - 1                      # no seam crossing
    mid = {lat.site_qubit(m): "Z" for m in range(n + 1, n + length)}
    links = {lat.link_qubit(m): "Z" for m in range(n, n + length)}
    if kind == "hop":
        terms = [({qa: "X", qb: "X", **mid, **links}, 0.25),
                 ({qa: "Y", qb: "Y", **mid, **links}, 0.25)]
    else:
        terms = [({qa: "Y", qb: "X", **mid, **links}, 0.25),
                 ({qa: "X", qb: "Y", **mid, **links}, -0.25)]
    return pauli_sum(lat.n_qubits, terms)


def sel(lab, r, s, lo=-1.0, hi=99.0):
    return [i for i, (g, rr, ss) in enumerate(lab)
            if abs(rr - r) < 1e-3 and abs(ss - s) < 1e-3 and lo < g < hi]


def span_weight(basis_vectors, targets, cut=1e-8):
    """|projection|^2 of each target on the span of the (non-orthogonal)
    basis vectors; directions with singular value below cut * largest are
    dropped.  Returns (singular values, weights)."""
    A = np.array(basis_vectors).T
    Uu, sv, _ = np.linalg.svd(A, full_matrices=False)
    Q = Uu[:, sv > cut * sv[0]]
    return sv, [float(np.linalg.norm(Q.conj().T @ t) ** 2) for t in targets]


# ============================================================ per-volume ED
def pair_states(c, v0, U, band_coef, Mtot):
    """Raw two-meson product states at total S-momentum label Mtot:
    out[m] = P_X O_{m}(b0) A^dag(Mtot - m)|0>,  m = 0..ns-1, where
    A^dag(m)|0> = sum_d e^{-2 pi i m d/ns} U^d O_m |0> and O_m is the one-bond
    combination that best creates the exact band state of S-phase label m."""
    ns = c.ns
    ops = [c.hopb[2], c.curb[2]]
    UdO = [[O @ v0] for O in ops]
    for b in range(2):
        for _ in range(1, ns):
            UdO[b].append(U @ UdO[b][-1])
    out = []
    for m1 in range(ns):
        m2 = (Mtot - m1) % ns
        acc = np.zeros(c.dim, complex)
        for d_ in range(ns):
            inner = band_coef[m2][0] * UdO[0][d_] + band_coef[m2][1] * UdO[1][d_]
            acc += np.exp(-2j * np.pi * m2 * d_ / ns) * (
                band_coef[m1][0] * (ops[0] @ inner) + band_coef[m1][1] * (ops[1] @ inner))
        # project on total S-phase label Mtot
        tot, cur = np.zeros(c.dim, complex), acc
        for n in range(ns):
            tot += np.exp(-2j * np.pi * Mtot * n / ns) * cur
            cur = U @ cur
        out.append(tot / ns)
    return out


def analyse_volume(ns):
    c = Ctx(ns)
    nx = ns // 2
    w0, vecs = c.sector(0.0, NLEV[ns])
    lab = c.labels(w0, vecs)
    v0 = vecs[0]
    # exactly degenerate levels of different (R, S) come back mixed (label 0);
    # that happens only above 7.9, outside every window used below
    q = lambda x: int(round(x)) if abs(abs(x) - 1) < 1e-6 else 0   # noqa: E731
    res = dict(P0_levels=[dict(gap=g, R=q(r), S=q(s)) for g, r, s in lab])
    assert all(q(r) and q(s) for g, r, s in lab if g < 7.9)
    # bands: lowest levels of every T2 sector
    lev = {0: w0 - w0[0]}
    kvec = {}
    for j in range(1, nx // 2 + 1):
        wk, vk = c.sector(2 * np.pi * j / nx, 6)
        lev[j] = wk - w0[0]
        kvec[j] = vk
    res["bands"] = {str(j): v.tolist() for j, v in lev.items()}
    # Hellmann-Feynman content of every P = 0 level
    res["content"] = []
    for (g, r, s), v in zip(lab[1:], vecs[1:]):
        dm, dg, dh = c.hf(v, v0)
        res["content"].append(dict(gap=g, R=q(r), S=q(s),
                                   dE_dm0=dm, dE_dg2=dg, dE_deta=dh))
    if ns not in PAIR_VOLS:
        return res, lev
    s0 = np.vdot(v0, c.S @ v0).real
    r0 = np.vdot(v0, c.R @ v0).real
    U = c.S / s0
    Rr = c.R / r0

    # ---------------------------------------------------- single-meson ops
    band = {}
    for j in range(-((nx - 1) // 2), nx // 2 + 1):
        if j == 0:
            vk = [vecs[1], vecs[2]]
        elif j > 0 and j in kvec:
            vk = kvec[j][:2]
        else:
            _, vk = c.sector(2 * np.pi * j / nx, 2)
        V = np.array(vk[:2]).T
        V, _ = np.linalg.qr(V)
        evU, X = np.linalg.eig(V.conj().T @ (U @ V))
        for m in range(2):
            vec = V @ X[:, m]
            band[int(round(np.angle(evU[m]) * ns / (2 * np.pi))) % ns] = vec / np.linalg.norm(vec)
    assert len(band) == ns

    def projU(v, m):
        acc, cur = np.zeros(c.dim, complex), v.astype(complex)
        for n in range(ns):
            acc += np.exp(-2j * np.pi * m * n / ns) * cur
            cur = U @ cur
        return acc / ns

    ops = [c.hopb[2], c.curb[2]]
    coef, fid = {}, {}
    for m, vec in band.items():
        Xs = [projU(O @ v0, m) for O in ops]
        if m == 0:
            Xs = [x - v0 * np.vdot(v0, x) for x in Xs]
        A = np.array(Xs).T
        cc, *_ = np.linalg.lstsq(A, vec, rcond=None)
        made = A @ cc
        fid[m] = float(abs(np.vdot(vec, made)) ** 2 / np.linalg.norm(made) ** 2)
        cc = cc / np.linalg.norm(made)
        # smooth gauge: the larger of the two coefficients is real and positive
        coef[m] = cc
    big = int(np.argmax(np.mean([abs(coef[m]) for m in coef], axis=0)))
    for m in coef:
        coef[m] = coef[m] * np.exp(-1j * np.angle(coef[m][big]))
    res["single_meson_operator"] = dict(
        fidelity_min=min(fid.values()), fidelity_max=max(fid.values()),
        coef_abs=[[float(abs(coef[m][0])), float(abs(coef[m][1]))] for m in range(ns)],
        coef_phase_of_other=[float(np.angle(coef[m][1 - big])) for m in range(ns)])

    # ------------------------------------------------- X = 0 channel (S = +1)
    pres = {}
    raw = pair_states(c, v0, U, coef, 0)
    # separation basis: |r> = (1/ns) sum_m e^{2 pi i m r/ns} |m, -m>, symmetrized r <-> -r
    F = np.exp(2j * np.pi * np.outer(np.arange(ns), np.arange(ns)) / ns) / ns
    pos = [sum(F[r, m] * raw[m] for m in range(ns)) for r in range(ns)]
    sep = [pos[0]] + [pos[r] + pos[ns - r] for r in range(1, nx)] + [pos[nx]]
    ipp = sel(lab, 1, 1)
    v_Mp = vecs[ipp[1]]                      # M'(0): the first (+,+) level above the vacuum
    assert abs(lab[ipp[1]][0] - 3.2852) < 1e-3
    rawnorm = [float(np.linalg.norm(x)) for x in sep]
    odd = [float(np.linalg.norm(x - Rr @ x) / (2 * np.linalg.norm(x))) for x in sep]
    # raw content of the product space: vacuum and M'(0)
    _, w_raw = span_weight(sep, [v0, v_Mp])
    ov_vac = [float(abs(np.vdot(x, v0)) ** 2 / np.vdot(x, x).real) for x in sep]
    ov_Mp = [float(abs(np.vdot(x, v_Mp)) ** 2 / np.vdot(x, x).real) for x in sep]
    # connected states: vacuum and M'(0) removed, normalized
    con = []
    for x in sep:
        y = x - v0 * np.vdot(v0, x)
        y = y - v_Mp * np.vdot(v_Mp, y)
        con.append(y)
    con_norm = [float(np.linalg.norm(y)) for y in con]
    conn = [y / np.linalg.norm(y) for y in con]
    gram = np.array([[np.vdot(a, b) for b in conn] for a in conn])
    sv, _ = span_weight(conn, [])
    levels = []
    targets = [(i, lab[i][0]) for i in ipp[2:] if lab[i][0] < 7.3]
    for i, g in targets:
        v = vecs[i]
        ov = [float(abs(np.vdot(y, v)) ** 2) for y in conn]          # r = 0..nx
        amp = [complex(np.vdot(y, v)) for y in conn]
        # weight in the span of separations >= r, r = 1..nx (r = 0 dropped)
        cum = [span_weight(conn[r:], [v], cut=1e-6)[1][0] for r in range(1, nx + 1)]
        w_all = span_weight(conn, [v], cut=1e-2)[1][0]
        w_full = span_weight(conn, [v], cut=1e-10)[1][0]
        levels.append(dict(gap=g, weight_sv_cut=w_all, weight_all_directions=w_full,
                           overlap_with_separation=ov,
                           amp_sign=[float(np.sign((a * np.conj(amp[1]) / abs(amp[1])).real))
                                     for a in amp],
                           weight_separation_at_least=cum))
    # M'(0) against the raw separation states (vacuum removed only)
    con_v = [x - v0 * np.vdot(v0, x) for x in sep]
    mp_ov = [float(abs(np.vdot(y, v_Mp)) ** 2 / np.vdot(y, y).real) for y in con_v]
    pres["X0"] = dict(
        separations=list(range(nx + 1)), raw_norms=rawnorm, R_odd_fraction=odd,
        vacuum_fraction_of_each_separation_state=ov_vac,
        Mprime_fraction_of_each_separation_state=ov_Mp,
        Mprime_fraction_vacuum_removed=mp_ov,
        weight_of_vacuum_in_raw_span=w_raw[0], weight_of_Mprime_in_raw_span=w_raw[1],
        connected_norms=con_norm, singular_values=sv.tolist(),
        gram_abs_offdiag_max_r_ge_2=float(np.abs(
            gram[2:, 2:] - np.diag(np.diag(gram[2:, 2:]))).max()),
        gram_abs=np.abs(gram).tolist(), levels=levels)
    log(f"  N_s={ns} X=0: fid {min(fid.values()):.5f}..{max(fid.values()):.6f}; "
        f"sv {np.round(sv, 4)}; raw-span weight of vacuum {w_raw[0]:.4f}, M'(0) {w_raw[1]:.4f}")
    for L in levels:
        log(f"     {L['gap']:.4f}: w {L['weight_sv_cut']:.4f}; |<r|.>|^2 "
            f"{np.round(L['overlap_with_separation'], 4)}; >=r {np.round(L['weight_separation_at_least'], 4)}")
    log(f"     M'(0) fraction of |r> (vacuum removed): {np.array2string(np.array(mp_ov), precision=3)}")

    # ---------------- connected two-operator amplitudes <level|O_a(0) O_b(r)|0>
    # with the vacuum expectation value removed from each one-bond operator.
    # At large r the decay rate is the distance of the nearest singularity of
    # the one-meson form factor <level|O(-x)|M(x)>: the two-meson pole at
    # 2E(x) = E_level if the level couples to two mesons.
    if ns in (16, 20):
        tgt = {"vacuum": v0, "Mprime_k0": v_Mp, "Mstar_plus": vecs[ipp[2]],
               "level_6p8788": vecs[[i for i in ipp if abs(lab[i][0] - 6.8788) < 2e-3][0]]}
        Ot = []
        for O in ops:
            vev = np.vdot(v0, O @ v0)
            Ot.append((O, vev))
        wr = []
        for O, vev in Ot:
            x = O @ v0 - vev * v0
            row = [x]
            for _ in range(1, ns):
                row.append(U @ row[-1])
            wr.append(row)
        cc = {}
        for nm, v in tgt.items():
            left = [O.conj().T @ v - np.conj(vev) * v for O, vev in Ot]
            cc[nm] = {f"{'hc'[a]}{'hc'[b]}": [float(abs(np.vdot(left[a], wr[b][r])))
                                              for r in range(ns)]
                      for a in range(2) for b in range(2)}
        pres["connected_amplitudes"] = dict(
            note="|<level|(O_a - <O_a>)(b0) U^r (O_b - <O_b>)(b0) U^-r|0>|, a, b in "
                 "{h: hop, c: current}, r = 0..ns-1 staggered sites",
            vev_hop=float(np.real(Ot[0][1])), vev_cur=float(abs(Ot[1][1])), amplitudes=cc)
        for nm in cc:
            for key, vals in cc[nm].items():
                v_ = np.array(vals[1:ns // 2 + 1])
                with np.errstate(divide="ignore", invalid="ignore"):
                    rate = np.log(v_[:-1] / v_[1:])
                log(f"     C[{nm}][{key}](r=1..): {np.array2string(v_, precision=3)}; "
                    f"rates {np.round(rate, 3)}")

    # ------------------------------------------------ X = pi channel (S = -1)
    raw = pair_states(c, v0, U, coef, ns // 2)
    pos = [sum(F[r, m] * raw[m] for m in range(ns)) for r in range(ns)]
    imm = sel(lab, -1, -1)
    v_M = vecs[imm[0]]
    assert abs(lab[imm[0]][0] - 2.7452) < 1e-3
    chan = {}
    for rsign, key in ((-1, "R-"), (1, "R+")):
        st = []
        for x in pos:
            y = 0.5 * (x + rsign * (Rr @ x))
            if rsign == -1:
                y = y - v_M * np.vdot(v_M, y)
            st.append(y)
        nrm = [float(np.linalg.norm(y)) for y in st]
        keep = [y / n for y, n in zip(st, nrm) if n > 1e-9 * max(nrm)]
        sv = span_weight(keep, [])[0]
        rows = []
        for i in sel(lab, rsign, -1, 2.8, 7.3):
            rows.append(dict(gap=lab[i][0],
                             weight_sv_cut_0p05=span_weight(keep, [vecs[i]], cut=5e-2)[1][0],
                             weight_sv_cut=span_weight(keep, [vecs[i]], cut=1e-2)[1][0],
                             weight_all_directions=span_weight(keep, [vecs[i]], cut=1e-10)[1][0]))
        raw_M = span_weight([0.5 * (x + rsign * (Rr @ x)) for x in pos], [v_M])[1][0]
        chan[key] = dict(norms_by_displacement=nrm, singular_values=sv.tolist(),
                         weight_of_M_in_raw_span=raw_M, levels=rows)
        log(f"  N_s={ns} X=pi {key}: sv {np.round(sv / sv[0], 4)}; M in raw span {raw_M:.4f}; "
            + ", ".join(f"{r_['gap']:.4f}: {r_['weight_sv_cut']:.4f} ({r_['weight_sv_cut_0p05']:.4f})"
                        for r_ in rows))
    pres["Xpi"] = chan
    res["pairs"] = pres

    # ------------------------------------------------------- string spans
    if ns in (12, 16):
        b0 = 2

        def proj(v, sS, sR):
            acc, cur = np.zeros(c.dim, complex), v.astype(complex)
            for _ in range(ns):
                acc += cur
                cur = sS * (U @ cur)
            acc /= ns
            return 0.5 * (acc + sR * (Rr @ acc))

        strs = {L: [c.sp.apply(string_op(c.lat, b0, L, k), v0) for k in ("hop", "cur")]
                for L in (1, 3, 5)}
        spans = {}
        for (sR, sS), drop in (((1, 1), (v0,)), ((-1, -1), ())):
            key = f"R{sR:+d}_S{sS:+d}"
            idxs = [i for i in sel(lab, sR, sS) if 1e-6 < lab[i][0] < 7.3]
            rows = {lab[i][0]: {} for i in idxs}
            for nm, Ls in (("1", (1,)), ("3", (3,)), ("5", (5,)), ("1+3", (1, 3)),
                           ("1+3+5", (1, 3, 5))):
                st = []
                for L in Ls:
                    for v in strs[L]:
                        u = proj(v, sS, sR)
                        for d_ in drop:
                            u = u - d_ * np.vdot(d_, u)
                        st.append(u)
                _, wt = span_weight(st, [vecs[i] for i in idxs])
                for i, x in zip(idxs, wt):
                    rows[lab[i][0]][nm] = x
            spans[key] = [dict(gap=g, **d_) for g, d_ in rows.items()]
            log(f"  N_s={ns} string spans {key}: " + "; ".join(
                f"{d_['gap']:.4f}: 1:{d_['1']:.3f} 1+3:{d_['1+3']:.3f} 1+3+5:{d_['1+3+5']:.3f}"
                for d_ in spans[key]))
        res["string_spans"] = spans
    # ------------------------------------- band of the levels near 6.87
    if ns in (12, 16):
        E0 = w0[0]
        bandmm = {}
        for j in range(0, nx // 2 + 1):
            wk, _ = c.sector(2 * np.pi * j / nx, 10, sigma=E0 + 6.875)
            g = wk - E0
            bandmm[str(j)] = [float(x) for x in g if 6.60 < x < 7.60]
        res["levels_6p6_to_7p6_by_T2_momentum"] = bandmm
        log(f"  N_s={ns} levels in (6.6, 7.6) by T2 momentum index: {bandmm}")
    return res, lev


levels_all, per_vol = {}, {}
for ns in VOLS:
    log(f"N_s = {ns}")
    per_vol[ns], levels_all[ns] = analyse_volume(ns)
OUT["volumes"] = {str(ns): per_vol[ns] for ns in VOLS}
P0 = {ns: [(d["gap"], d["R"], d["S"]) for d in per_vol[ns]["P0_levels"]] for ns in VOLS}

# ==================================================================== disp
log("disp: single-meson dispersion as a cosine series")


def fine_band(ns):
    nx, L = ns // 2, levels_all[ns]
    Em = np.zeros(nx + 1)
    for j in range(nx + 1):
        jj = j if 2 * j <= nx else nx - j
        first = 2 * j <= nx
        off = 1 if jj == 0 else 0
        Em[j] = L[jj][off + (0 if first else 1)]
    return np.pi * np.arange(nx + 1) / nx, Em


def cos_series(x, E):
    n = np.arange(len(x))
    return np.linalg.solve(np.cos(np.outer(x, n)), E)


x20, Em20 = fine_band(20)
a_m = cos_series(x20, Em20)
nn = np.arange(len(a_m))
series = {ns: cos_series(*fine_band(ns)) for ns in (14, 16, 18, 20)}
Efine = lambda q: float(a_m @ np.cos(nn * q))                  # noqa: E731
M, Mp = Efine(0.0), Efine(np.pi)
E_BOT, E_TOP = 2 * M, 2 * Mp


def pair_E(z, a=None):
    """2 E(x) at x = z, z complex allowed."""
    a = a_m if a is None else a
    return 2 * np.sum(a * np.cos(np.arange(len(a)) * z))


def kappa_below(E, a=None):
    """Binding momentum per spatial site: 2 E(i kappa/2) = E."""
    return 2 * brentq(lambda y: pair_E(1j * y, a).real - E, 1e-9, 2.2)


def kappa_above(E, a=None):
    """Above the top of the band: 2 E(pi + i kappa'/2) = E (if it exists)."""
    f = lambda y: pair_E(np.pi + 1j * y, a).real - E           # noqa: E731
    ys = np.linspace(1e-9, 1.6, 400)
    fv_ = np.array([f(y) for y in ys])
    i = np.flatnonzero(fv_[:-1] * fv_[1:] < 0)
    return 2 * brentq(f, ys[i[0]], ys[i[0] + 1]) if len(i) else float("nan")


ys = np.linspace(0, 1.6, 801)
top_curve = np.array([pair_E(np.pi + 1j * y).real for y in ys])
OUT["dispersion"] = dict(
    cos_coeffs_Ns20=a_m.tolist(), M=M, Mprime_k0=Mp, band_bottom_2M=E_BOT, band_top_2Mprime=E_TOP,
    coefficient_ratios=[float(abs(a_m[i] / a_m[i + 1])) for i in range(1, len(a_m) - 1)],
    max_of_2E_at_pi_plus_i_y=dict(value=float(top_curve.max()),
                                  kappa_prime=float(2 * ys[np.argmax(top_curve)])),
    note="2E(pi + i y) rises from the top of the band to a maximum and falls; "
         "levels above that maximum have no real kappa' in this channel")
log(f"  M {M:.9f}, M'(0) {Mp:.9f}, band {E_BOT:.6f}..{E_TOP:.6f}; "
    f"max of 2E(pi+iy) = {top_curve.max():.4f} at kappa' = {2 * ys[np.argmax(top_curve)]:.3f}")

# ================================================================ levinson
log("levinson: phase for every in-band (+,+) level, branch fixed by level index")
pts, top_pts, count = [], [], {}
for ns in VOLS:
    Lx = ns // 2
    pp = [g for g, r, s in P0[ns] if r == 1 and s == 1 and 4.0 < g < 7.3]
    inband = [g for g in pp if E_BOT < g < E_TOP]
    below = [g for g in pp if g < E_BOT]
    above = [g for g in pp if g > E_TOP]
    count[str(ns)] = dict(
        Nx=Lx, free_tower=Lx + 1, in_band=len(inband), below_band=[3.2852504910549] + below,
        above_band=above,
        note="below_band includes M'(0); (+,+) levels above the vacuum and below 7.3")
    for j, g in enumerate(inband, start=1):
        x = brentq(lambda z: pair_E(z).real - g, 1e-9, np.pi - 1e-9)
        p = 2 * x
        delta = np.pi * j - p * Lx / 2
        pprime = 2 * np.pi - p
        pts.append((ns, j, g, p, delta, -p * np.tan(p * Lx / 2),
                    -pprime * np.tan(pprime * Lx / 2)))
    for g in above:
        if g < 6.7:
            kp = kappa_above(g)
            top_pts.append((ns, g, kp, kp * np.tanh(kp * Lx / 2)))
pts = np.array(sorted(pts, key=lambda t: t[3]))
top_pts = np.array(top_pts)
NPZ["elastic_full_band"] = pts
NPZ["above_band"] = top_pts
log("  N_s  j   E        p       delta/pi    G=p tan(delta)   G_top")
for r_ in pts:
    log(f"  {int(r_[0]):3d} {int(r_[1]):2d} {r_[2]:.6f} {r_[3]:.4f} {r_[4] / np.pi:+.4f} "
        f"{r_[5]:+10.4f} {r_[6]:+10.4f}")
# smoothness of delta(p) across volumes: residual about a polynomial in p
lev = {}
for deg in (6, 8, 10):
    cf = np.polyfit(pts[:, 3], pts[:, 4], deg)
    lev[f"rms_about_degree_{deg}_polynomial_in_p"] = float(
        np.sqrt(np.mean((pts[:, 4] - np.polyval(cf, pts[:, 3])) ** 2)))
# threshold: G -> 1/a; delta(0) with a free intercept
low = pts[pts[:, 3] < 1.2]
cf = np.polyfit(low[:, 3], low[:, 4], 3)
lev["delta_at_bottom_free_intercept_over_pi"] = float(np.polyval(cf, 0.0) / np.pi)
# top of the band
# N_s = 8 and 10 are left out: corrections exponentially small in N_x are
# 7e-3 and 8e-4 there (the shift of M*_+), as large as the distance of the
# level from the top of the band
ns_top = np.concatenate([pts[:, 0], top_pts[:, 0]])
s_top = np.concatenate([(2 * np.pi - pts[:, 3]) ** 2, -top_pts[:, 2] ** 2])
G_top = np.concatenate([pts[:, 6], top_pts[:, 3]])
top_fits = []
for deg, smax, nsmin in ((1, 0.0, 12), (1, 0.0, 14), (1, 0.0, 16), (2, 0.6, 12), (2, 0.8, 12),
                         (2, 0.8, 14), (3, 0.8, 12), (3, 1.2, 12)):
    m_ = (s_top < smax) & (ns_top >= nsmin)
    cft = np.polyfit(s_top[m_], G_top[m_], deg)
    rms = float(np.sqrt(np.mean((G_top[m_] - np.polyval(cft, s_top[m_])) ** 2)))
    h = lambda k: np.polyval(cft, -k * k) - k                  # noqa: E731
    kk = np.linspace(1e-6, 1.0, 4001)
    hv = h(kk)
    roots = [float(brentq(h, kk[i], kk[i + 1])) for i in range(len(kk) - 1)
             if hv[i] * hv[i + 1] < 0]
    Eb = [float(pair_E(np.pi + 0.5j * k).real) for k in roots]
    top_fits.append(dict(degree=deg, s_max=smax, Ns_min=nsmin, n_points=int(m_.sum()), rms=rms,
                         G_top_at_0=float(np.polyval(cft, 0.0)),
                         slope_at_0=float(np.polyval(np.polyder(cft), 0.0)),
                         kappa_prime_inf=roots, E_inf=Eb,
                         E_inf_minus_top=[e - E_TOP for e in Eb]))
    log(f"  top fit deg {deg}, s' < {smax}, N_s >= {nsmin} ({int(m_.sum())} pts): rms {rms:.1e}, "
        f"G_top(0) = {np.polyval(cft, 0.0):.5f}, kappa'_inf = {np.round(roots, 5)}, "
        f"E_inf - top = {np.round([e - E_TOP for e in Eb], 6)}")
lev["top_fits"] = top_fits
lev["above_band_points"] = [dict(Ns=int(a), E=float(b), E_minus_top=float(b - E_TOP),
                                 kappa_prime=float(c_), G_top=float(d_),
                                 kappa_prime_times_Nx_over_2=float(c_ * a / 4))
                            for a, b, c_, d_ in top_pts]
lev["delta_over_pi_highest_in_band_level"] = {
    str(ns): float(pts[pts[:, 0] == ns][-1, 4] / np.pi) for ns in VOLS}
lev["delta_over_pi_lowest_in_band_level"] = {
    str(ns): float(pts[pts[:, 0] == ns][0, 4] / np.pi) for ns in VOLS}
lev["counting_plus_plus"] = count
lev["points"] = [dict(Ns=int(a), j=int(b), E=float(c_), p=float(d_), delta=float(e_),
                      G=float(f_), G_top=float(g_)) for a, b, c_, d_, e_, f_, g_ in pts]
# zero and -pi/2, -pi crossings of delta from a global interpolation
cf = np.polyfit(pts[:, 3], pts[:, 4], 8)
pg = np.linspace(pts[0, 3], pts[-1, 3], 20001)
dg = np.polyval(cf, pg)
cross = {}
for nm, val in (("0", 0.0), ("-pi/2", -np.pi / 2), ("-pi", -np.pi)):
    i = np.flatnonzero((dg[:-1] - val) * (dg[1:] - val) < 0)
    cross[nm] = [dict(p=float(pg[k]), E=float(pair_E(pg[k] / 2).real)) for k in i]
lev["crossings_degree8_interpolation"] = cross
lev["monotone_decreasing"] = bool(np.all(np.diff(dg) < 0))
# X = pi channels: counting
EpiB, EpiT = M + Mp, 2 * Efine(np.pi / 2)
cpi = {}
for ns in VOLS:
    row = {}
    for key, (r, s) in (("R-", (-1, -1)), ("R+", (1, -1))):
        g = [x for x, rr, ss in P0[ns] if rr == r and ss == s and x < 7.3]
        row[key] = dict(in_band=[x for x in g if EpiB - 1e-9 < x < EpiT + 1e-9],
                        below=[x for x in g if x < EpiB - 1e-9],
                        above=[x for x in g if x > EpiT + 1e-9])
    cpi[str(ns)] = row
lev["counting_X_pi"] = dict(band_bottom_M_plus_Mprime=EpiB, band_top_2E_half_zone=EpiT, volumes=cpi)
OUT["levinson"] = lev
for ns in VOLS:
    c_ = count[str(ns)]
    log(f"  N_x={ns // 2}: (+,+) in band {c_['in_band']} (free tower {ns // 2 + 1}), below "
        f"{np.round(c_['below_band'], 4)}, above {np.round(c_['above_band'], 4)};  X=pi R-: "
        f"{len(cpi[str(ns)]['R-']['in_band'])} in band, out {np.round(cpi[str(ns)]['R-']['below'] + cpi[str(ns)]['R-']['above'], 4)}; "
        f"R+: {len(cpi[str(ns)]['R+']['in_band'])} in band, out {np.round(cpi[str(ns)]['R+']['below'] + cpi[str(ns)]['R+']['above'], 4)}")
log(f"  delta/pi lowest level: {lev['delta_over_pi_lowest_in_band_level']}")
log(f"  delta/pi highest level: {lev['delta_over_pi_highest_in_band_level']}")
log(f"  crossings: {cross}; monotone {lev['monotone_decreasing']}; free intercept "
    f"{lev['delta_at_bottom_free_intercept_over_pi']:.4f} pi")

# ====================================================================== fv
log("fv: decay rates of the volume-independent levels")


def track(r, s, lo, hi):
    out = []
    for ns in VOLS:
        g = [x for x, rr, ss in P0[ns] if rr == r and ss == s and lo < x < hi]
        out.append(g[0] if len(g) == 1 else np.nan)
    return np.array(out)


def kappa_Xpi(E, a=None):
    """X = pi channel below its band: E(i y) + E(pi - i y) = E, kappa = 2 y."""
    a = a_m if a is None else a
    n = np.arange(len(a))
    f = lambda y: float(np.sum(a * np.cosh(n * y) * (1 + (-1.0) ** n))) - E   # noqa: E731
    return 2 * brentq(f, 1e-9, 2.2)


def kappa_Xpi_above(E, a=None):
    """X = pi channel above its band (top at x1 = x2 = pi/2):
    2 E(pi/2 + i y) = E, kappa' = 2 y."""
    a = a_m if a is None else a
    f = lambda y: pair_E(np.pi / 2 + 1j * y, a).real - E        # noqa: E731
    ys_ = np.linspace(1e-9, 2.0, 400)
    fv_ = np.array([f(y) for y in ys_])
    i = np.flatnonzero(fv_[:-1] * fv_[1:] < 0)
    return 2 * brentq(f, ys_[i[0]], ys_[i[0] + 1]) if len(i) else float("nan")


fv = {}
Nx = np.array([ns // 2 for ns in VOLS])
for name, (r, s, lo, hi), kfun in (
        ("M", (-1, -1, 2.7, 2.8), None),
        ("Mprime_k0", (1, 1, 3.2, 3.3), kappa_below),
        ("Mstar_plus", (1, 1, 4.9, 5.1), kappa_below),
        ("Mstar_minus", (-1, -1, 4.9, 5.1), kappa_Xpi),
        ("level_6p377", (-1, -1, 6.3, 6.45), kappa_Xpi_above),
        ("level_6p8788", (1, 1, 6.75, 6.95), kappa_above),
        ("level_6p8718", (-1, -1, 6.75, 6.95), kappa_Xpi_above)):
    E = track(r, s, lo, hi)
    d = np.diff(E)
    with np.errstate(divide="ignore", invalid="ignore"):
        keff = np.log(np.abs(d[:-1] / d[1:]))
    row = dict(Nx=Nx.tolist(), E=E.tolist(), successive_differences=d.tolist(),
               decay_rate_per_Nx=keff.tolist())
    if kfun is not None:
        try:
            row["kappa_from_dispersion"] = float(kfun(E[-1]))
            row["kappa_from_dispersion_other_series"] = {
                str(n_): float(kfun(E[-1], series[n_])) for n_ in (14, 16, 18)}
        except (ValueError, IndexError):
            row["kappa_from_dispersion"] = float("nan")
    fv[name] = row
    log(f"  {name}: E {np.round(E, 7)}; rates {np.round(keff, 3)}; kappa(dispersion) "
        f"{row.get('kappa_from_dispersion', 'n/a')} {row.get('kappa_from_dispersion_other_series', '')}")
# convergence of the cosine series at the M'(0) binding momentum
kMp = fv["Mprime_k0"]["kappa_from_dispersion"]
terms = (2 * a_m * np.cosh(nn * kMp / 2)).tolist()
fv["Mprime_k0"]["series_terms_at_kappa"] = terms
fv["Mprime_k0"]["binding_below_2M"] = float(E_BOT - Mp)
# amplitude: Delta E = -C exp(-kappa N_x); |psi_tail|^2 = A2 exp(-kappa r), r in staggered sites
for name in ("Mprime_k0", "Mstar_plus"):
    row = fv[name]
    kap = row["kappa_from_dispersion"]
    E = np.array(row["E"])
    d = np.diff(E)
    Einf = E[-1] + d[-1] / (np.exp(kap) - 1.0)
    C = -(E - Einf) * np.exp(kap * Nx)
    eps = 1e-5
    dEdkq = (pair_E(1j * (kap / 2 + eps)).real - pair_E(1j * (kap / 2 - eps)).real) / (2 * eps)
    use = C[2:5] if name == "Mstar_plus" else C[1:4]
    A2 = float(np.mean(use) / abs(dEdkq))
    row.update(E_inf=float(Einf), coefficient_C=C.tolist(), dE_dkappa_staggered=float(dEdkq),
               tail_norm_A2=A2,
               zero_range_A2=float(kap), ratio_to_zero_range=float(A2 / kap),
               tail_weight_at_separation=[float(A2 * np.exp(-kap * r)) for r in range(1, 9)],
               tail_weight_at_least=[float(A2 * np.exp(-kap * r) / (1 - np.exp(-kap)))
                                     for r in range(1, 9)],
               note="separation r in staggered sites; psi(r)^2 -> A2 exp(-kappa r), "
                    "kappa per spatial site = 2 x (rate per staggered site); zero-range "
                    "(continuum, half line) value A2 = kappa")
    log(f"  {name}: E_inf {Einf:.9f}, C {np.round(C, 3)}, dE/dkappa_q {dEdkq:.4f}, A2 {A2:.3f} "
        f"(zero range {kap:.3f}, ratio {A2 / kap:.2f}); tail weight at r: "
        f"{np.round(row['tail_weight_at_separation'][:5], 5)}; at least r: "
        f"{np.round(row['tail_weight_at_least'][:5], 5)}")
OUT["fv"] = fv

# ============================================================ compositeness
log("compositeness: Weinberg-type numbers in one dimension")
kap = fv["Mstar_plus"]["kappa_from_dispersion"]
ratio = fv["Mstar_plus"]["ratio_to_zero_range"]
el = pts[pts[:, 3] < 2.0]
cf3 = np.polyfit(el[:, 3] ** 2, el[:, 5], 3)
g0, g1 = float(np.polyval(cf3, 0.0)), float(np.polyval(np.polyder(cf3), 0.0))
a_sc = 1.0 / g0
comp = dict(
    kappa=kap, a=a_sc, G_slope_at_threshold=g1, effective_range_2g1=2 * g1,
    G_slope_at_pole_from_fv=float(-(1 - 1 / ratio) / (2 * kap)),
    one_minus_Z_from_residue=ratio, Z_from_residue=1 - ratio,
    a_kappa=a_sc * kap,
    Z_from_a_kappa=float((2 - 2 * a_sc * kap) / (2 - a_sc * kap)),
    Z_from_threshold_range=float(2 * kap * g1 / (1 + 2 * kap * g1)),
    range_bound_staggered_sites=float(
        np.log(fv["Mstar_plus"]["tail_norm_A2"] / (1 - np.exp(-kap))) / kap),
    note="zero-range model with elementary fraction Z in the even channel of one "
         "dimension: G(s) = g0 + g1 s, 1 - Z = 1/(1 + 2 kappa g1), "
         "a kappa = 2(1 - Z)/(2 - Z); Z in [0, 1] needs g1 >= 0 and a kappa <= 1")
OUT["compositeness"] = comp
log(f"  {comp}")

# ===================================================================== toy
log("toy: tail normalization against the finite-volume coefficient")


def toy_levels(N, t1, t2, V1, V2):
    """Two hard-core bosons on a ring of N sites, single-particle dispersion
    t1 cos q + t2 cos 2q (pair energy 2 t1 cos q + 2 t2 cos 2q at X = 0),
    potential V1 (V2) at separation 1 (2); X = 0 sector in the orthonormal
    separation basis r = 1..N/2.  Either particle hops, with amplitude t/2
    in each direction."""
    nr = N // 2
    idx = {}
    basis = []
    for r in range(1, nr + 1):
        idx[r] = len(basis)
        basis.append(r)
    H = np.zeros((nr, nr))
    norm = lambda r: np.sqrt(N if r != nr else N / 2)          # noqa: E731

    def canon(r):
        r %= N
        return min(r, N - r)
    for r in basis:
        for step, t in ((1, t1), (2, t2)):
            for dr in (step, -step):
                r2 = canon(r + dr)
                if r2 == 0:
                    continue
                H[idx[r2], idx[r]] += t * norm(r) / norm(r2)
        H[idx[r], idx[r]] += V1 * (r == 1) + V2 * (r == 2)
    assert abs(H - H.T).max() < 1e-12
    w, v = np.linalg.eigh(H)
    return w, v


t1, t2 = float(a_m[1]), float(a_m[2])
toy = []
for V1, V2 in ((-0.80, 0.0), (-0.45, -0.55), (-1.20, 0.30), (0.0, -0.90)):
    w_inf, v_inf = toy_levels(120, t1, t2, V1, V2)
    Eb = w_inf[0]
    f = lambda y: 2 * (t1 * np.cosh(y) + t2 * np.cosh(2 * y)) - Eb   # noqa: E731
    kq = brentq(f, 1e-6, 4.0)                      # per site of the toy ring
    psi = v_inf[:, 0]
    A2 = float(np.mean([psi[r - 1] ** 2 * np.exp(2 * kq * r) for r in (5, 6, 7)]))
    dEdk = 2 * (t1 * np.sinh(kq) + 2 * t2 * np.sinh(2 * kq))
    rows = []
    for N in (12, 16, 20, 24):
        wN, _ = toy_levels(N, t1, t2, V1, V2)
        rows.append(dict(N=N, dE=float(wN[0] - Eb),
                         predicted=float(-A2 * abs(dEdk) * np.exp(-kq * N))))
    toy.append(dict(V1=V1, V2=V2, E_bound=float(Eb), kappa_per_site=float(kq), A2=A2,
                    ratio_to_zero_range=float(A2 / (2 * kq)),
                    weights_r1_r2_r3=[float(x ** 2) for x in psi[:3]], shifts=rows))
    log(f"  V1 {V1}, V2 {V2}: kappa {kq:.4f}, A2 {A2:.4f} (ratio to 2 kappa: {A2 / (2 * kq):.3f}); "
        + ", ".join(f"N={r_['N']}: {r_['dE']:.3e} vs {r_['predicted']:.3e}" for r_ in rows))
OUT["toy_check"] = dict(
    note="Delta E(N) = -A2 |dE/dkappa| exp(-kappa N) with psi(r)^2 -> A2 exp(-2 kappa r) "
         "on r = 1, 2, ..; kappa per site of the ring, N sites",
    models=toy)

# =================================================================== extra
log("extra: state counting, self-energy poles, levels above the band, lattice Levinson check")
ex = {}

# (i) counting in every (R, S) sector below 7.3 against two reference towers:
# free point bosons (all separations r = 0..N_s/2 in staggered sites; at
# X = pi the R = -1 channel holds the even and R = +1 the odd separations,
# and r = N_s/2 is absent for odd N_x), and the strong-coupling tower
# (two one-link mesons at separation r >= 2, plus one-pair strings of
# length 3 and 5 with the quantum numbers of the one-link meson).
rows = []
for ns in VOLS:
    Lx = ns // 2
    obs = {"X0": len([g for g, r, s in P0[ns] if (r, s) == (1, 1) and 3.4 < g < 7.3]),
           "Xpi_R-": len([g for g, r, s in P0[ns] if (r, s) == (-1, -1) and 2.8 < g < 7.3]),
           "Xpi_R+": len([g for g, r, s in P0[ns] if (r, s) == (1, -1) and g < 7.3])}
    rmax = Lx if Lx % 2 == 0 else Lx - 1
    free = {"X0": Lx + 1, "Xpi_R-": len(range(0, rmax + 1, 2)), "Xpi_R+": len(range(1, rmax + 1, 2))}
    sc = {"X0": (Lx - 1) + 2, "Xpi_R-": len(range(2, rmax + 1, 2)) + 2,
          "Xpi_R+": len(range(3, rmax + 1, 2))}
    rows.append(dict(Ns=ns, Nx=Lx, observed=obs, free_point_bosons=free, strong_coupling=sc))
    log(f"  N_x={Lx}: observed {obs}; free bosons {free}; hard-core mesons + strings {sc}")
ex["counting"] = dict(
    note="levels at P = 0 below 7.3, the vacuum and the one-meson levels M, M'(0) left out",
    rows=rows)

# (ii) one-meson levels as poles of two-meson channels: finite-volume decay
# rate against the binding momentum of the lowest two-meson state they can
# turn into.  M'(0) -> M M at X = 0; M -> M M' at X = pi.


def kappa_Xpi_wide(E, a):
    n = np.arange(len(a))
    f = lambda y: float(np.sum(a * np.cosh(n * y) * (1 + (-1.0) ** n))) - E   # noqa: E731
    ys_ = np.linspace(1e-6, 3.0, 600)
    fv_ = np.array([f(y) for y in ys_])
    i = np.flatnonzero(fv_[:-1] * fv_[1:] < 0)
    return 2 * brentq(f, ys_[i[0]], ys_[i[0] + 1]) if len(i) else float("nan")


ex["one_meson_poles"] = dict(
    M=dict(observed_rates=fv["M"]["decay_rate_per_Nx"][:3],
           kappa_M_to_M_Mprime={str(n_): float(kappa_Xpi_wide(M, series[n_]))
                                for n_ in (14, 16, 18, 20)},
           series_terms_at_kappa_Ns20=(
               a_m * np.cosh(nn * kappa_Xpi_wide(M, a_m) / 2) * (1 + (-1.0) ** nn)).tolist()),
    Mprime_k0=dict(observed_rates=fv["Mprime_k0"]["decay_rate_per_Nx"][:4],
                   kappa_Mprime_to_M_M={**fv["Mprime_k0"]["kappa_from_dispersion_other_series"],
                                        "20": fv["Mprime_k0"]["kappa_from_dispersion"]}))
log(f"  M: rates {np.round(fv['M']['decay_rate_per_Nx'][:3], 3)} against kappa(M -> M M') "
    f"{ex['one_meson_poles']['M']['kappa_M_to_M_Mprime']}; terms "
    f"{np.round(ex['one_meson_poles']['M']['series_terms_at_kappa_Ns20'], 3)}")
# spatial decay of the connected two-operator amplitudes (per staggered site)
amp = {}
for ns in (16, 20):
    A = per_vol[ns]["pairs"]["connected_amplitudes"]["amplitudes"]
    amp[str(ns)] = {}
    for nm in A:
        amp[str(ns)][nm] = {}
        for key in ("hh", "cc"):
            v_ = np.array(A[nm][key][1:ns // 2 + 1])
            with np.errstate(divide="ignore", invalid="ignore"):
                amp[str(ns)][nm][key] = np.log(v_[:-1] / v_[1:]).tolist()
    log(f"  N_s={ns} decay per staggered site of <level|O(0) O(r)|0>_c, r = 1..: "
        + "; ".join(f"{nm} {key}: {np.round(amp[str(ns)][nm][key], 3)}"
                    for nm in amp[str(ns)] for key in ("hh", "cc")))
ex["amplitude_decay_rates"] = dict(
    rates=amp,
    expected=dict(Mprime_k0=fv["Mprime_k0"]["kappa_from_dispersion"] / 2,
                  Mstar_plus=fv["Mstar_plus"]["kappa_from_dispersion"] / 2),
    note="rate per staggered site of |<level|(O_a - <O_a>)(0) (O_a - <O_a>)(r)|0>|, a = hop "
         "(hh) or current (cc); a level that is a pole of the MM amplitude at p = i kappa "
         "gives kappa/2; 'vacuum' is the connected vacuum correlator")

# (iii) the levels near 6.87.  X = 0: 6.8788 lies above the maximum of
# 2E(pi + i y), so the continuation has complex momentum pi + i w.


def complex_root(E, w0):
    w = complex(w0)
    for _ in range(200):
        f = pair_E(np.pi + 1j * w) - E
        df = (pair_E(np.pi + 1j * (w + 1e-6)) - pair_E(np.pi + 1j * (w - 1e-6))) / 2e-6
        step = f / df
        w -= step
        if abs(step) < 1e-13:
            break
    return w


E88 = np.array(fv["level_6p8788"]["E"])
w88 = complex_root(E88[-1], 1.4 + 0.3j)
kp = 2 * w88                                    # per spatial site
sel_ = slice(2, 7)                              # N_x = 6..10
Nf = Nx[sel_].astype(float)
wt = np.exp(kp.real * Nf)
Amat = np.array([np.ones_like(Nf), np.exp(-kp.real * Nf) * np.cos(kp.imag * Nf),
                 np.exp(-kp.real * Nf) * np.sin(kp.imag * Nf)]).T
cf88, *_ = np.linalg.lstsq(Amat * wt[:, None], E88[sel_] * wt, rcond=None)
res88 = (Amat @ cf88 - E88[sel_])
pred5 = cf88[0] + np.exp(-kp.real * 5) * (cf88[1] * np.cos(kp.imag * 5) + cf88[2] * np.sin(kp.imag * 5))
ex["level_6p8788_fv"] = dict(
    complex_momentum_w=[w88.real, w88.imag], kappa_prime=[kp.real, kp.imag],
    residual_of_root=float(abs(pair_E(np.pi + 1j * w88) - E88[-1])),
    fit_Nx=Nf.tolist(), E_inf=float(cf88[0]), C_cos=float(cf88[1]), C_sin=float(cf88[2]),
    shifts=(E88[sel_] - cf88[0]).tolist(), fit_shifts=(Amat @ cf88 - cf88[0]).tolist(),
    residuals=res88.tolist(), Nx5_shift=float(E88[1] - cf88[0]), Nx5_predicted=float(pred5 - cf88[0]),
    note="E(N_x) = E_inf + exp(-Re kappa' N_x)[C_cos cos(Im kappa' N_x) + C_sin sin(..)], "
         "kappa' fixed by 2E(pi + i kappa'/2) = E; three linear parameters, five volumes")
log(f"  6.8788: kappa' = {kp:.4f}; shifts {E88[sel_] - cf88[0]}; fit {Amat @ cf88 - cf88[0]}; "
    f"N_x=5: {E88[1] - cf88[0]:.3e} against {pred5 - cf88[0]:.3e}")
# X = pi: 6.8718.  Successive differences d_N = E(N+1) - E(N) against
# exp(-kappa N)[alpha + beta (-1)^N]: a pole of the MM' channel above its band
# gives a pure alternation (alpha = 0) at kappa(above band); a bound state of
# M M* below the M + M*_+ threshold gives beta = 0 at the M M* binding momentum
# (M* taken as flat: E_M(i y) = E - M*, kappa = 2y; its band width 0.008
# moves kappa by about 0.02).
E18 = np.array(fv["level_6p8718"]["E"])
d18 = np.diff(E18)                                # N_x = 4..9
Nd = Nx[:-1].astype(float)


def kappa_M_Mstar(E, Mstar):
    return 2 * brentq(lambda y: float(a_m @ np.cosh(nn * y)) - (E - Mstar), 1e-6, 2.2)


def fit_diff(dd, N_, kap_):
    sc_ = dd * np.exp(kap_ * N_)
    A_ = np.array([np.ones_like(N_), (-1.0) ** N_]).T
    c_, *_ = np.linalg.lstsq(A_, sc_, rcond=None)
    return c_, float(np.sqrt(np.mean((A_ @ c_ - sc_) ** 2)) / abs(c_).max())


kap_fix = fv["level_6p8718"]["kappa_from_dispersion"]
kgrid = np.linspace(2.8, 3.8, 1001)
chi = np.array([fit_diff(d18[1:], Nd[1:], k_)[1] for k_ in kgrid])
kbest = float(kgrid[np.argmin(chi)])
cbest, rbest = fit_diff(d18[1:], Nd[1:], kbest)
Mst_p, Mst_m = fv["Mstar_plus"]["E_inf"], fv["Mstar_minus"]["E"][-1]
ex["level_6p8718_fv"] = dict(
    differences_Nx_4_to_9=d18.tolist(),
    same_parity_rates=(0.5 * np.log(d18[:-2] / d18[2:])).tolist(),
    kappa_MMprime_above_band=kap_fix,
    kappa_M_Mstar_plus_binding=float(kappa_M_Mstar(E18[-1], Mst_p)),
    kappa_best=kbest, alpha=float(cbest[0]), beta=float(cbest[1]), relative_rms=rbest,
    note="d_N = exp(-kappa N)[alpha + beta (-1)^N], N_x = 5..9, kappa scanned; "
         "same_parity_rates = (1/2) ln(d_N / d_{N+2})")
log(f"  6.8718: same-parity rates {np.round(ex['level_6p8718_fv']['same_parity_rates'], 4)}; best "
    f"kappa {kbest:.3f}, alpha {cbest[0]:.1f}, beta {cbest[1]:.1f}, rel rms {rbest:.3f}; "
    f"kappa(MM' above band) {kap_fix:.4f}, kappa(M M*_+ binding) "
    f"{ex['level_6p8718_fv']['kappa_M_Mstar_plus_binding']:.4f}")
d88 = np.diff(E88)
ex["level_6p8788_fv"].update(
    differences_Nx_4_to_9=d88.tolist(),
    kappa_M_Mstar_minus_binding=float(kappa_M_Mstar(E88[-1], Mst_m)))
log(f"  6.8788: differences {d88}; kappa(M M*_- binding) "
    f"{ex['level_6p8788_fv']['kappa_M_Mstar_minus_binding']:.4f}")
# thresholds around the 6.87 band
ex["thresholds"] = dict(
    MM_band=[E_BOT, E_TOP], MMprime_band=[EpiB, EpiT],
    M_Mstar_minus_X0=float(M + Mst_m), Mprime_Mstar_plus_X0=float(Mp + Mst_p),
    M_Mstar_plus_Xpi=float(M + Mst_p), Mprime_Mstar_minus_Xpi=float(Mp + Mst_m),
    three_M=float(3 * M), level_6p8788=float(E88[-1]), level_6p8718=float(E18[-1]),
    strong_coupling_string_energies={str(L): 2 * PROD[0] + PROD[1] * L for L in (1, 3, 5, 7)},
    strong_coupling_two_mesons=2 * (2 * PROD[0] + PROD[1]))
log(f"  thresholds: {ex['thresholds']}")

# (iv) lattice Levinson relation on the toy: two hard-core bosons, band
# 2 t1 cos q + 2 t2 cos 2q, q in [0, pi]; free tower N/2 + 1 levels.
toyL = []
for V1, V2 in ((0.0, 0.0), (-0.80, 0.0), (-0.45, -0.55), (0.0, -0.90), (0.60, 0.0), (-0.8, 0.9)):
    Nt = 600
    w_, _ = toy_levels(Nt, t1, t2, V1, V2)
    lo_, hi_ = 2 * (t1 + t2), 2 * (-t1 + t2)
    inb = w_[(w_ > lo_) & (w_ < hi_)]
    nb, na = int(np.sum(w_ <= lo_)), int(np.sum(w_ >= hi_))
    q_ = np.array([brentq(lambda q: 2 * (t1 * np.cos(q) + t2 * np.cos(2 * q)) - e, 0, np.pi)
                   for e in inb])
    dl = np.pi * np.arange(1, len(inb) + 1) - q_ * Nt / 2
    # linear extrapolation of delta to the two band edges
    d_bot = float(np.polyval(np.polyfit(q_[:6], dl[:6], 2), 0.0))
    d_top = float(np.polyval(np.polyfit(q_[-6:], dl[-6:], 2), np.pi))
    toyL.append(dict(V1=V1, V2=V2, N=Nt, free=Nt // 2 + 1, in_band=len(inb), below=nb, above=na,
                     hard_core=1, delta_bottom_over_pi=d_bot / np.pi, delta_top_over_pi=d_top / np.pi,
                     drop_over_pi=(d_bot - d_top) / np.pi,
                     predicted_generic=float(Nt // 2 + 1 - len(inb) - 1)))
    log(f"  toy V1 {V1}, V2 {V2}: in band {len(inb)} of {Nt // 2 + 1}, below {nb}, above {na}; "
        f"delta/pi bottom {d_bot / np.pi:+.3f}, top {d_top / np.pi:+.3f}, drop "
        f"{(d_bot - d_top) / np.pi:.3f}, N_out - 1 = {Nt // 2 - len(inb)}")
ex["toy_levinson"] = dict(
    note="[delta(bottom) - delta(top)]/pi = N_out - 1 for two edges without a half-bound "
         "state, N_out = free tower - in band = hard core (1) + levels below + levels above",
    models=toyL)
OUT["extra"] = ex

json.dump(OUT, open("data/round3_mstar_levinson.json", "w"), indent=1)
np.savez("data/round3_mstar_levinson.npz", meson_cos=a_m, **NPZ)
log("saved data/round3_mstar_levinson.json, data/round3_mstar_levinson.npz")
