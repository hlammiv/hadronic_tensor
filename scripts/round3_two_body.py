"""Round 3, items TD-9 and TD-14: the single-meson sector as a two-body problem.

Question.  How do the meson levels M, M' (and M*) of the gauge-coupled
Hamiltonian

    H = (g2/2) sum_l X_l + (eta/2) sum_n (c^dag_n Z_l c_{n+1} + h.c.)
        + m0 sum_n (-1)^n c^dag_n c_n

arise from one particle-hole pair bound by the electric string?  Is M' the
folded partner of M under the shift symmetry S = T1 C, or a radial excitation
in the confining potential?  Where does M* sit?

What the script does (analysis only, nothing existing is modified):

  model   the two-body Hamiltonian.  Gauss's law fixes the links from the
          matter: X_l = X_0 prod_{m<=l} s_m, s_m = (-1)^m Z_m, so a charge is a
          domain wall of the link variable and the string between a particle
          (even site occupied) and a hole (odd site empty) costs g2 per link
          on the bare (Neel) vacuum.  Particle-hole conjugation on the odd
          sites turns the free staggered fermion into a chain with on-site
          energy m0 and nearest-neighbour pairing eta/2 and NO hopping: one
          species of excitation ("kink") on every staggered site, dispersion
              eps(k) = sqrt(m0^2 + eta^2 sin^2 k),  k in (-pi, pi],
          with the full one-site translation (this is S) manifest.  Two kinks
          at sites n1 < n2, r = n2 - n1 odd in the Q = 0 sector, total
          fine-zone momentum p:
              H_p = eps(p/2 + q) + eps(p/2 - q) + sigma r,   r = 1, 3, 5, ...
          on antisymmetric wavefunctions (kernel
          K(r', r) = (1/pi) int_0^pi dq omega(q; p) [cos q(r'-r) - cos q(r'+r)]).
          String tension: sigma = g2 on the bare vacuum; on the Dirac sea the
          link variable has expectation +-sbar,
              sbar = [m0^2 / (m0^2 + eta^2)]^(1/8)
          (computed here as the string expectation value of the free
          staggered sea and compared with this closed form), so sigma = g2 sbar
          to first order in g2.  T2 momentum k = 2 p; p_model = pi - p_fine
          with p_fine the doubled-zone momentum of scripts/coupling_scan.py
          (p_fine = 0 is M, p_fine = pi is M').
          Also: the bare one-pair sector of the lattice Hamiltonian (flat,
          E = 2 m0 + g2 l, because a staggered hop only creates or removes a
          nearest-neighbour pair) and its second-order strong-coupling band
              E(p_fine) = D + 4 t - 2 t cos p_fine,  D = 2 m0 + g2,
              t = eta^2 / (4 D)
          (checked against exact diagonalization at small eta).
  bands   exact fine-zone band from data/deep_levels[_tag]_ns20.npz at the
          five coupling points, against the three two-body forms.
  exact   exact eigenvectors in the gauge-fixed Q = 0 sector (gf_engine):
          (R-free) S labels at P = 0; the excess over the vacuum of bare pair
          number, flipped links and string segments of length 1, 3, 5; the
          Bethe-Salpeter amplitude chi(r) = <state| c^dag_a U(a, a+r) c_{a+r}
          |vac> (a even: particle at a, hole at a + r, r odd of either sign)
          and its radial node count; the weight of each level in the span of
          one string bilinear acting on the exact vacuum ("dressed one-pair
          sector"), the variational levels of that span at every momentum,
          and the same with the four adjacent two-meson operators added;
          the same weight with the reversed bilinears (fermion moved from an
          even to an odd site, which annihilate the bare vacuum but not the
          exact one) and with the even-length bilinears added (P = 0 only);
          the splitting of the k = pi doublets.
  ci      truncation of the bare pair number at N_s = 16.
  scan    g2 scan at (m0, eta) = (0.7, 1.3), N_s = 20: exact P = 0 towers in
          both S sectors against the two-kink model, the residual of the
          lowest level of each sector in units of g2^2, and the short-distance
          profile |chi(r)| of the two lowest levels (Neumann against
          Dirichlet).  This is a test of the two-body model against the
          string tension at fixed (m0, eta); it is not a continuum
          extrapolation and follows no line of constant physics.

Outputs: data/round3_two_body.json, .npz, .pdf.
Runtime: about 4 min on four free threads (6 min at a machine load of 6);
peak memory below 2 GB.

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_two_body.py
"""
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np                                             # noqa: E402
import scipy.linalg as sla                                     # noqa: E402
import scipy.sparse as sp                                      # noqa: E402
import scipy.sparse.linalg as spla                             # noqa: E402
from scipy.sparse.csgraph import breadth_first_order           # noqa: E402
from scipy.special import ai_zeros                             # noqa: E402

from htensor import Z2Lattice                                  # noqa: E402
from htensor.gf_engine import (GFHamiltonian, GFSpace,         # noqa: E402
                               _bloch_to_sector, _sector_hamiltonian)

COUPLINGS = {"production": (0.7, 1.1, 1.3), "dhk": (1.0, 0.6, 1.0),
             "cgkel": (0.1, 2.0, 1.0), "cgkinA": (0.1, 0.4, 1.0),
             "cgkinB": (0.2, 0.4, 1.0)}
TAGS = {"production": "", "dhk": "_dhk", "cgkel": "_cgkel",
        "cgkinA": "_cgkinA", "cgkinB": "_cgkinB"}
T0 = time.time()
OUT, NPZ = {}, {}


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def rnd(x, n=6):
    if isinstance(x, dict):
        return {k: rnd(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, n) for v in x]
    if isinstance(x, np.ndarray):
        return rnd(x.tolist(), n)
    if isinstance(x, (float, np.floating)):
        return round(float(x), n)
    if isinstance(x, (int, np.integer)):
        return int(x)
    return x


# ==================================================================== model
def eps(k, m0, eta):
    return np.sqrt(m0 ** 2 + eta ** 2 * np.sin(k) ** 2)


def sbar_closed(m0, eta):
    return (m0 ** 2 / (m0 ** 2 + eta ** 2)) ** 0.125


def sbar_numeric(m0, eta, N=400, lengths=(40, 80, 120)):
    """|<prod_{m in I} s_m>|^(1/2) in the free staggered Dirac sea, s_m =
    (-1)^m (1 - 2 n_m); the string expectation tends to sbar^2."""
    n = np.arange(N)
    h = np.diag(m0 * (-1.0) ** n)
    for i in range(N):
        h[i, (i + 1) % N] = h[(i + 1) % N, i] = eta / 2
    _, v = np.linalg.eigh(h)
    occ = v[:, :N // 2]
    C = occ @ occ.T
    out = {}
    for ell in lengths:
        idx = np.arange(1, ell + 1)
        out[ell] = float(np.prod((-1.0) ** idx)
                         * np.linalg.det(np.eye(ell) - 2 * C[np.ix_(idx, idx)]))
    return out


def two_kink(p, m0, eta, sigma, rmax=201, nlev=6, nq=16384, vec=False):
    """Levels of H_p = eps(p/2+q) + eps(p/2-q) + sigma r on odd r >= 1,
    antisymmetric in the two kinks."""
    q = 2 * np.pi * np.arange(nq) / nq
    om = eps(p / 2 + q, m0, eta) + eps(p / 2 - q, m0, eta)
    f = np.fft.fft(om).real / nq
    r = np.arange(1, rmax + 1, 2)
    K = f[np.abs(r[:, None] - r[None, :])] - f[r[:, None] + r[None, :]]
    w, v = np.linalg.eigh(K + np.diag(sigma * r))
    return (w[:nlev], r, v[:, :nlev]) if vec else w[:nlev]


def strong_coupling(pf, m0, g2, eta):
    D = 2 * m0 + g2
    t = eta ** 2 / (4 * D)
    return D + 4 * t - 2 * t * np.cos(pf)


log("model: string tension on the Dirac sea, two-kink towers")
OUT["model"] = {"note": "two-kink levels E_n(p_model); p_model = pi is the "
                        "S-odd (M) end, p_model = 0 the S-even (M') end"}
for tag, (m0, g2, eta) in COUPLINGS.items():
    sn = sbar_numeric(m0, eta)
    sb = sbar_closed(m0, eta)
    d = dict(m0=m0, g2=g2, eta=eta, sbar_closed=sb,
             sbar_numeric={str(k): float(np.sqrt(abs(v))) for k, v in sn.items()},
             sigma_bare=g2, sigma_dressed=g2 * sb,
             bare_one_pair_levels=[2 * m0 + g2 * ell for ell in (1, 3, 5)],
             bare_two_adjacent_mesons=4 * m0 + 2 * g2)
    for lab, sig in (("dressed", g2 * sb), ("bare", g2)):
        d[f"tower_{lab}"] = {
            "S_odd_p_pi": two_kink(np.pi, m0, eta, sig, nlev=4),
            "S_even_p_0": two_kink(0.0, m0, eta, sig, nlev=4),
            "p_half_pi": two_kink(np.pi / 2, m0, eta, sig, nlev=4)}
    OUT["model"][tag] = rnd(d)
    log(f"  {tag}: sbar {sb:.6f} (numeric {np.sqrt(abs(sn[120])):.6f}); dressed "
        f"tower S- {np.round(d['tower_dressed']['S_odd_p_pi'][:3], 4)} "
        f"S+ {np.round(d['tower_dressed']['S_even_p_0'][:3], 4)}")

# Airy limit of the two-kink model (weak confinement)
a_zeros, ap_zeros, _, _ = ai_zeros(3)
airy = []
for g in (0.01, 0.03):
    m0, eta = 0.7, 1.3
    sc = (g ** 2 * eta ** 2 / m0) ** (1 / 3)
    airy.append(dict(sigma=g,
                     even_model=two_kink(np.pi, m0, eta, g, rmax=601, nlev=3),
                     even_airy=2 * m0 - sc * ap_zeros,
                     odd_model=two_kink(0.0, m0, eta, g, rmax=601, nlev=3),
                     odd_airy=2 * m0 - sc * a_zeros))
OUT["model"]["airy_limit"] = rnd(dict(
    note="E = 2 m0 + (sigma^2 eta^2 / m0)^(1/3) z; z = -Ai' zeros (even "
         "envelope, p_model = pi) and -Ai zeros (odd envelope, p_model = 0)",
    z_even=-ap_zeros, z_odd=-a_zeros, checks=airy))


# ========================================================== exact machinery
class Ring:
    """Gauge-fixed Q = 0 sector of one ring; S built as in round2_mstar."""

    def __init__(self, ns):
        self.ns, self.nx = ns, ns // 2
        self.lat = Z2Lattice(ns, pbc=True)
        self.sp = s = GFSpace(self.lat)
        self.dim = s.dim
        even = sum(1 << n for n in range(0, ns, 2))
        self.npair = np.bitwise_count((s.z & even).astype(np.uint64)).astype(np.int16)
        self.flip = s.es > 0                      # link in the +1 (costly) state
        self.nflip = self.flip.sum(axis=0).astype(np.int16)
        self.neel = sum(1 << n for n in range(1, ns, 2))
        self.seg = {ell: self._segments(ell) for ell in (1, 2, 3, 5)}
        self.S = self._build_S()

    def _segments(self, ell):
        ns, f = self.ns, self.flip
        cnt = np.zeros(self.dim, dtype=np.int16)
        for n in range(ns):
            m = ~f[(n - 1) % ns] & ~f[(n + ell) % ns]
            for j in range(ell):
                m &= f[(n + j) % ns]
            cnt += m
        return cnt

    def _build_S(self):
        s, ns, dim = self.sp, self.ns, self.dim
        mask = (1 << ns) - 1
        zc = (~s.z) & mask
        z2 = ((zc << 1) | (zc >> (ns - 1))) & mask
        h2 = ((1 - s.es[ns - 1]) // 2).astype(np.int64)
        t = s.lut[(z2 << 1) | h2]
        assert np.all(t >= 0)
        P = sp.coo_matrix((np.ones(dim), (t, np.arange(dim))), shape=(dim, dim)).tocsr()
        Hh = None
        for b in range(ns):
            I, J, sh, _ = s.bond_pairs(b)
            M = sp.coo_matrix((0.5 * sh.astype(float), (I, J)), shape=(dim, dim))
            Hh = (M + M.T) if Hh is None else Hh + M + M.T
        Hh = Hh.tocsr()
        Hp = (P @ Hh @ P.T).tocsr()
        assert abs(abs(Hp) - abs(Hh)).max() < 1e-12
        order, pred = breadth_first_order(abs(Hh), 0, directed=False)
        assert len(order) == dim
        o = order[1:]
        p = pred[o]
        ratio = np.asarray(Hh[o, p]).ravel() / np.asarray(Hp[o, p]).ravel()
        d = np.zeros(dim)
        d[order[0]] = 1.0
        for j, pj, r in zip(o, p, ratio):
            d[j] = d[pj] * r
        S = (sp.diags(d) @ P).tocsr()
        assert abs(S @ Hh - Hh @ S).max() < 1e-10
        return S

    def sector(self, H, k, nlev, tol=1e-11):
        Hk, _, idx = _sector_hamiltonian(self.sp, H, k)
        if Hk.shape[0] <= 2500:
            w, v = np.linalg.eigh(Hk.toarray())
            w, v = w[:nlev], v[:, :nlev]
        else:
            w, v = spla.eigsh(Hk, k=nlev, which="SA", tol=tol, ncv=max(3 * nlev, 40))
            o = np.argsort(w)
            w, v = w[o], v[:, o]
        return w, [_bloch_to_sector(self.sp, v[:, i], k, idx) for i in range(len(w))]

    def string_op(self, a, r, v):
        """c^dag_a U c_{a+r} |v>: fermion moved from site a + r to site a,
        links between flipped, Jordan-Wigner sign of the sites in between."""
        s, ns = self.sp, self.ns
        b = a + r
        lo, hi = (a, b) if r > 0 else (b, a)
        assert 0 < lo < hi < ns, "string must not touch the seam"
        z = s.z
        ok = (((z >> a) & 1) == 0) & (((z >> b) & 1) == 1)
        between = sum(1 << n for n in range(lo + 1, hi))
        sign = 1.0 - 2.0 * (np.bitwise_count((z & between).astype(np.uint64)) & 1)
        tgt = s.lut[((z ^ ((1 << a) | (1 << b))) << 1) | s.h]
        ok &= tgt >= 0
        out = np.zeros(self.dim, dtype=complex)
        out[tgt[ok]] = sign[ok] * v[ok]
        return out

    def number_op(self, a, v):
        return (((self.sp.z >> a) & 1) * v).astype(complex)

    def project(self, v, k):
        out = np.zeros_like(v)
        cur = v.copy()
        for x in range(self.nx):
            out += np.exp(-1j * k * x) * cur
            cur = self.sp.translate(cur)
        return out / self.nx

    def one_string_weights(self, H, vac, e0, vecs, rmax):
        """P = 0 weight of each vector in the span of one string bilinear
        (|r| <= rmax) acting on the exact vacuum, vacuum removed."""
        a0 = 2 * ((self.ns // 2) // 2)
        rmax = min(rmax, a0 - 1, self.ns - 1 - a0)
        B = np.array([self.project(self.string_op(a0, r, vac), 0.0)
                      for r in range(-rmax, rmax + 1, 2)])
        B = B - np.outer(B @ vac.conj(), vac)
        _, P = gram_solve(B, np.array([H.apply(b) for b in B]), e0)
        out = []
        for x in vecs:
            c = B.conj() @ x
            out.append(float(np.real(c.conj() @ P @ c)))
        return out

    def stats(self, v):
        p = np.abs(v) ** 2
        return dict(npair=float(p @ self.npair), nflip=float(p @ self.nflip),
                    **{f"seg{ell}": float(p @ c) for ell, c in self.seg.items()})


def gram_solve(B, HB, e0, tol=1e-12):
    """Variational levels of span(B) and the projector metric G^+.  The
    vectors are scaled to unit norm first, so that the cut on the Gram
    eigenvalues (tol, i.e. singular values below 1e-6) means the same thing
    for every span; vectors of zero norm are dropped."""
    G = B.conj() @ B.T
    Hm = B.conj() @ HB.T
    nrm = np.sqrt(np.abs(np.diag(G)))
    ok = nrm > 1e-10 * nrm.max()
    d = np.where(ok, 1.0 / np.where(ok, nrm, 1.0), 0.0)
    G, Hm = d[:, None] * G * d[None, :], d[:, None] * Hm * d[None, :]
    ev, U = sla.eigh(G)
    keep = ev > tol
    X = d[:, None] * (U[:, keep] / np.sqrt(ev[keep]))
    return np.linalg.eigvalsh(X.conj().T @ (B.conj() @ HB.T) @ X) - e0, X @ X.conj().T


def radial_nodes(vals, cut=1e-4):
    """Sign changes of chi(r) along r = 1, 3, 5, ... (entries below cut times
    the largest are tails and are dropped)."""
    v = np.asarray(vals)
    v = v[np.abs(v) > cut * np.abs(v).max()]
    return int(np.sum(np.sign(v[1:]) != np.sign(v[:-1])))


RINGS = {}


def ring(ns):
    if ns not in RINGS:
        RINGS[ns] = Ring(ns)
    return RINGS[ns]


def analyse(tag, ns, nlev0=30, nlevk=8, rmax=7):
    m0, g2, eta = COUPLINGS[tag]
    R = ring(ns)
    s, nx = R.sp, R.nx
    H = GFHamiltonian(s, m0, g2, eta)
    w0, v0 = R.sector(H, 0.0, nlev0)
    vac, e0 = v0[0], w0[0]
    s_vac = np.vdot(vac, R.S @ vac).real
    st_vac = R.stats(vac)
    a0 = 2 * ((ns // 2) // 2)                    # even site mid-ring
    rmax = min(rmax, a0 - 1, ns - 1 - a0)
    rs = list(range(-rmax, rmax + 1, 2))
    raw = {r: R.string_op(a0, r, vac) for r in rs}
    env = np.array([(-1) ** ((abs(r) - 1) // 2) for r in rs])
    pos = [i for i, r in enumerate(rs) if r > 0]
    # adjacent two-meson ("broken string") operators on the exact vacuum
    adj = [R.string_op(a0 + 2, 1, raw[1]), R.string_op(a0 + 2, -1, raw[-1]),
           R.string_op(a0 + 4, -1, raw[1]), R.string_op(a0 + 2, 1, raw[-1])]
    # reversed bilinears c^dag_{a0+r} U c_{a0} (zero on the bare vacuum) and
    # even-length bilinears on both sublattices, all on the exact vacuum
    a1 = a0 + 1
    rawb = [R.string_op(a0 + r, -r, vac) for r in rs]
    rawe = [R.number_op(a0, vac), R.number_op(a1, vac)]
    for re_ in range(-(rmax - 1), rmax, 2):
        if re_ != 0:
            rawe += [R.string_op(a0, re_, vac), R.string_op(a1, re_, vac)]
    res = dict(ns=ns, dim=R.dim, coupling=[m0, g2, eta], e0_density=e0 / ns,
               vacuum=dict(sx=float(np.real(np.vdot(vac, s.es[3] * vac))),
                           bare_vacuum_weight=float(abs(vac[s.index(R.neel, 1)]) ** 2),
                           **st_vac),
               r=rs, a0=a0)

    def spans(k, vecs, w):
        B1 = np.array([R.project(raw[r], k) for r in rs])
        B2 = np.array([R.project(x, k) for x in adj])
        if abs(k) < 1e-12:
            B1 = B1 - np.outer(B1 @ vac.conj(), vac)
            B2 = B2 - np.outer(B2 @ vac.conj(), vac)
        HB1 = np.array([H.apply(b) for b in B1])
        HB2 = np.array([H.apply(b) for b in B2])
        var = {}
        for rc in sorted({1, 3, rmax}):
            sel = [i for i, r in enumerate(rs) if abs(r) <= rc]
            var[rc], _ = gram_solve(B1[sel], HB1[sel], e0)
        _, P1 = gram_solve(B1, HB1, e0)
        _, P2 = gram_solve(B2, HB2, e0)
        B12, HB12 = np.vstack([B1, B2]), np.vstack([HB1, HB2])
        var12, P12 = gram_solve(B12, HB12, e0)
        wts = []
        for x in vecs:
            c1, c2, c12 = B1.conj() @ x, B2.conj() @ x, B12.conj() @ x
            wts.append([float(np.real(c1.conj() @ P1 @ c1)),
                        float(np.real(c2.conj() @ P2 @ c2)),
                        float(np.real(c12.conj() @ P12 @ c12))])
        if abs(k) > 1e-12:               # the wider spans only at P = 0 (cost)
            return var, var12, wts, None
        Bb = np.array([R.project(x, k) for x in rawb])
        Be = np.array([R.project(x, k) for x in rawe])
        Bb = Bb - np.outer(Bb @ vac.conj(), vac)
        Be = Be - np.outer(Be @ vac.conj(), vac)
        HBb = np.array([H.apply(b) for b in Bb])
        HBe = np.array([H.apply(b) for b in Be])
        Bo = np.vstack([B1, Bb])                       # odd length, both senses
        Ba = np.vstack([B1, Bb, Be])                   # every bilinear
        varo, Po = gram_solve(Bo, np.vstack([HB1, HBb]), e0)
        _, Pa = gram_solve(Ba, np.vstack([HB1, HBb, HBe]), e0)
        for x, row in zip(vecs, wts):
            co, ca = Bo.conj() @ x, Ba.conj() @ x
            row += [float(np.real(co.conj() @ Po @ co)),
                    float(np.real(ca.conj() @ Pa @ ca))]
        return var, var12, wts, varo

    # ---- P = 0 levels
    var, var12, wts, varo = spans(0.0, v0, w0)
    levels = []
    for i in range(1, len(w0)):
        v = v0[i]
        st = R.stats(v)
        chi = np.array([np.vdot(v, raw[r]) for r in rs])
        chi = chi * np.exp(-1j * np.angle(chi[np.argmax(np.abs(chi))]))
        assert np.abs(chi.imag).max() < 1e-6 * max(np.abs(chi).max(), 1e-9) + 1e-9
        ce = chi.real * env
        ce = ce * np.sign(ce[pos][np.argmax(np.abs(ce[pos]))])
        levels.append(dict(
            gap=w0[i] - e0, S=np.vdot(v, R.S @ v).real / s_vac,
            false_vacuum=bool(st["nflip"] > ns / 2),
            d_npair=st["npair"] - st_vac["npair"],
            d_nflip=st["nflip"] - st_vac["nflip"],
            d_seg1=st["seg1"] - st_vac["seg1"], d_seg3=st["seg3"] - st_vac["seg3"],
            d_seg5=st["seg5"] - st_vac["seg5"],
            w_one_string=wts[i][0], w_adjacent_two_meson=wts[i][1],
            w_joint=wts[i][2], w_bilinear_odd=wts[i][3], w_bilinear_all=wts[i][4],
            chi_envelope=ce, radial_nodes=radial_nodes(ce[pos]),
            exchange_parity=float(np.sign(ce[pos[0]] * ce[pos[0] - 1])),
            r_peak=int(abs(rs[int(np.argmax(np.abs(ce)))]))))
    res["P0_levels"] = levels
    res["P0_variational"] = dict(
        one_string={str(rc): e[:6] for rc, e in var.items()},
        one_string_plus_adjacent=var12[:6], bilinear_odd=varo[:6])
    # ---- every momentum: exact two lowest, variational two lowest
    per_k = []
    for j in range(0, nx // 2 + 1):
        k = 2 * np.pi * j / nx
        wk, vk = (w0, v0) if j == 0 else R.sector(H, k, nlevk)
        var, var12, wts, _ = spans(k, vk, wk)
        off = 1 if j == 0 else 0
        ex = wk[off:] - e0
        per_k.append(dict(j=j, k=k, exact=ex[:6], w_one_string=[x[0] for x in wts[off:off + 6]],
                          w_joint=[x[2] for x in wts[off:off + 6]],
                          var_one_string=var[rmax][:4], var_joint=var12[:4],
                          var_r1_only=var[1][:2]))
        if 2 * j == nx:                      # k = pi: E_M(pi) against E_M'(pi)
            res["k_pi_lowest_doublet"] = dict(
                E1=float(ex[0]), E2=float(ex[1]),
                splitting=f"{ex[1] - ex[0]:.3e}", eigensolver_tolerance="1e-11")
    res["per_k"] = per_k
    return res, v0, w0


# ============================================================ exact, bands
def fine_band(tag, ns=20):
    d = np.load(f"data/deep_levels{TAGS[tag]}_ns{ns}.npz")
    g, ph = d["gaps"], d["phases"]
    nx = ns // 2
    j = np.rint(ph * nx / (2 * np.pi)).astype(int) % nx
    E1, E2 = [], []
    for jj in range(nx // 2 + 1):
        lv = np.sort(g[(j == jj) & (g > 1e-9)])
        E1.append(lv[0])
        E2.append(lv[1])
    pf = np.pi * np.arange(nx + 1) / nx
    E = np.array(E1 + E2[::-1][1:])
    return pf, E


log("bands: exact fine-zone band (N_s = 20) against the two-body forms")
OUT["bands"] = {"note": "p_fine = pi j / N_x; j <= N_x/2 is M(k = 2 p), "
                        "j >= N_x/2 is M'(k = 2 pi - 2 p)"}
for tag, (m0, g2, eta) in COUPLINGS.items():
    pf, E = fine_band(tag)
    sb = sbar_closed(m0, eta)
    md = np.array([two_kink(np.pi - p, m0, eta, g2 * sb, nlev=3) for p in pf])
    mb = np.array([two_kink(np.pi - p, m0, eta, g2, nlev=3) for p in pf])
    sc = strong_coupling(pf, m0, g2, eta)
    d = dict(p_fine=pf, exact=E, two_kink_dressed=md[:, 0], two_kink_bare=mb[:, 0],
             strong_coupling_2nd=sc, bare_one_pair=2 * m0 + g2,
             two_kink_dressed_n2=md[:, 1], two_kink_dressed_n3=md[:, 2])
    for nm, arr in (("two_kink_dressed", md[:, 0]), ("two_kink_bare", mb[:, 0]),
                    ("strong_coupling_2nd", sc),
                    ("bare_one_pair", np.full_like(E, 2 * m0 + g2))):
        dev = arr - E
        d[f"dev_{nm}"] = dict(at_M=dev[0], at_zone_end=dev[len(E) // 2], at_Mprime=dev[-1],
                              rms=float(np.sqrt(np.mean(dev ** 2))),
                              max_abs=float(np.abs(dev).max()),
                              rel_rms=float(np.sqrt(np.mean((dev / E) ** 2))))
    d["width_exact"] = float(E.max() - E.min())
    d["splitting_Mprime_minus_M"] = dict(
        exact=E[-1] - E[0], two_kink_dressed=md[-1, 0] - md[0, 0],
        two_kink_bare=mb[-1, 0] - mb[0, 0], strong_coupling_2nd=sc[-1] - sc[0])
    OUT["bands"][tag] = rnd(d)
    for k_, v_ in d.items():
        if isinstance(v_, np.ndarray):
            NPZ[f"band_{tag}_{k_}"] = v_
    log(f"  {tag}: M {E[0]:.4f} / {md[0, 0]:.4f} (2-kink) / {sc[0]:.4f} (SC2); "
        f"M' {E[-1]:.4f} / {md[-1, 0]:.4f} / {sc[-1]:.4f}; rel rms "
        f"{d['dev_two_kink_dressed']['rel_rms']:.3f} / "
        f"{d['dev_strong_coupling_2nd']['rel_rms']:.3f}")

# second-order strong-coupling formula checked at small eta
chk = []
Rg = ring(12)
for eta in (0.1, 0.2):
    Hh = GFHamiltonian(Rg.sp, 0.7, 1.1, eta)
    w, v = Rg.sector(Hh, 0.0, 6)
    s0 = np.vdot(v[0], Rg.S @ v[0]).real
    lab = [np.vdot(x, Rg.S @ x).real / s0 for x in v]
    eM = min(e for e, l in zip(w[1:], lab[1:]) if l < 0) - w[0]
    eMp = min(e for e, l in zip(w[1:], lab[1:]) if l > 0) - w[0]
    chk.append(dict(eta=eta, M_exact=eM, M_2nd=strong_coupling(0.0, 0.7, 1.1, eta),
                    Mp_exact=eMp, Mp_2nd=strong_coupling(np.pi, 0.7, 1.1, eta)))
OUT["strong_coupling_check"] = rnd(dict(
    note="N_s = 12, (m0, g2) = (0.7, 1.1): residual of the second-order band "
         "must scale as eta^4 (factor 16 between eta = 0.1 and 0.2)",
    rows=chk,
    ratio_M=(chk[1]["M_exact"] - chk[1]["M_2nd"]) / (chk[0]["M_exact"] - chk[0]["M_2nd"]),
    ratio_Mp=(chk[1]["Mp_exact"] - chk[1]["Mp_2nd"]) / (chk[0]["Mp_exact"] - chk[0]["Mp_2nd"])),
    10)
log(f"  strong-coupling check: residual ratios {OUT['strong_coupling_check']['ratio_M']:.2f}, "
    f"{OUT['strong_coupling_check']['ratio_Mp']:.2f} (16 expected)")

# ======================================================== exact eigenvectors
log("exact: eigenvector content, Bethe-Salpeter amplitudes, dressed spans")
OUT["exact"] = {}
runs = [("production", 18, 30, 7), ("production", 20, 30, 9), ("dhk", 20, 30, 9),
        ("cgkel", 20, 30, 9), ("cgkinA", 20, 44, 9), ("cgkinB", 20, 44, 9)]
for tag, ns, nlev0, rmax in runs:
    res, v0, w0 = analyse(tag, ns, nlev0=nlev0, rmax=rmax)
    OUT["exact"][f"{tag}_ns{ns}"] = rnd(res)
    NPZ[f"chi_{tag}_ns{ns}_r"] = np.array(res["r"])
    NPZ[f"chi_{tag}_ns{ns}"] = np.array([lv["chi_envelope"] for lv in res["P0_levels"]])
    NPZ[f"gaps_{tag}_ns{ns}"] = np.array([lv["gap"] for lv in res["P0_levels"]])
    log(f"  {tag} N_s={ns}: <sx> {res['vacuum']['sx']:.4f}, vacuum pairs "
        f"{res['vacuum']['npair']:.3f}; E2(pi) - E1(pi) = "
        f"{res.get('k_pi_lowest_doublet', {}).get('splitting')}")
    for lv in res["P0_levels"]:
        if lv["w_one_string"] > 0.3 or lv["gap"] < res["P0_levels"][1]["gap"] + 1e-9:
            log(f"     {lv['gap']:.5f} S={lv['S']:+.0f} dpair {lv['d_npair']:+.3f} dflip "
                f"{lv['d_nflip']:+.3f} seg1/3/5 {lv['d_seg1']:+.3f}/{lv['d_seg3']:+.3f}/"
                f"{lv['d_seg5']:+.3f} w1 {lv['w_one_string']:.4f} w2 "
                f"{lv['w_adjacent_two_meson']:.4f} w12 {lv['w_joint']:.4f} wodd "
                f"{lv['w_bilinear_odd']:.4f} wall {lv['w_bilinear_all']:.4f} nodes "
                f"{lv['radial_nodes']} par {lv['exchange_parity']:+.0f} r_peak {lv['r_peak']}")
    if (tag, ns) == ("production", 18):
        # bare one-pair component in the raw basis (all hops +eta/2 at
        # N_s = 2 mod 4, so the basis is sign-definite up to (-1)^pairs)
        R = ring(18)
        s = R.sp
        a0 = res["a0"]
        rs = list(range(-17, 18, 2))

        def one_pair_index(r):
            b = (a0 + r) % 18
            links = [(a0 + j) % 18 for j in range(r)] if r > 0 else \
                    [(a0 + r + j) % 18 for j in range(-r)]
            return s.index(R.neel ^ (1 << a0) ^ (1 << b), 1 ^ (1 if 0 in links else 0))

        idx = [one_pair_index(r) for r in rs]
        i_vac = s.index(R.neel, 1)
        bare = {}
        vacr = v0[0] * np.exp(-1j * np.angle(v0[0][i_vac]))
        for i in range(0, 5):
            v = v0[i] * np.exp(-1j * np.angle(v0[i][np.argmax(np.abs(v0[i]))]))
            bare[f"{w0[i] - w0[0]:.5f}"] = dict(
                phi_over_vacuum_amplitude=(v[idx].real / vacr[i_vac].real),
                one_pair_weight=float((np.abs(v[R.npair == 1]) ** 2).sum()),
                pair_number_distribution=[float((np.abs(v[R.npair == n]) ** 2).sum())
                                          for n in range(5)])
        OUT["exact"]["production_ns18_bare_one_pair_component"] = rnd(dict(r=rs, levels=bare))
    del v0

# the n = 2 one-string band over the doubled zone (where both members are
# among the stored levels with one-string weight above 0.5) against the model
OUT["band_n2"] = {"note": "u = pi j / N_x as in 'bands'; exact levels are the "
                          "two one-string levels (weight > 0.5) above M and M' "
                          "at each T2 momentum, joined into one band"}
for tag in ("production", "dhk"):
    m0, g2, eta = COUPLINGS[tag]
    lo, hi = [], []
    for pk in OUT["exact"][f"{tag}_ns20"]["per_k"]:
        lv = [e for e, w_ in zip(pk["exact"], pk["w_one_string"]) if w_ > 0.5][2:4]
        assert len(lv) == 2
        lo.append(min(lv))
        hi.append(max(lv))
    s_end = {round(x["gap"], 6): x["S"] for x in OUT["exact"][f"{tag}_ns20"]["P0_levels"]}
    # the P = 0 member with S = -1 is the u = 0 end
    first, second = (lo, hi) if s_end[round(lo[0], 6)] < 0 else (hi, lo)
    E2 = np.array(first + second[::-1][1:])
    pf2 = np.pi * np.arange(len(E2)) / (len(E2) - 1)
    mod = np.array([two_kink(np.pi - p, m0, eta, g2 * sbar_closed(m0, eta), nlev=2)[1]
                    for p in pf2])
    OUT["band_n2"][tag] = rnd(dict(
        u=pf2, exact=E2, two_kink_dressed=mod, width_exact=E2.max() - E2.min(),
        width_model=mod.max() - mod.min(), dev_at_u0=mod[0] - E2[0],
        dev_at_upi=mod[-1] - E2[-1],
        rms=float(np.sqrt(np.mean((mod - E2) ** 2))),
        rel_rms=float(np.sqrt(np.mean((mod / E2 - 1) ** 2)))))
    log(f"  n=2 band {tag}: exact {np.round(E2, 4)} model {np.round(mod, 4)}")

# strength of the n = 2, S-even string level where it lies above 2M
OUT["tower_in_continuum"] = {}
for key, (lo, hi) in (("cgkinA_ns20", (1.85, 2.46)), ("cgkinB_ns20", (2.10, 2.50))):
    lv = [x for x in OUT["exact"][key]["P0_levels"]
          if x["S"] > 0.5 and lo < x["gap"] < hi]
    wsum = sum(x["w_one_string"] for x in lv)
    OUT["tower_in_continuum"][key] = rnd(dict(
        window=[lo, hi], two_M=2 * OUT["exact"][key]["P0_levels"][0]["gap"],
        levels=[dict(gap=x["gap"], w_one_string=x["w_one_string"],
                     radial_nodes=x["radial_nodes"]) for x in lv],
        weight_sum=wsum,
        centroid=sum(x["w_one_string"] * x["gap"] for x in lv) / wsum))
    log(f"  {key}: S-even one-string strength in ({lo}, {hi}): sum {wsum:.3f}, "
        f"centroid {OUT['tower_in_continuum'][key]['centroid']:.4f}")

# every level at T2 momentum pi is a doublet: full dense spectrum of the
# k = pi sector (an iterative solver started from one vector can return a
# single member of a degenerate pair, so the test is done densely)
OUT["k_pi_doublets_dense"] = {
    "note": "full spectrum of the k = pi sector; levels sorted and paired; "
            "max_splitting is the largest difference within a pair, "
            "min_gap_between_pairs the smallest difference between "
            "neighbouring pairs among the lowest 40 pairs"}
for tag, cpl in COUPLINGS.items():
    for ns in (12, 16):
        Rg = ring(ns)
        Hk, _, _ = _sector_hamiltonian(Rg.sp, GFHamiltonian(Rg.sp, *cpl), np.pi)
        w = np.linalg.eigvalsh(Hk.toarray())
        assert len(w) % 2 == 0
        OUT["k_pi_doublets_dense"][f"{tag}_ns{ns}"] = dict(
            dim=len(w), max_splitting=float(f"{np.abs(w[1::2] - w[0::2]).max():.3e}"),
            min_gap_between_pairs=float(f"{(w[2::2] - w[1:-1:2])[:40].min():.3e}"))
    d16 = OUT["k_pi_doublets_dense"][f"{tag}_ns16"]
    log(f"  k=pi dense {tag} N_s=16: dim {d16['dim']}, max splitting in a pair "
        f"{d16['max_splitting']}, min gap between pairs {d16['min_gap_between_pairs']}")

# sensitivity of the two-kink band to the tension: sigma = g2 |<sigma^x>| with
# the exact link expectation in place of the first-order value g2 sbar
OUT["bands_tension_sensitivity"] = {
    "note": "two-kink band with sigma = g2 |<sigma^x>|_exact (N_s = 20); "
            "deviations are model minus exact"}
for tag, (m0, g2, eta) in COUPLINGS.items():
    sx = abs(OUT["exact"][f"{tag}_ns20"]["vacuum"]["sx"])
    pf, E = fine_band(tag)
    mx = np.array([two_kink(np.pi - p, m0, eta, g2 * sx, nlev=3) for p in pf])
    dev = mx[:, 0] - E
    OUT["bands_tension_sensitivity"][tag] = rnd(dict(
        sx_exact=sx, sbar=sbar_closed(m0, eta), sigma=g2 * sx,
        dev_at_M=dev[0], dev_at_zone_end=dev[len(E) // 2], dev_at_Mprime=dev[-1],
        rel_rms=float(np.sqrt(np.mean((dev / E) ** 2))),
        n2_S_odd=mx[0, 1], n2_S_even=mx[-1, 1], n3_S_odd=mx[0, 2], n3_S_even=mx[-1, 2]))
    log(f"  tension g2|<sx>| {tag}: sigma {g2 * sx:.4f}; dev M {dev[0]:+.4f}, M' "
        f"{dev[-1]:+.4f}; n=2 {mx[0, 1]:.4f}/{mx[-1, 1]:.4f}")

# ================================================================== CI
log("ci: truncation of the bare pair number, N_s = 16, production")
R = ring(16)
H = GFHamiltonian(R.sp, *COUPLINGS["production"])
Hk, reps, idx = _sector_hamiltonian(R.sp, H, 0.0)
npR = R.npair[reps]
ci = []
full = None
for nmax in (1, 2, 3, 4, 5, 8):
    sel = np.flatnonzero(npR <= nmax)
    w, v = np.linalg.eigh(Hk[sel][:, sel].toarray())
    lab = []
    for i in range(min(16, len(w))):
        x = np.zeros(len(reps), dtype=complex)
        x[sel] = v[:, i]
        psi = _bloch_to_sector(R.sp, x, 0.0, idx)
        lab.append(np.vdot(psi, R.S @ psi).real)
    lab = np.array(lab) / lab[0]
    wl = w[:len(lab)]
    row = dict(max_pairs=nmax, dim=len(sel), E_vac=wl[0],
               M_abs=wl[lab < -0.5][0], Mprime_abs=wl[(lab > 0.5)][1])
    ci.append(row)
full = ci[-1]
for i, row in enumerate(ci):
    row["E_vac_minus_exact"] = row["E_vac"] - full["E_vac"]
    row["M_same_truncation"] = row["M_abs"] - row["E_vac"]
    row["Mprime_same_truncation"] = row["Mprime_abs"] - row["E_vac"]
    if i > 0:
        row["M_vacuum_one_pair_fewer"] = row["M_abs"] - ci[i - 1]["E_vac"]
        row["Mprime_vacuum_one_pair_fewer"] = row["Mprime_abs"] - ci[i - 1]["E_vac"]
    log(f"  <= {row['max_pairs']} pairs (dim {row['dim']}): E_vac - exact "
        f"{row['E_vac_minus_exact']:+.4f}, M {row['M_same_truncation']:.4f}, "
        f"M' {row['Mprime_same_truncation']:.4f}")
OUT["ci_truncation_ns16"] = rnd(dict(
    note="P = 0 sector; max_pairs = 8 is the full space.  'same truncation': "
         "excited level and vacuum in the same space; 'vacuum one pair fewer': "
         "vacuum in the space with one pair less (matched correlation)",
    rows=ci))

# ================================================================== scan
log("scan: g2 at (m0, eta) = (0.7, 1.3), N_s = 20, P = 0, both S sectors")
R = ring(20)
m0, eta = 0.7, 1.3
sb = sbar_closed(m0, eta)
scan = []
for g2 in (0.1, 0.2, 0.3, 0.5, 0.8, 1.1, 1.5):
    H = GFHamiltonian(R.sp, m0, g2, eta)
    w, v = R.sector(H, 0.0, 26)
    s0 = np.vdot(v[0], R.S @ v[0]).real
    wt = R.one_string_weights(H, v[0], w[0], v, 9)
    rows = []
    for e, x, ww in zip(w[1:], v[1:], wt[1:]):
        p = np.abs(x) ** 2
        rows.append((e - w[0], np.vdot(x, R.S @ x).real / s0, float(p @ R.nflip), ww))
    sm = [(e, ww) for e, l, f, ww in rows if l < -0.5 and f < 15]
    spl = [(e, ww) for e, l, f, ww in rows if l > 0.5 and f < 15]
    fv = [e for e, l, f, ww in rows if f >= 15]
    sx = float(np.real(np.vdot(v[0], R.sp.es[3] * v[0])))
    # short-distance profile of the two lowest levels: |chi(r)| of the exact
    # state and |phi(r)| of the two-kink model, each normalised to its largest
    a0 = 2 * ((R.ns // 2) // 2)
    prof = {}
    for nm, (e_lv, _), p_m in (("S_odd", sm[0], np.pi), ("S_even", spl[0], 0.0)):
        x = v[1 + [i for i, r_ in enumerate(rows) if r_[0] == e_lv][0]]
        chi = np.abs([np.vdot(x, R.string_op(a0, r, v[0])) for r in (1, 3, 5, 7, 9)])
        _, _, vm = two_kink(p_m, m0, eta, g2 * sb, nlev=1, vec=True)
        phi = np.abs(vm[:5, 0])
        prof[nm] = dict(chi_exact=chi / chi.max(), phi_model=phi / phi.max(),
                        r_peak_exact=int(1 + 2 * np.argmax(chi)),
                        r_peak_model=int(1 + 2 * np.argmax(phi)))
    mo = two_kink(np.pi, m0, eta, g2 * sb, nlev=4)
    me = two_kink(0.0, m0, eta, g2 * sb, nlev=4)
    scan.append(dict(
        g2=g2, sx=sx, two_M=2 * sm[0][0], M_plus_Mprime=sm[0][0] + spl[0][0],
        residual_lowest_S_odd=sm[0][0] - mo[0], residual_lowest_S_even=spl[0][0] - me[0],
        residual_over_g2sq_S_odd=(sm[0][0] - mo[0]) / g2 ** 2,
        residual_over_g2sq_S_even=(spl[0][0] - me[0]) / g2 ** 2,
        profile=prof,
        exact_S_odd=[e for e, _ in sm[:8]], w_one_string_S_odd=[x for _, x in sm[:8]],
        exact_S_even=[e for e, _ in spl[:8]], w_one_string_S_even=[x for _, x in spl[:8]],
        false_vacuum=fv[:1],
        model_dressed_S_odd=two_kink(np.pi, m0, eta, g2 * sb, nlev=4),
        model_dressed_S_even=two_kink(0.0, m0, eta, g2 * sb, nlev=4),
        model_bare_S_odd=two_kink(np.pi, m0, eta, g2, nlev=4),
        model_bare_S_even=two_kink(0.0, m0, eta, g2, nlev=4)))
    r_ = scan[-1]
    tw_o = [round(float(e), 4) for e, x in sm if x > 0.5][:3]
    tw_e = [round(float(e), 4) for e, x in spl if x > 0.5][:3]
    log(f"  g2={g2}: <sx> {sx:.4f}; S- one-string levels {tw_o} model "
        f"{np.round(r_['model_dressed_S_odd'][:3], 4)}; S+ {tw_e} "
        f"model {np.round(r_['model_dressed_S_even'][:3], 4)}; residual/g2^2 "
        f"{r_['residual_over_g2sq_S_odd']:+.4f} / {r_['residual_over_g2sq_S_even']:+.4f}; "
        f"r_peak exact {prof['S_odd']['r_peak_exact']}/{prof['S_even']['r_peak_exact']} "
        f"model {prof['S_odd']['r_peak_model']}/{prof['S_even']['r_peak_model']}")
OUT["g2_scan"] = rnd(dict(
    note="w_one_string is the weight of the level in the span of one string "
         "bilinear on the exact vacuum; levels with small weight above 2M "
         "(S even) or M + M' (S odd) are finite-volume two-meson levels; "
         "'false_vacuum' is the other-holonomy vacuum at about "
         "N_s g2 |<sx>|, a ring artifact",
    sbar=sb, rows=scan))

# ================================================================ outputs
with open("data/round3_two_body.json", "w") as f:
    json.dump(OUT, f, indent=1)
np.savez("data/round3_two_body.npz", **NPZ)
log("wrote data/round3_two_body.json, .npz")

# ================================================================= figure
import matplotlib                                              # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages           # noqa: E402

INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e6e5df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})

with PdfPages("data/round3_two_body.pdf") as pdf:
    # page 1: fine-zone band, five couplings
    fig, axs = plt.subplots(1, 5, figsize=(13, 2.9))
    pfine = np.linspace(0, np.pi, 61)
    for ax, (tag, (m0, g2, eta)) in zip(axs, COUPLINGS.items()):
        b = OUT["bands"][tag]
        sb = sbar_closed(m0, eta)
        md = [two_kink(np.pi - p, m0, eta, g2 * sb, nlev=1, rmax=121)[0] for p in pfine]
        ax.plot(pfine / np.pi, md, color=C1, lw=2, label="two-kink, dressed tension")
        ax.plot(pfine / np.pi, strong_coupling(pfine, m0, g2, eta), color=C2, lw=2,
                ls=(0, (4, 2)), label="strong coupling, 2nd order")
        ax.plot(np.array(b["p_fine"]) / np.pi, b["exact"], "o", ms=4.5, color=INK,
                mec="white", mew=0.6, label="exact, $N_s=20$")
        ax.set_title(f"{tag}  $(m_0,g^2,\\eta)$=({m0},{g2},{eta})", fontsize=8, color=INK)
        ax.set_xlabel("doubled-zone momentum $u/\\pi$")
        ax.grid(color=GRID, lw=0.5)
        ax.axvline(0.5, color=MUTED, lw=0.5, ls=":")
    axs[0].set_ylabel("gap above the vacuum")
    axs[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Single-meson band over the doubled zone: $M$ branch ($u<\\pi/2$) and "
                 "folded $M'$ branch ($u>\\pi/2$)", fontsize=9, color=INK)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # page 2: Bethe-Salpeter amplitudes at production
    ex = OUT["exact"]["production_ns20"]
    rs = np.array(ex["r"])
    pick = [lv for lv in ex["P0_levels"] if lv["w_one_string"] > 0.5][:6]
    fig, axs = plt.subplots(1, len(pick), figsize=(13, 2.7), sharey=True)
    for ax, lv in zip(axs, pick):
        chi = np.array(lv["chi_envelope"])
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.vlines(rs, 0, chi, color=C1, lw=2)
        ax.plot(rs, chi, "o", ms=4.5, color=C1, mec="white", mew=0.6)
        ax.set_title(f"$E$={lv['gap']:.4f}, $S$={lv['S']:+.0f}, radial nodes "
                     f"{lv['radial_nodes']}", fontsize=8, color=INK)
        ax.set_xlabel("string length with sign, $r$")
        ax.grid(color=GRID, lw=0.5)
    axs[0].set_ylabel("$\\chi(r)$ (envelope convention)")
    fig.suptitle("Relative wavefunction $\\chi(r)=\\langle n|c^\\dagger_a U c_{a+r}"
                 "|\\Omega\\rangle$ of the $P=0$ one-string levels, production "
                 "couplings, $N_s=20$", fontsize=9, color=INK)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # page 3: g2 scan, two panels (one per S sector), same axis
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    gs = np.linspace(0.03, 1.55, 60)
    m0, eta = 0.7, 1.3                 # the scan's couplings (page 1 reuses the names)
    sb = sbar_closed(m0, eta)
    for ax, key, p_m, ttl in ((axs[0], "S_odd", np.pi, "$S=-1$ (contains $M$)"),
                              (axs[1], "S_even", 0.0, "$S=+1$ (contains $M'$)")):
        tw = np.array([two_kink(p_m, m0, eta, g * sb, nlev=3, rmax=161) for g in gs])
        for n in range(3):
            ax.plot(gs, tw[:, n], color=C1, lw=2,
                    label="two-kink, dressed tension" if n == 0 else None)
        thr = [r_["two_M"] if key == "S_even" else r_["M_plus_Mprime"] for r_ in scan]
        ax.plot([r_["g2"] for r_ in scan], thr, color=MUTED, lw=1, ls=":",
                label="lowest two-meson threshold")
        for r_ in scan:
            ys = np.array(r_[f"exact_{key}"])
            ww = np.array(r_[f"w_one_string_{key}"])
            keep = ys < 7.2
            ys, ww = ys[keep], ww[keep]
            ax.plot([r_["g2"]] * int((ww > 0.5).sum()), ys[ww > 0.5], "o", ms=5, color=INK,
                    mec="white", mew=0.6,
                    label="exact, one-string weight > 0.5" if r_ is scan[0] else None)
            ax.plot([r_["g2"]] * int((ww <= 0.5).sum()), ys[ww <= 0.5], "o", ms=3.5,
                    mfc="white", mec=MUTED, mew=0.8,
                    label="exact, other levels" if r_ is scan[0] else None)
        ax.set_title(ttl, fontsize=8, color=INK)
        ax.set_xlabel("$g^2$ at $(m_0,\\eta)=(0.7,1.3)$")
        ax.grid(color=GRID, lw=0.5)
        ax.set_ylim(1.3, 7.2)
    axs[0].set_ylabel("gap above the vacuum, $P=0$")
    axs[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Confining tower against the string tension: exact levels and the "
                 "two-kink model", fontsize=9, color=INK)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
log("wrote data/round3_two_body.pdf")
