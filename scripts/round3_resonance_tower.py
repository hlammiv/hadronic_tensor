"""Round-3 analysis of REVIEW_ROUND2 "Still open" items 5, 7 and 17 at the
couplings of Chai et al., (m0, g2, eta) = (0.1, 0.4, 1.0).

  (a) item 5   pole versus the pi/2 crossing: how broad the resonance is, and
               an independent continuation of the round-2 pole
               (scripts/round2_resonance.py, data/round2_resonance.json).
  (b) item 7   "the tower" 0.859, 1.406, 1.941, ~2.44: quantum numbers,
               content and volume dependence of each level, and a
               quantitative test of the linear-confinement picture.
  (c) item 17  the bottom panel of paper/figures/factorization_cgkA.pdf with
               the refined dispersion (written to
               data/round3_factorization_cgkA.pdf, not installed).

Stages (all run by default; each is cheap except `levels`):

  levels  exact diagonalization of the P = 0 sector in the Gauss-law-resolved
          Q = 0 space (htensor/gf_engine.py) at N_s = 8..20, every level
          labelled by the reflection R and the shift symmetry S = T1 C
          relative to the vacuum (at P = 0 the S eigenvalue is what the paper
          calls C; construction copied from scripts/round2_mstar.py), with
          Hellmann-Feynman derivatives (dE/dm0, dE/dg2, dE/deta) and the
          residue of O = sum_b hop_b.  Cached in
          data/round3_resonance_tower.npz.  N_s = 22 is computed only with
          --ns22 and is otherwise read from the cache; there the reflection
          operator is not built (it needs the 2^N_s basis, 5 GB) and R is
          inferred from the residues of two probes of definite symmetry, a
          rule the script asserts against the exact R at every N_s <= 20.
  phase   Luscher phase of every (R, S) = (+, +) two-meson level between 2M
          and the first C-even inelastic thresholds (M + M'' = 2.800,
          2M' = 2.812), N_s = 14..24, with the round-2 dispersion (cosine
          series for E^2, J = 6).  The round-2 fits stopped at 2.265, the MM'
          threshold, which is C-odd and closed to this channel.
  pole    (i) the round-2 primary fit reproduced; (ii) its out-of-sample
          prediction for the levels above 2.265; (iii) parametrization-free
          continuations of cot(delta)/p in p^2: Thiele continued-fraction
          (Schlessinger point) interpolants through random subsets of the
          levels, and AAA rational approximants; (iv) one- and two-pole
          K-matrix fits to the extended level set.
  tower   identification table; string-length amplitudes
          <n| psi^dag U..U psi |0>; the static-charge potential; the weight
          of every P = 0 level in the span of one string bilinear acting on
          the exact vacuum, resolved in S and in the radial (Ritz) index;
          the two-body problem in the relative coordinate (two domain walls
          of the link variable with dispersion sqrt(m0^2 + eta^2 sin^2 k) on
          every staggered site, odd separations, string tension sigma; the
          model of scripts/round3_two_body.py), its Airy limit and the
          continuum Bohr-Sommerfeld rule of Fonseca and Zamolodchikov,
          Eqs. (2.5), (2.9), (2.10) of hep-th/0612304; Hellmann-Feynman
          derivatives.
  figure  data/round3_factorization_cgkA.pdf.

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_resonance_tower.py [--recompute] [--ns22]

Reads data/round2_resonance.npz (band levels of the round-2 dispersion),
data/factorization_cgkA.npz, data/fact_raw_ns{20,22,24}.npz and
data/quench_SE_curves.npz.  Writes data/round3_resonance_tower.{json,npz}
and data/round3_factorization_cgkA.pdf.  No pre-existing file is modified.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np                                              # noqa: E402
import scipy.sparse as sp                                       # noqa: E402
import scipy.sparse.linalg as spla                              # noqa: E402
from scipy.integrate import quad                                # noqa: E402
from scipy.optimize import brentq, least_squares, root          # noqa: E402
from scipy.sparse.csgraph import breadth_first_order            # noqa: E402
from scipy.special import ai_zeros                              # noqa: E402

M0, G2, ETA = 0.1, 0.4, 1.0
CACHE = "data/round3_resonance_tower.npz"
T0 = time.time()
OUT = {"couplings": dict(m0=M0, g2=G2, eta=ETA)}
RNG = np.random.default_rng(20261001)


def log(msg=""):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ======================================================================
# levels
# ======================================================================
class Ctx:
    """Q = 0 gauge-fixed sector with H, T2, the shift symmetry S = T1 C and
    the reflection R (same construction as scripts/round2_mstar.py)."""

    def __init__(self, ns, sym=True):
        from htensor import Z2Lattice
        from htensor.gf_engine import GFHamiltonian, GFSpace
        self.ns, self.nx = ns, ns // 2
        self.lat = Z2Lattice(ns, pbc=True)
        self.sp = s = GFSpace(self.lat)
        self.H = GFHamiltonian(s, M0, G2, ETA)
        dim = self.dim = s.dim
        Hh = sp.csr_matrix((dim, dim))
        for b in range(ns):
            I, J, sh, _ = s.bond_pairs(b)
            Mh = sp.coo_matrix((0.5 * sh.astype(float), (I, J)), shape=(dim, dim))
            Hh = Hh + (Mh + Mh.T).tocsr()
        self.Hhop = Hh.tocsr()                       # sum_b hop_b at eta = 1
        Jc = sp.csr_matrix((dim, dim), dtype=complex)
        for b in range(ns):
            I, J, _, sc = s.bond_pairs(b)
            Mc = sp.coo_matrix((0.5j * sc.astype(float), (I, J)), shape=(dim, dim))
            Jc = Jc + (Mc + Mc.conj().T).tocsr()
        self.Jcur = Jc.tocsr()                       # sum_b cur_b
        self.Hmat = (sp.diags(self.H.diag) + ETA * self.Hhop).tocsr()
        t, phi = s.translation()
        self.T2 = sp.coo_matrix((phi.astype(float), (t, np.arange(dim))),
                                shape=(dim, dim)).tocsr()
        self.d_m0 = -0.5 * s.stag_z.astype(float)
        self.d_g2 = 0.5 * s.e_sum.astype(float)
        self.R = None
        if sym:
            self.S = self._build_S()
            if sym != "S":
                self.R = self._build_R()
            else:
                # lean mode (N_s = 22): no reflection operator, which needs
                # the 2^N_s basis of gaugefixed.PhysicalBasis (5 GB peak).
                # R is inferred from two probes with definite symmetry:
                # sum_b hop_b is (R, S) = (+, +) and the uniform current
                # sum_b cur_b is (-, -); validated against the exact R
                # labels at N_s <= 20 (see compute_levels).
                pass

    def _build_S(self):
        s, ns, dim = self.sp, self.ns, self.dim
        mask = (1 << ns) - 1
        zc = (~s.z) & mask
        z2 = ((zc << 1) | (zc >> (ns - 1))) & mask       # z'_n = 1 - z_{n-1}
        h2 = ((1 - s.es[ns - 1]) // 2).astype(np.int64)  # e'_n = e_{n-1}
        t = s.lut[(z2 << 1) | h2]
        assert np.all(t >= 0), "S left the sector"
        P = sp.coo_matrix((np.ones(dim), (t, np.arange(dim))), shape=(dim, dim)).tocsr()
        Hh = self.Hhop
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
        assert abs(S @ self.Hmat - self.Hmat @ S).max() < 1e-10
        assert abs(S @ S - self.T2.T).max() < 1e-12
        return S

    def _build_R(self):
        from htensor.gaugefixed import PhysicalBasis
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

    def sector0(self, nlev, tol=1e-12):
        """Lowest nlev levels at P = 0, each labelled (gap, R, S) relative to
        the vacuum; degenerate clusters are resolved in (R, S)."""
        from htensor.gf_engine import _bloch_to_sector, _sector_hamiltonian
        Hk, _, idx = _sector_hamiltonian(self.sp, self.H, 0.0)
        if Hk.shape[0] <= 3000:
            w, v = np.linalg.eigh(Hk.toarray())
            w, v = w[:nlev], v[:, :nlev]
        else:
            w, v = spla.eigsh(Hk, k=nlev, which="SA", tol=tol, ncv=max(3 * nlev, 40))
            o = np.argsort(w)
            w, v = w[o], v[:, o]
        vecs = [_bloch_to_sector(self.sp, v[:, i], 0.0, idx) for i in range(len(w))]
        v0 = vecs[0]
        s0 = np.vdot(v0, self.S @ v0).real
        r0 = np.vdot(v0, self.R @ v0).real if self.R is not None else 1.0
        xh, xc = self.Hhop @ v0, self.Jcur @ v0
        lab, newv = [], []
        i = 0
        while i < len(w):
            j = i + 1
            while j < len(w) and w[j] - w[i] < 1e-7:
                j += 1
            blk = np.array(vecs[i:j]).T
            if j - i > 1:
                q, _ = np.linalg.qr(blk)
                A = 0.37 * (q.conj().T @ (self.S @ q)) / s0
                if self.R is not None:
                    A = A + q.conj().T @ (self.R @ q) / r0
                _, U = np.linalg.eigh(0.5 * (A + A.conj().T))
                blk = q @ U
            for m in range(j - i):
                x = blk[:, m]
                sv = float(np.vdot(x, self.S @ x).real / s0)
                ph, pc = abs(np.vdot(x, xh)) ** 2, abs(np.vdot(x, xc)) ** 2
                # probe-inferred reflection parity
                rp = (1.0 if ph > 1e-12 else -1.0) if sv > 0 else (-1.0 if pc > 1e-12 else 1.0)
                rv = float(np.vdot(x, self.R @ x).real / r0) if self.R is not None else rp
                lab.append((float(w[i + m] - w[0]), rv, sv, rp))
                newv.append(x)
            i = j
        return lab, newv

    def string_ket(self, a, r, v):
        """c^dag_a U c_{a+r} |v> (scripts/round3_two_body.py Ring.string_op):
        fermion moved from site a + r to site a, links between flipped."""
        sp_, ns = self.sp, self.ns
        b = a + r
        lo, hi = (a, b) if r > 0 else (b, a)
        assert 0 < lo < hi < ns, "string must not touch the seam"
        z = sp_.z
        ok = (((z >> a) & 1) == 0) & (((z >> b) & 1) == 1)
        between = sum(1 << n for n in range(lo + 1, hi))
        sign = 1.0 - 2.0 * (np.bitwise_count((z & between).astype(np.uint64)) & 1)
        tgt = sp_.lut[((z ^ ((1 << a) | (1 << b))) << 1) | sp_.h]
        ok &= tgt >= 0
        out = np.zeros(self.dim, dtype=complex)
        out[tgt[ok]] = sign[ok] * v[ok]
        return out

    def project0(self, v):
        out = np.zeros_like(v)
        cur = v.copy()
        for _ in range(self.nx):
            out += cur
            cur = self.sp.translate(cur)
        return out / self.nx

    def hf(self, v, v0):
        ev = lambda x, d: float(np.real(np.vdot(x, d * x)))         # noqa: E731
        hv = lambda x: float(np.real(np.vdot(x, self.Hhop @ x)))    # noqa: E731
        return (ev(v, self.d_m0) - ev(v0, self.d_m0),
                ev(v, self.d_g2) - ev(v0, self.d_g2), hv(v) - hv(v0))


def string_op(lat, n, length, kind):
    """psi^dag_n U ... U psi_{n+length} + h.c. ('hop') or its current-type
    quadrature ('cur'); scripts/round2_mstar.py string_op."""
    from htensor.pauli import pauli_sum
    qa, qb = lat.site_qubit(n), lat.site_qubit(n + length)
    assert n + length <= lat.ns - 1
    mid = {lat.site_qubit(m): "Z" for m in range(n + 1, n + length)}
    links = {lat.link_qubit(m): "Z" for m in range(n, n + length)}
    if kind == "hop":
        terms = [({qa: "X", qb: "X", **mid, **links}, 0.25),
                 ({qa: "Y", qb: "Y", **mid, **links}, 0.25)]
    else:
        terms = [({qa: "Y", qb: "X", **mid, **links}, 0.25),
                 ({qa: "X", qb: "Y", **mid, **links}, -0.25)]
    return pauli_sum(lat.n_qubits, terms)


NLEV = {8: 40, 10: 45, 12: 50, 14: 55, 16: 60, 18: 70, 20: 80, 22: 70}
STRING_NS = (16, 20)
POT_NS = (12, 16)


def compute_levels(ns):
    c = Ctx(ns, sym="S" if ns >= 22 else True)
    lab, vecs = c.sector0(NLEV[ns], tol=1e-10 if ns >= 22 else 1e-12)
    v0 = vecs[0]
    x = c.Hhop @ v0
    if c.R is not None:        # the probe-inferred R must agree with the exact one
        bad = [(g, r, rp) for g, r, s, rp in lab if abs(r - rp) > 1e-6 and g < 3.0]
        assert not bad, f"probe-inferred R disagrees with the exact R: {bad}"
    lab = [(g, r, s) for g, r, s, rp in lab]
    rows = []
    for (g, r, s), y in zip(lab, vecs):
        dm, dg, dh = c.hf(y, v0)
        rows.append((g, r, s, dm, dg, dh, abs(np.vdot(y, x)) ** 2))
    extra = {}
    if ns in STRING_NS:
        keep = [i for i, (g, r, s) in enumerate(lab) if g < 2.75]
        lens = np.arange(1, ns // 2 + 2)
        amp = np.zeros((2, len(lens), len(keep)))
        for a, kind in enumerate(("hop", "cur")):
            for b, ell in enumerate(lens):
                y = c.sp.apply(string_op(c.lat, 2, int(ell), kind), v0)
                for d, i in enumerate(keep):
                    z = np.vdot(vecs[i], y)
                    amp[a, b, d] = z.real if abs(z.real) >= abs(z.imag) else z.imag
        extra[f"string_amp_ns{ns}"] = amp
        extra[f"string_lev_ns{ns}"] = np.array(keep)
    if ns in POT_NS:
        # static Z2 charges at sites a and a + d: the links between them
        # carry the opposite Gauss-law sign, e_n -> -e_n, so the electric
        # term changes by -g2 e_n on those links.  Dynamical matter stays in
        # Q = 0.
        s_ = c.sp
        e0 = spla.eigsh(c.Hmat, k=1, which="SA", tol=1e-12)
        w0, vv = e0[0][0], e0[1][:, 0]
        sx = float((s_.es.astype(float) @ (np.abs(vv) ** 2)).mean())
        V = []
        for d in range(1, ns // 2 + 1):
            diag = c.H.diag.copy()
            for n in range(d):
                diag = diag - G2 * s_.es[n].astype(float)
            Hm = (sp.diags(diag) + ETA * c.Hhop).tocsr()
            V.append(spla.eigsh(Hm, k=1, which="SA", tol=1e-12)[0][0] - w0)
        extra[f"static_V_ns{ns}"] = np.array(V)
        extra[f"vac_sigmax_ns{ns}"] = np.array(sx)
    del c
    return np.array(rows), extra


OS_NS = (16, 18, 20)
OS_NRITZ = 4


def compute_onestring(ns):
    """Weight of every P = 0 level in the span of one string bilinear
    c^dag_a U c_{a+r} (a even, r odd, |r| <= rmax) acting on the exact
    vacuum, projected on P = 0 and on S = +-1, vacuum removed; and in each
    Rayleigh-Ritz vector of that span (radial index n = 1, 2, ...)."""
    c = Ctx(ns)
    lab, vecs = c.sector0(NLEV[ns])
    v0 = vecs[0]
    e0 = float(np.real(np.vdot(v0, c.Hmat @ v0)))
    s0 = float(np.vdot(v0, c.S @ v0).real)
    a0 = 2 * ((ns // 2) // 2)
    rmax = min(9, a0 - 1, ns - 1 - a0)
    rmax -= (rmax + 1) % 2
    rs = list(range(-rmax, rmax + 1, 2))
    B = np.array([c.project0(c.string_ket(a0, r, v0)) for r in rs])
    B = B - np.outer(B @ v0.conj(), v0)
    rows = np.zeros((len(lab), 4 + OS_NRITZ))
    ritz = np.full((2, 6), np.nan)
    chi = np.full((2, OS_NRITZ, len(rs)), np.nan)
    V = np.array(vecs)
    for a, sgn in enumerate((1.0, -1.0)):
        Bs = 0.5 * (B + sgn * np.array([c.S @ b for b in B]) / s0)
        G = Bs.conj() @ Bs.T
        Hm = Bs.conj() @ np.array([c.Hmat @ b for b in Bs]).T
        ev, U = np.linalg.eigh(0.5 * (G + G.conj().T))
        keep = ev > 1e-10 * ev.max()
        X = U[:, keep] / np.sqrt(ev[keep])
        A = X.conj().T @ Hm @ X
        w, Y = np.linalg.eigh(0.5 * (A + A.conj().T))
        Rz = (X @ Y).T @ Bs                       # orthonormal Ritz vectors (rows)
        ritz[a, :min(6, len(w))] = w[:6] - e0
        ov = np.abs(V.conj() @ Rz.T) ** 2         # (level, ritz)
        for n in range(min(OS_NRITZ, len(w))):
            x = np.array([np.vdot(c.string_ket(a0, r, v0), Rz[n]) for r in rs])
            x = x * np.exp(-1j * np.angle(x[np.argmax(np.abs(x))]))
            chi[a, n] = x.real
        for i, (g, r, sv, _) in enumerate(lab):
            if np.sign(sv) == sgn:
                rows[i, :3] = g, r, sv
                rows[i, 3] = ov[i].sum()
                rows[i, 4:4 + min(OS_NRITZ, len(w))] = ov[i, :OS_NRITZ]
    del c
    return rows, ritz, chi, np.array(rs)


def stage_onestring(cache):
    for ns in OS_NS:
        if f"os_ns{ns}" in cache and "--recompute" not in sys.argv:
            continue
        t = time.time()
        rows, ritz, chi, rs = compute_onestring(ns)
        cache[f"os_ns{ns}"], cache[f"os_ritz_ns{ns}"] = rows, ritz
        cache[f"os_chi_ns{ns}"], cache[f"os_r_ns{ns}"] = chi, rs
        log(f"one-string weights N_s = {ns} ({time.time() - t:.1f} s)")
        np.savez(CACHE, **cache)
    return cache


# ------------------------------------------------------ two-body lattice model
def eps_kink(k):
    return np.sqrt(M0 ** 2 + ETA ** 2 * np.sin(k) ** 2)


def two_kink(p, sigma, rmax=401, nlev=4, nq=16384):
    """Levels of H_p = eps(p/2 + q) + eps(p/2 - q) + sigma r on odd r >= 1,
    antisymmetric in the two domain walls (scripts/round3_two_body.py
    two_kink).  p = pi is the S-odd tower (M, M'', ...), p = 0 the S-even
    one (M', ...).  Returns levels, r, wavefunctions."""
    q = 2 * np.pi * np.arange(nq) / nq
    f = np.fft.fft(eps_kink(p / 2 + q) + eps_kink(p / 2 - q)).real / nq
    r = np.arange(1, rmax + 1, 2)
    K = f[np.abs(r[:, None] - r[None, :])] - f[r[:, None] + r[None, :]]
    w, v = np.linalg.eigh(K + np.diag(sigma * r))
    return w[:nlev], r, v[:, :nlev]


def sbar_numeric(N=400, ell=80):
    """sqrt |<prod_{m in I} s_m>|, s_m = (-1)^m (1 - 2 n_m), in the free
    staggered Dirac sea: the expectation of the link variable at g2 = 0."""
    n = np.arange(N)
    h = np.diag(M0 * (-1.0) ** n)
    for i in range(N):
        h[i, (i + 1) % N] = h[(i + 1) % N, i] = ETA / 2
    _, v = np.linalg.eigh(h)
    C = v[:, :N // 2] @ v[:, :N // 2].T
    idx = np.arange(1, ell + 1)
    return float(np.sqrt(abs(np.linalg.det(np.eye(ell) - 2 * C[np.ix_(idx, idx)]))))


def nodes(v, cut=0.02):
    v = np.asarray(v)
    v = v[np.abs(v) > cut * np.abs(v).max()]
    return int(np.sum(np.sign(v[1:]) != np.sign(v[:-1])))


def stage_levels():
    cache = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}
    want = [8, 10, 12, 14, 16, 18, 20] + ([22] if "--ns22" in sys.argv else [])
    for ns in want:
        if f"lev_ns{ns}" in cache and "--recompute" not in sys.argv:
            continue
        t = time.time()
        rows, extra = compute_levels(ns)
        cache[f"lev_ns{ns}"] = rows
        cache.update(extra)
        log(f"levels N_s = {ns}: {len(rows)} P = 0 levels up to {rows[-1, 0]:.3f} "
            f"({time.time() - t:.1f} s)")
        np.savez(CACHE, **cache)
    return cache


# ======================================================================
# dispersion and phases
# ======================================================================
band = np.load("data/round2_resonance.npz")["band"]
JD = 6
_A = np.cos(np.outer(band[:, 0], np.arange(JD + 1)) / 2)
_cc, *_ = np.linalg.lstsq(_A, band[:, 1] ** 2, rcond=None)


def E1(k):
    k = np.asarray(k)
    return np.sqrt(np.tensordot(
        np.cos(np.multiply.outer(k, np.arange(JD + 1)) / 2), _cc, axes=1))


E2 = lambda p: 2 * E1(p)                                        # noqa: E731
M = float(E1(0.0))
STH = 4 * M * M
fold = lambda x: (x + np.pi / 2) % np.pi - np.pi / 2            # noqa: E731
p_of = lambda e: brentq(lambda q: float(E2(q)) - e, 1e-9, np.pi)  # noqa: E731


def Kmat(p, t, npole, nbg):
    s = E2(p) ** 2
    x = s - STH
    k = sum(t[2 * i + 1] / (t[2 * i] - s) for i in range(npole))
    return k + sum(t[2 * npole + j] * x ** j for j in range(nbg))


def rho_inv(p, rel):
    return p * E2(p) if rel else p


def dmod(p, t, npole, nbg, rel=False):
    """tan(delta) = K(s) / p   (or K / (p E) with rel)."""
    return np.arctan2(Kmat(p, t, npole, nbg), rho_inv(p, rel)) % np.pi


def fit_K(p, d, npole, nbg, t0s, rel=False):
    best = None
    for t0 in t0s:
        try:
            r = least_squares(lambda t: fold(dmod(p, t, npole, nbg, rel) - d),
                              np.array(t0, float), xtol=1e-14, ftol=1e-14,
                              gtol=1e-14, max_nfev=20000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(np.sqrt(np.mean(best.fun ** 2))), float(np.abs(best.fun).max())


def level_rms(p, Lv, t, npole, nbg, rel, Ev):
    """rms of E_model - E over the levels: solve p L + 2 delta(p) = 0 mod
    2 pi next to each level."""
    out = []
    for p0, l, e in zip(p, Lv, Ev):
        h = lambda q: fold(dmod(q, t, npole, nbg, rel) + q * l / 2)   # noqa: E731
        qq = np.linspace(max(p0 - 0.08, 1e-4), min(p0 + 0.08, np.pi - 1e-4), 81)
        hh = np.array([h(q) for q in qq])
        cand = [brentq(h, qq[i], qq[i + 1]) for i in range(80)
                if hh[i] * hh[i + 1] < 0 and abs(hh[i] - hh[i + 1]) < 1.0]
        out.append(float(E2(min(cand, key=lambda q: abs(q - p0)))) - e if cand else np.nan)
    out = np.array(out)
    return float(np.sqrt(np.nanmean(out ** 2))), int(np.isnan(out).sum())


def poles_K(t, npole, nbg, rel=False):
    """Zeros of cot(delta) - i at Im p < 0, returned as complex energies."""
    def F(x):
        p = x[0] + 1j * x[1]
        z = rho_inv(p, rel) - 1j * Kmat(p, t, npole, nbg)
        return [z.real, z.imag]
    out = []
    for re0 in np.linspace(0.8, 2.9, 15):
        for im0 in (-0.02, -0.05, -0.1, -0.2, -0.4):
            s = root(F, [re0, im0], tol=1e-13)
            if s.success and -1.2 < s.x[1] < -1e-6 and 0.02 < s.x[0] < 3.1:
                Ep = complex(E2(s.x[0] + 1j * s.x[1]))
                if not any(abs(Ep - q) < 1e-6 for q in out):
                    out.append(Ep)
    return sorted(out, key=lambda z: z.real)


def crossing_K(t, npole, nbg, rel, lo, hi, target=np.pi / 2):
    g = lambda p: fold(dmod(p, t, npole, nbg, rel) - target)        # noqa: E731
    pp = np.linspace(p_of(lo), p_of(hi), 800)
    gg = g(pp)
    for j in np.flatnonzero((gg[:-1] < 0) & (gg[1:] > 0) & (np.abs(gg[:-1]) < 1)):
        pR = brentq(g, pp[j], pp[j + 1])
        h = 1e-4
        sl = (fold(dmod(pR + h, t, npole, nbg, rel) - dmod(pR - h, t, npole, nbg, rel))
              / (float(E2(pR + h)) - float(E2(pR - h))))
        return float(E2(pR)), float(sl)
    return np.nan, np.nan


def nearest(poles, z0):
    return min(poles, key=lambda z: abs(z - z0)) if poles else complex(np.nan, np.nan)


# ---------------------------------------------- parametrization-free tools
def thiele(x, f):
    """Thiele continued-fraction interpolant through (x_i, f_i) (the
    Schlessinger point method): returns a callable."""
    x = np.asarray(x, complex)
    n = len(x)
    phi = np.array(f, complex)
    a = np.zeros(n, complex)
    a[0] = phi[0]
    for k in range(1, n):
        phi[k:] = (x[k:] - x[k - 1]) / (phi[k:] - phi[k - 1])
        a[k] = phi[k]

    def C(z):
        v = a[n - 1]
        for k in range(n - 2, -1, -1):
            v = a[k] + (z - x[k]) / v
        return v
    return C


def pole_of_f(fq, p0):
    """Root of p f(p^2) = i (cot delta = i) near p0, Im p < 0."""
    def F(x):
        p = x[0] + 1j * x[1]
        z = p * fq(p * p) - 1j
        return [z.real, z.imag]
    best = None
    for dp in (0, 0.05, -0.05, 0.05j, -0.05j):
        q0 = p0 + dp
        s = root(F, [q0.real, q0.imag], tol=1e-12)
        if s.success and s.x[1] < -1e-4 and abs(complex(*s.x) - p0) < 0.5:
            pz = complex(*s.x)
            if best is None or abs(pz - p0) < abs(best - p0):
                best = pz
    return best


# ======================================================================
def main():
    cache = stage_levels()
    cache = stage_onestring(cache)
    lev = {int(k[6:]): cache[k] for k in cache if k.startswith("lev_ns")}
    log(f"dispersion: M = {M:.6f}, 2M = {2*M:.6f}, 2E(pi) = {float(E2(np.pi)):.4f}")

    # ------------------------------------------------ identification table
    def sector(ns, r, s, emax=2.9):
        a = lev[ns]
        m = (np.sign(a[:, 1]) == r) & (np.sign(a[:, 2]) == s) & (a[:, 0] < emax)
        return a[m]

    ident = {}
    vols = sorted(lev)
    for name, (r, s, j) in (("M", (-1, -1, 0)), ("Mprime", (1, 1, 1)),
                            ("Mdoubleprime", (-1, -1, 1))):
        rows = {ns: sector(ns, r, s)[j] for ns in vols}
        Ev = np.array([rows[ns][0] for ns in vols])
        d = np.abs(np.diff(Ev))
        ident[name] = dict(
            R=r, S=s, energies={str(ns): float(rows[ns][0]) for ns in vols},
            dE_dm0={str(ns): float(rows[ns][3]) for ns in vols},
            dE_dg2={str(ns): float(rows[ns][4]) for ns in vols},
            dE_deta={str(ns): float(rows[ns][5]) for ns in vols},
            residue_sum_hop={str(ns): float(rows[ns][6]) for ns in vols},
            successive_shifts=d.tolist(),
            decay_rate_per_Nx=[float(np.log(d[i] / d[i + 1])) for i in range(len(d) - 1)
                               if d[i + 1] > 1e-10])
        log(f"{name:13s} (R, S) = ({r:+d}, {s:+d}): " + ", ".join(
            f"{ns}: {rows[ns][0]:.5f}" for ns in vols))
        log(f"              |shift| between successive volumes: "
            + ", ".join(f"{x:.1e}" for x in d))
    big = max(vols)
    Mp = ident["Mprime"]["energies"][str(big)]
    Mpp = ident["Mdoubleprime"]["energies"][str(big)]
    thr = {"2M (C-even)": 2 * M, "M+M' (C-odd)": M + Mp, "3M (C-odd)": 3 * M,
           "M+M'' (C-even)": M + Mpp, "2M' (C-even)": 2 * Mp,
           "top of the MM band 2E(pi)": float(E2(np.pi))}
    OUT["identification"] = ident
    OUT["thresholds"] = thr
    log("thresholds: " + ", ".join(f"{k} {v:.4f}" for k, v in thr.items()))
    log(f"binding: M' = 2M - {2*M-Mp:.4f};  M'' = (M + M') - {M+Mp-Mpp:.4f};  "
        f"gaps M'-M = {Mp-M:.4f}, M''-M' = {Mpp-Mp:.4f}")
    # the mixed-symmetry levels
    mixed = {str(ns): [float(g) for g, r, s in lev[ns][:, :3]
                       if r * s < -0.5 and g < 2.9] for ns in vols}
    OUT["first_levels_with_R_neq_S"] = mixed
    # lowest (-,-) levels above M'': the MM' threshold level
    OUT["minus_minus_levels"] = {str(ns): sector(ns, -1, -1)[:, 0].tolist() for ns in vols}
    OUT["plus_plus_levels"] = {str(ns): sector(ns, 1, 1)[:, 0].tolist() for ns in vols}

    # ----------------------------------------------------------- phases
    rows = []
    src = {}
    for ns in (14, 16, 18, 20, 22):
        if ns in lev:
            a = sector(ns, 1, 1, emax=2.80)
            a = a[a[:, 0] > 2 * M + 1e-3]
            src[ns] = "ED with (R, S) labels (this script)"
        else:
            d = np.load(f"data/fact_raw_ns{ns}.npz")
            m = (d["res"] > 1e-9) & (d["dE"] > 2 * M + 1e-3)
            a = np.zeros((m.sum(), 7))
            a[:, 0], a[:, 6] = d["dE"][m], d["res"][m]
            a[:, 3:6] = np.nan
            src[ns] = f"data/fact_raw_ns{ns}.npz (nonzero residue of sum_b hop_b)"
        for r_ in a:
            rows.append((r_[0], ns, r_[6], r_[3], r_[4], r_[5]))
    d = np.load("data/fact_raw_ns24.npz")
    m = (d["res"] > 1e-9) & (d["dE"] > 2 * M + 1e-3)
    src[24] = "data/fact_raw_ns24.npz (nonzero residue of sum_b hop_b; 160 levels, up to 2.55)"
    for e, r_ in zip(d["dE"][m], d["res"][m]):
        rows.append((e, 24, r_, np.nan, np.nan, np.nan))
    rows = np.array(sorted(rows))
    Es, nss, res = rows[:, 0], rows[:, 1].astype(int), rows[:, 2]
    L = nss // 2
    pB = np.array([p_of(e) for e in Es])
    dB = (-pB * L / 2) % np.pi
    du = np.unwrap(dB, period=np.pi)
    OUT["phase_points"] = dict(
        source=src, E=Es.tolist(), ns=nss.tolist(), p=pB.tolist(),
        delta_mod_pi=dB.tolist(), delta_unwrapped=du.tolist(), residue=res.tolist(),
        dE_dm0=rows[:, 3].tolist(), dE_dg2=rows[:, 4].tolist(), dE_deta=rows[:, 5].tolist(),
        note="delta = -p N_x / 2 mod pi; E = 2 E(p) with the round-2 dispersion; "
             "unwrapped along E")
    log(f"phase: {len(Es)} (+,+) levels in (2M, 2.80), N_s = 14..24")
    log("   E        N_s  p       delta(unwrapped)  dE/dg2")
    for i in range(len(Es)):
        log(f"   {Es[i]:.5f}  {nss[i]:2d}  {pB[i]:.4f}  {du[i]:7.4f}   {rows[i, 4]:.2f}")

    # ------------------------------------------------------------- pole
    r2 = Es < 2.2651
    assert r2.sum() == 16
    one0 = [[4.5, 1.0, 1.0, 0.0], [4.5, 1.4, 0.2, -0.2]]
    tK, rmsK, mxK = fit_K(pB[r2], dB[r2], 1, 2, one0)
    pK = poles_K(tK, 1, 2)
    z0 = nearest(pK, 2.157 - 0.195j)
    ex, sl = crossing_K(tK, 1, 2, False, 1.95, 2.25)
    r2j = json.load(open("data/round2_resonance.json"))
    log(f"pole (i): K2s on the 16 round-2 levels: rms {rmsK:.4f}, crossing {ex:.4f}, "
        f"slope {sl:.3f}, pole {z0.real:.4f} {z0.imag:+.4f}i  "
        f"[round 2: {r2j['fits_B']['K2s']['pole_re']:.4f} "
        f"{r2j['fits_B']['K2s']['pole_im']:+.4f}i]")
    pz0 = None
    for re0 in np.linspace(1.2, 1.7, 11):                # p of the pole
        def G(x):
            z = complex(E2(x[0] + 1j * x[1])) - z0
            return [z.real, z.imag]
        s = root(G, [re0, -0.3], tol=1e-13)
        if s.success and s.x[1] < 0 and 0 < s.x[0] < np.pi:
            pz0 = complex(*s.x)
            break
    pole = dict(round2_reproduced=dict(theta=tK.tolist(), rms=rmsK, max=mxK, E_cross=ex,
                                       slope=sl, pole=[z0.real, z0.imag],
                                       p_pole=[pz0.real, pz0.imag]))
    # (ii) out-of-sample
    oos = []
    for i in np.flatnonzero(~r2 & (Es < 2.47)):
        dd = float(fold(dmod(pB[i], tK, 1, 2) - dB[i]))
        oos.append(dict(E=float(Es[i]), ns=int(nss[i]), delta=float(dB[i]), K2s_minus_data=dd))
        log(f"      out of sample E = {Es[i]:.4f} (N_s = {nss[i]}): K2s - data = {dd:+.4f} rad")
    pole["out_of_sample_K2s"] = oos

    # (iii) parametrization-free continuation of f(q) = cot(delta)/p, q = p^2
    spm = {}
    for tag, sel in (("16 levels, E < 2.265", r2), ("19 levels, E < 2.36", Es < 2.36)):
        q, f = pB[sel] ** 2, 1.0 / (np.tan(dB[sel]) * pB[sel])
        idx = np.arange(sel.sum())
        per = {}
        allz = []
        for npt in (5, 6, 7, 8, 9):
            zs = []
            for _ in range(1500):
                pick = np.sort(RNG.choice(idx, npt, replace=False))
                if q[pick].max() - q[pick].min() < 0.6 * (q.max() - q.min()):
                    continue                      # subset must span the window
                try:
                    with np.errstate(all="ignore"):
                        C = thiele(q[pick], f[pick])
                        pz = pole_of_f(C, pz0)
                except Exception:
                    pz = None
                if pz is not None:
                    ez = complex(E2(pz))
                    if abs(ez - z0) < 0.25:
                        zs.append(ez)
            zs = np.array(zs)
            per[str(npt)] = dict(
                n_subsets_with_pole=len(zs),
                re_median=float(np.median(zs.real)), im_median=float(np.median(zs.imag)),
                re_16_84=np.percentile(zs.real, [16, 84]).tolist(),
                im_16_84=np.percentile(zs.imag, [16, 84]).tolist())
            allz.append(zs)
            log(f"pole (iii) Thiele/SPM, {tag}, {npt}-point subsets ({len(zs)} with a pole): "
                f"Re {np.median(zs.real):.4f} [{np.percentile(zs.real,16):.4f}, "
                f"{np.percentile(zs.real,84):.4f}]  Im {np.median(zs.imag):.4f} "
                f"[{np.percentile(zs.imag,16):.4f}, {np.percentile(zs.imag,84):.4f}]")
        allz = np.concatenate(allz)
        per["all"] = dict(re_median=float(np.median(allz.real)),
                          im_median=float(np.median(allz.imag)),
                          re_16_84=np.percentile(allz.real, [16, 84]).tolist(),
                          im_16_84=np.percentile(allz.imag, [16, 84]).tolist(),
                          re_2p5_97p5=np.percentile(allz.real, [2.5, 97.5]).tolist(),
                          im_2p5_97p5=np.percentile(allz.imag, [2.5, 97.5]).tolist(),
                          n=len(allz))
        spm[tag] = per
        log(f"      all subset sizes: Re {per['all']['re_median']:.4f} "
            f"{np.round(per['all']['re_16_84'], 4)}, Im {per['all']['im_median']:.4f} "
            f"{np.round(per['all']['im_16_84'], 4)}; 95%: Re "
            f"{np.round(per['all']['re_2p5_97p5'], 4)}, Im {np.round(per['all']['im_2p5_97p5'], 4)}")
    pole["thiele_spm"] = spm
    aaa = {}
    try:
        from scipy.interpolate import AAA
        for tag, sel in (("16 levels, E < 2.265", r2), ("19 levels, E < 2.36", Es < 2.36)):
            q, f = pB[sel] ** 2, 1.0 / (np.tan(dB[sel]) * pB[sel])
            o = np.argsort(q)
            for rt in (1e-2, 3e-3, 1e-3, 3e-4):
                ap = AAA(q[o], f[o], rtol=rt)
                pz = pole_of_f(lambda z: ap(np.array([z]))[0], pz0)
                err = float(np.abs(ap(q[o]) - f[o]).max())
                ez = complex(E2(pz)) if pz is not None else complex(np.nan, np.nan)
                aaa[f"{tag}, rtol {rt:g}"] = dict(
                    n_support=int(len(ap.support_points)), max_abs_err_f=err,
                    pole=[ez.real, ez.imag])
                log(f"pole (iii) AAA, {tag}, rtol {rt:g}: {len(ap.support_points)} support "
                    f"points, max |f err| {err:.1e}, pole {ez.real:.4f} {ez.imag:+.4f}i")
    except Exception as exc:                                    # pragma: no cover
        log(f"AAA skipped: {exc}")
    pole["aaa"] = aaa

    # (iv) K-matrix fits to the extended level set
    ext = {}
    for emax in (2.36,):
        sel = Es < emax
        for nbg in (2, 3):
            for rel in (False, True):
                t0s = [[4.5, 1.0 * (2 if rel else 1), 1.0, 0.0, 0.0][:2 + nbg],
                       [4.52, 1.44 * (2 if rel else 1), 0.18, -0.23, 0.0][:2 + nbg]]
                t, rms, mx = fit_K(pB[sel], dB[sel], 1, nbg, t0s, rel)
                z = nearest(poles_K(t, 1, nbg, rel), z0)
                ec, sc = crossing_K(t, 1, nbg, rel, 1.95, 2.25)
                key = f"1 pole, bg {nbg}, {'1/(pE)' if rel else '1/p'}, E < {emax}"
                ext[key] = dict(nlev=int(sel.sum()), theta=t.tolist(), rms=rms, max=mx,
                                broad_pole=[z.real, z.imag], E_cross=ec, slope=sc)
                log(f"pole (iv) {key} ({sel.sum()} levels): rms {rms:.4f} max {mx:.4f}; "
                    f"crossing {ec:.4f} slope {sc:.3f}; pole {z.real:.4f} {z.imag:+.4f}i")
    two0 = [[4.5, 1.4, m2, g_, 0.2, -0.2, 0.0] for m2 in (6.2, 6.45)
            for g_ in (0.05, 0.5)]
    # level sets: all N_x >= 7; and, because the two N_x = 7, 8 levels next to
    # the narrow resonance do not lie on the curve of the larger volumes
    # (2.5333 at N_x = 7 against 2.5293 at N_x = 10: 0.22 rad apart), a set
    # that keeps only N_x >= 9 above 2.36
    bigv = (Es < 2.36) | (nss >= 18)
    for emax, vtag, vsel in ((2.60, "", Es < 9), (2.72, "", Es < 9),
                             (2.72, ", N_x >= 9 above 2.36", bigv)):
        sel = (Es < emax) & vsel
        for nbg in (2, 3):
            for rel in (False, True):
                t0s = [(np.array(t0[:4 + nbg]) * np.array(
                    [1, 2 if rel else 1, 1, 2.5 if rel else 1] + [1] * nbg)).tolist()
                    for t0 in two0]
                t, rms, mx = fit_K(pB[sel], dB[sel], 2, nbg, t0s, rel)
                pl = poles_K(t, 2, nbg, rel)
                zb, zn = nearest(pl, z0), nearest(pl, 2.50 - 0.045j)
                ec, sc = crossing_K(t, 2, nbg, rel, 1.95, 2.25)
                ec2, sc2 = crossing_K(t, 2, nbg, rel, 2.42, 2.60)
                rE, nbad = level_rms(pB[sel], L[sel], t, 2, nbg, rel, Es[sel])
                key = f"2 poles, bg {nbg}, {'1/(pE)' if rel else '1/p'}, E < {emax}{vtag}"
                ext[key] = dict(nlev=int(sel.sum()), theta=t.tolist(), rms=rms, max=mx,
                                rms_E=rE, broad_pole=[zb.real, zb.imag],
                                narrow_pole=[zn.real, zn.imag], E_cross=ec, slope=sc,
                                E_cross_3pi2=ec2, slope_3pi2=sc2,
                                all_poles=[[z.real, z.imag] for z in pl])
                log(f"pole (iv) {key} ({sel.sum()} levels): rms {rms:.4f} max {mx:.4f} "
                    f"rms_E {rE:.5f}; broad {zb.real:.4f} {zb.imag:+.4f}i; narrow "
                    f"{zn.real:.4f} {zn.imag:+.4f}i; delta = 3pi/2 at {ec2:.4f}, slope {sc2:.1f}")
    pole["extended_fits"] = ext

    def rng(keys, field, comp):
        v = [ext[k][field][comp] for k in keys]
        return [float(min(v)), float(max(v))]
    k1 = [k for k in ext if k.startswith("1 pole")]
    k2 = [k for k in ext if k.startswith("2 poles")]
    k2good = [k for k in k2 if "bg 3" in k or "bg 2" in k]
    summ = dict(
        round2=dict(E_R=r2j["summary"]["pole_re"]["primary"],
                    dE_R=r2j["summary"]["pole_re"]["all_dev"],
                    Gamma=r2j["summary"]["Gamma_pole"]["primary"],
                    dGamma=r2j["summary"]["Gamma_pole"]["all_dev"],
                    E_cross=r2j["summary"]["E_cross"]["primary"]),
        one_pole_extended=dict(re=rng(k1, "broad_pole", 0), im=rng(k1, "broad_pole", 1)),
        two_pole_extended=dict(re=rng(k2good, "broad_pole", 0), im=rng(k2good, "broad_pole", 1),
                               narrow_re=rng(k2good, "narrow_pole", 0),
                               narrow_im=rng(k2good, "narrow_pole", 1),
                               crossing=[float(min(ext[k]["E_cross"] for k in k2good)),
                                         float(max(ext[k]["E_cross"] for k in k2good))]))
    lo_re = min(summ["one_pole_extended"]["re"][0], summ["two_pole_extended"]["re"][0],
                spm["19 levels, E < 2.36"]["all"]["re_16_84"][0],
                spm["16 levels, E < 2.265"]["all"]["re_16_84"][0])
    hi_re = max(summ["one_pole_extended"]["re"][1], summ["two_pole_extended"]["re"][1],
                spm["19 levels, E < 2.36"]["all"]["re_16_84"][1],
                spm["16 levels, E < 2.265"]["all"]["re_16_84"][1])
    lo_im = min(summ["one_pole_extended"]["im"][0], summ["two_pole_extended"]["im"][0],
                spm["19 levels, E < 2.36"]["all"]["im_16_84"][0],
                spm["16 levels, E < 2.265"]["all"]["im_16_84"][0])
    hi_im = max(summ["one_pole_extended"]["im"][1], summ["two_pole_extended"]["im"][1],
                spm["19 levels, E < 2.36"]["all"]["im_16_84"][1],
                spm["16 levels, E < 2.265"]["all"]["im_16_84"][1])
    summ["envelope_all_methods"] = dict(re=[lo_re, hi_re], im=[lo_im, hi_im],
                                        Gamma=[-2 * hi_im, -2 * lo_im])
    ER, GAM = summ["round2"]["E_R"], summ["round2"]["Gamma"]
    nar = np.mean(summ["two_pole_extended"]["narrow_re"])
    summ["breadth"] = dict(
        Gamma_over_ER=GAM / ER, Gamma_over_ER_minus_2M=GAM / (ER - 2 * M),
        ImE_over_ER_minus_2M=(GAM / 2) / (ER - 2 * M),
        distance_to_threshold=ER - 2 * M,
        distance_to_narrow_pole_real=nar - ER,
        Gamma_over_Delta_threshold=GAM / (ER - 2 * M),
        Gamma_over_Delta_next_pole=GAM / (nar - ER),
        crossing_minus_pole_real=summ["round2"]["E_cross"] - ER,
        p_pole=[pz0.real, pz0.imag], Imp_over_Rep=-pz0.imag / pz0.real)
    pole["summary"] = summ
    OUT["pole"] = pole
    log(f"SUMMARY pole: round 2 {ER:.4f}({summ['round2']['dE_R']:.4f}) - i "
        f"{GAM/2:.4f}; envelope of the independent continuations: Re "
        f"[{lo_re:.4f}, {hi_re:.4f}], Im [{lo_im:.4f}, {hi_im:.4f}] "
        f"(Gamma [{-2*hi_im:.3f}, {-2*lo_im:.3f}])")
    b = summ["breadth"]
    log(f"breadth: Gamma/E_R = {b['Gamma_over_ER']:.3f}; Gamma/(E_R - 2M) = "
        f"{b['Gamma_over_ER_minus_2M']:.2f}; |Im E|/(E_R - 2M) = "
        f"{b['ImE_over_ER_minus_2M']:.2f}; Gamma/(distance to the narrow pole) = "
        f"{b['Gamma_over_Delta_next_pole']:.2f}; pole in p: {pz0.real:.3f} {pz0.imag:+.3f}i")
    log(f"narrow resonance: Re {summ['two_pole_extended']['narrow_re']}, "
        f"Im {summ['two_pole_extended']['narrow_im']}")

    # ------------------------------------------------------------ tower
    tower = {}
    nar = float(np.mean(summ["two_pole_extended"]["narrow_re"]))
    nar_G = float(-2 * np.mean(summ["two_pole_extended"]["narrow_im"]))
    # (1) the four energies of the removed sentence, and what sits at 2.44
    near = {}
    for ns in vols:
        a = lev[ns]
        m = (a[:, 0] > 2.38) & (a[:, 0] < 2.56)
        near[str(ns)] = [dict(E=float(g), R=int(np.sign(r)), S=int(np.sign(s_)))
                         for g, r, s_ in a[m, :3]]
        log(f"P = 0 levels in (2.38, 2.56), N_s = {ns}: " + ", ".join(
            f"{x['E']:.4f}({x['R']:+d},{x['S']:+d})" for x in near[str(ns)]))
    tower["levels_near_2p44"] = near
    seq_old = [M, Mp, Mpp, nar]
    g_old = np.diff(seq_old)
    seq_all = [M, Mp, Mpp, ER, nar]
    tower["sequence"] = dict(
        labels=["M (-,-) stable", "M' (+,+) stable, below 2M",
                "M'' (-,-) stable, below M + M'",
                "broad (+,+) resonance (Re of the pole)",
                "narrow (+,+) resonance (Re of the pole)"],
        E=seq_all, gaps=np.diff(seq_all).tolist(),
        without_broad=dict(E=seq_old, gaps=g_old.tolist(),
                           gap_ratio=float(g_old[0] / g_old[1])),
        S_odd=[M, Mpp], S_even=[Mp, ER, nar],
        narrow_width=nar_G)
    log(f"tower: M {M:.4f}, M' {Mp:.4f}, M'' {Mpp:.4f}, broad {ER:.4f}, narrow {nar:.4f} "
        f"(Gamma {nar_G:.3f}); gaps {np.round(np.diff(seq_all), 4)}; without the broad "
        f"resonance {np.round(g_old, 4)}")

    # (2) Hellmann-Feynman content (H is linear in the couplings)
    vir = {}
    for name, (r, s_, j) in (("M", (-1, -1, 0)), ("Mprime", (1, 1, 1)),
                             ("Mdoubleprime", (-1, -1, 1))):
        g, _, _, dm, dg, dh, _ = sector(big, r, s_)[j]
        vir[name] = dict(E=float(g), m0_dEdm0_over_E=float(M0 * dm / g),
                         g2_dEdg2_over_E=float(G2 * dg / g), eta_dEdeta_over_E=float(ETA * dh / g),
                         dE_dm0=float(dm), dE_dg2=float(dg), dE_deta=float(dh))
        log(f"Hellmann-Feynman {name:13s}: (dE/dm0, dE/dg2, dE/deta) = "
            f"({dm:.3f}, {dg:.3f}, {dh:.3f}); g2 dE/dg2 / E = {G2*dg/g:.3f}")
    vir["two_M_at_rest"] = {k: 2 * vir["M"][k] for k in ("dE_dm0", "dE_dg2", "dE_deta")}
    pp = sector(big, 1, 1, emax=2.75)
    vir["plus_plus_levels_largest_volume"] = [
        dict(E=float(r_[0]), dE_dm0=float(r_[3]), dE_dg2=float(r_[4]), dE_deta=float(r_[5]),
             residue=float(r_[6])) for r_ in pp[1:]]
    tower["hellmann_feynman"] = vir
    log(f"(+,+) levels at N_s = {big}: E, dE/dm0, dE/dg2, dE/deta "
        f"(two M at rest: {2*vir['M']['dE_dm0']:.2f}, {2*vir['M']['dE_dg2']:.2f}, "
        f"{2*vir['M']['dE_deta']:.2f})")
    for r_ in pp[1:]:
        log(f"      {r_[0]:.4f}  {r_[3]:.3f}  {r_[4]:.3f}  {r_[5]:.3f}")

    # (3) string-length amplitudes on the exact vacuum
    strings = {}
    for ns in STRING_NS:
        if f"string_amp_ns{ns}" not in cache:
            continue
        amp, keep = cache[f"string_amp_ns{ns}"], cache[f"string_lev_ns{ns}"]
        lens = np.arange(1, ns // 2 + 2)
        odd = lens % 2 == 1
        tab = []
        for d_, i in enumerate(keep):
            g, r, s_ = lev[ns][i, :3]
            if g < 1e-9 or r * s_ < 0:
                continue
            kind = 1 if r > 0 else 0          # (+,+): cur type; (-,-): hop type
            v = amp[kind, odd, d_]
            v = v * (-1.0) ** np.arange(len(v))            # remove the staggered sign
            sig = v[np.abs(v) > 0.10 * np.abs(v).max()]
            nch = int(np.sum(np.sign(sig[:-1]) != np.sign(sig[1:])))
            tab.append(dict(E=float(g), R=int(np.sign(r)), S=int(np.sign(s_)),
                            operator="cur" if kind else "hop",
                            lengths=lens[odd].tolist(), amplitude=v.tolist(),
                            sign_changes=nch, norm2=float((v ** 2).sum())))
        strings[str(ns)] = tab
    tower["string_amplitudes"] = strings

    # (4) one-string weights, resolved in S and in the Ritz (radial) index
    osum = {}
    for ns in OS_NS:
        rows_, ritz = cache[f"os_ns{ns}"], cache[f"os_ritz_ns{ns}"]
        chi_, rs_ = cache[f"os_chi_ns{ns}"], cache[f"os_r_ns{ns}"]
        per = {}
        for a, (sgn, sname) in enumerate(((1, "S_even"), (-1, "S_odd"))):
            m = (np.sign(rows_[:, 2]) == sgn) & (rows_[:, 0] > 1e-9)
            E_, R_ = rows_[m, 0], rows_[m, 1]
            ritzs = []
            for n in range(OS_NRITZ):
                w_ = rows_[m, 4 + n]
                if not np.isfinite(ritz[a, n]):
                    continue
                cap = float(w_.sum())
                cen = float((w_ * E_).sum() / cap)
                wid = float(np.sqrt((w_ * (E_ - cen) ** 2).sum() / cap))
                top = np.argsort(w_)[::-1][:6]
                top = top[np.argsort(E_[top])]
                pos_ = rs_ > 0
                env_ = chi_[a, n][pos_] * (-1.0) ** ((rs_[pos_] - 1) // 2)
                ritzs.append(dict(
                    n=n + 1, ritz_energy=float(ritz[a, n]), captured=cap,
                    centroid_of_captured=cen, rms_spread_of_captured=wid,
                    radial_nodes=min(nodes(env_), nodes(chi_[a, n][pos_])),
                    largest=[dict(E=float(E_[j]), R=int(np.sign(R_[j])), w=float(w_[j]))
                             for j in top if w_[j] > 0.02]))
                log(f"one string, N_s = {ns}, {sname}, Ritz n = {n+1}: E_Ritz "
                    f"{ritz[a, n]:.4f}, nodes {ritzs[-1]['radial_nodes']}, captured "
                    f"{cap:.3f} in {int(m.sum())} levels up to {E_.max():.2f}, centroid "
                    f"{cen:.4f}, rms spread {wid:.3f}; " + " ".join(
                        f"{x['E']:.3f}:{x['w']:.2f}" for x in ritzs[-1]["largest"]))
            per[sname] = dict(ritz=ritzs, levels=[
                dict(E=float(e), R=int(np.sign(r)), w_total=float(wt),
                     w_ritz=[float(x) for x in wr])
                for e, r, wt, wr in zip(E_, R_, rows_[m, 3], rows_[m, 4:]) if e < 2.9])
        osum[str(ns)] = per
    tower["one_string"] = osum

    # (5) static potential: Z2 charges at separation d, dynamical matter in Q = 0
    pot = {}
    for ns in POT_NS:
        if f"static_V_ns{ns}" in cache:
            V = cache[f"static_V_ns{ns}"]
            pot[str(ns)] = dict(V=V.tolist(), vac_sigma_x=float(cache[f"vac_sigmax_ns{ns}"]))
            log(f"static potential N_s = {ns}: V(d = 1..) = {np.round(V, 4)}; "
                f"<sigma^x>_vac = {float(cache[f'vac_sigmax_ns{ns}']):.4f}")
    Vb = np.array(pot[str(max(POT_NS))]["V"])
    sb = sbar_numeric()
    sb_closed = (M0 ** 2 / (M0 ** 2 + ETA ** 2)) ** 0.125
    sig_bare, sig_dr = G2, G2 * sb
    sig_static = float(0.25 * (Vb[2] - Vb[0] + Vb[3] - Vb[1]))
    pot["tension"] = dict(
        bare_g2=sig_bare, sbar_numeric=sb, sbar_closed=sb_closed, dressed_g2_sbar=sig_dr,
        g2_abs_sigma_x_exact_vacuum=float(G2 * abs(cache[f"vac_sigmax_ns{max(POT_NS)}"])),
        slope_odd_d_1_to_3=float((Vb[2] - Vb[0]) / 2), slope_even_d_2_to_4=float((Vb[3] - Vb[1]) / 2),
        slope_odd_d_3_to_5=float((Vb[4] - Vb[2]) / 2), slope_even_d_4_to_6=float((Vb[5] - Vb[3]) / 2),
        slope_odd_d_5_to_7=float((Vb[6] - Vb[4]) / 2), slope_even_d_6_to_8=float((Vb[7] - Vb[5]) / 2),
        static_slope_adopted=sig_static,
        saturation_odd_d=float(Vb[6]), saturation_even_d=float(Vb[7]),
        note="slopes per staggered link within one parity class of d; the two classes "
             "differ by a constant offset")
    tower["static_potential"] = pot
    t_ = pot["tension"]
    log(f"string tension per staggered link: bare g2 = {sig_bare}; g2 sbar = {sig_dr:.4f} "
        f"(sbar {sb:.4f}, closed form {sb_closed:.4f}); static slope d = 1->3: "
        f"{t_['slope_odd_d_1_to_3']:.4f}, 2->4: {t_['slope_even_d_2_to_4']:.4f}, 3->5: "
        f"{t_['slope_odd_d_3_to_5']:.4f}, 4->6: {t_['slope_even_d_4_to_6']:.4f}, 5->7: "
        f"{t_['slope_odd_d_5_to_7']:.4f}, 6->8: {t_['slope_even_d_6_to_8']:.4f}")

    # (6) the two-body problem
    obs = dict(S_odd=[M, Mpp, np.nan], S_even=[Mp, ER, nar])
    obs_cross = dict(S_odd=[M, Mpp, np.nan], S_even=[Mp, summ["round2"]["E_cross"], nar])
    aiz, aipz, _, _ = ai_zeros(3)
    models = dict(observed=dict(S_odd=[M, Mpp, None], S_even=[Mp, ER, nar],
                                note="S_even second and third entries are the real parts "
                                     "of the resonance poles; the third S-odd member is "
                                     "not identified"),
                  lambda_definition="lambda = sigma eta / m0^2 (Eq. (2.8) of "
                                    "hep-th/0612304 with f0 = sigma and c = eta)")

    def model_rows(sig):
        out = {}
        for pm, nm in ((np.pi, "S_odd"), (0.0, "S_even")):
            w, r, v = two_kink(pm, sig, nlev=3)
            out[nm] = dict(E=w.tolist(), mean_r=(r[:, None] * v ** 2).sum(0).tolist(),
                           nodes=[min(nodes(v[:, i]), nodes(v[:, i] * (-1.0) ** ((r - 1) // 2)))
                                  for i in range(3)])
        return out

    def dev(mr, ob):
        d = np.array([mr[k]["E"][i] - ob[k][i] for k in ("S_odd", "S_even") for i in range(3)])
        d = d[np.isfinite(d)]
        ref = np.array([ob[k][i] for k in ("S_odd", "S_even") for i in range(3)])
        ref = ref[np.isfinite(ref)]
        return d, d / ref

    for tag, sig in (("bare g2", sig_bare), ("g2 sbar", sig_dr), ("static slope", sig_static)):
        mr = model_rows(sig)
        d, dr = dev(mr, obs)
        sc = (sig ** 2 * ETA ** 2 / M0) ** (1 / 3)
        lam = sig * ETA / M0 ** 2

        def area(E):
            pm = np.sqrt((E / 2) ** 2 - M0 ** 2) / ETA
            return 2 / sig * quad(lambda q: E - 2 * np.sqrt(M0 ** 2 + ETA ** 2 * q * q),
                                  -pm, pm)[0]
        wkb = [float(brentq(lambda E: area(E) - 2 * np.pi * (N + 0.5), 2 * M0 + 1e-9, 30))
               for N in range(6)]
        models[tag] = dict(
            sigma=sig, lam=lam, two_kink=mr,
            two_kink_minus_observed=d.tolist(), relative=dr.tolist(),
            rms_abs=float(np.sqrt(np.mean(d ** 2))), rms_rel=float(np.sqrt(np.mean(dr ** 2))),
            max_abs=float(np.abs(d).max()),
            dE_dg2_model_first_order=dict(
                S_odd=[sb * x for x in mr["S_odd"]["mean_r"]],
                S_even=[sb * x for x in mr["S_even"]["mean_r"]]),
            airy=dict(S_odd=(2 * M0 + sc * (-aipz)).tolist(),
                      S_even=(2 * M0 + sc * (-aiz)).tolist(), scale=sc),
            continuum_bohr_sommerfeld=dict(S_odd=wkb[0::2], S_even=wkb[1::2]))
        log(f"two-body problem, sigma = {sig:.4f} ({tag}), lambda = {lam:.1f}:")
        log(f"      observed           S-odd {np.round(obs['S_odd'], 3)}   S-even "
            f"{np.round(obs['S_even'], 3)}")
        log(f"      two-kink lattice   S-odd {np.round(mr['S_odd']['E'], 3)}   S-even "
            f"{np.round(mr['S_even']['E'], 3)}   rms dev {models[tag]['rms_abs']:.3f} "
            f"({100*models[tag]['rms_rel']:.1f}%), max {models[tag]['max_abs']:.3f}; nodes "
            f"{mr['S_odd']['nodes']} {mr['S_even']['nodes']}; <r> "
            f"{np.round(mr['S_odd']['mean_r'], 2)} {np.round(mr['S_even']['mean_r'], 2)}")
        log(f"      Airy               S-odd {np.round(models[tag]['airy']['S_odd'], 3)}   "
            f"S-even {np.round(models[tag]['airy']['S_even'], 3)}")
        log(f"      continuum WKB      S-odd {np.round(wkb[0::2], 3)}   S-even "
            f"{np.round(wkb[1::2], 3)}")
    # one-parameter fits of the tension
    fitM = brentq(lambda sg: two_kink(np.pi, sg, nlev=1)[0][0] - M, 0.05, 0.8)
    mrM = model_rows(fitM)
    dM, _ = dev(mrM, obs)
    ls = least_squares(lambda x: dev(model_rows(x[0]), obs)[0], [sig_dr])
    mrL = model_rows(float(ls.x[0]))
    dL, dLr = dev(mrL, obs)
    lsx = least_squares(lambda x: dev(model_rows(x[0]), obs_cross)[0], [sig_dr])
    models["fit_sigma_to_M"] = dict(sigma=float(fitM), two_kink=mrM,
                                    two_kink_minus_observed=dM.tolist())
    models["fit_sigma_least_squares"] = dict(
        sigma=float(ls.x[0]), two_kink=mrL, two_kink_minus_observed=dL.tolist(),
        rms_abs=float(np.sqrt(np.mean(dL ** 2))), rms_rel=float(np.sqrt(np.mean(dLr ** 2))),
        sigma_if_crossing_used_for_broad=float(lsx.x[0]))
    log(f"tension fitted to M alone: {fitM:.4f} -> S-odd {np.round(mrM['S_odd']['E'], 3)}, "
        f"S-even {np.round(mrM['S_even']['E'], 3)}")
    log(f"tension fitted to the five levels: {ls.x[0]:.4f} -> S-odd "
        f"{np.round(mrL['S_odd']['E'], 3)}, S-even {np.round(mrL['S_even']['E'], 3)}, rms dev "
        f"{models['fit_sigma_least_squares']['rms_abs']:.3f} "
        f"({100*models['fit_sigma_least_squares']['rms_rel']:.1f}%)")
    # gap pattern: Airy and continuum predictions for the ratio of successive gaps
    zalt = np.sort(np.concatenate([-aiz, -aipz]))
    models["gap_ratio_first_over_second"] = dict(
        observed_M_Mprime_Mdoubleprime=float((Mp - M) / (Mpp - Mp)),
        airy_alternating=float((zalt[1] - zalt[0]) / (zalt[2] - zalt[1])),
        massless_string=float((np.sqrt(1.5) - np.sqrt(0.5)) / (np.sqrt(2.5) - np.sqrt(1.5))),
        two_kink_g2_sbar=float(
            (models["g2 sbar"]["two_kink"]["S_even"]["E"][0] - models["g2 sbar"]["two_kink"]["S_odd"]["E"][0])
            / (models["g2 sbar"]["two_kink"]["S_odd"]["E"][1] - models["g2 sbar"]["two_kink"]["S_even"]["E"][0])))
    log(f"first gap / second gap: observed {(Mp-M)/(Mpp-Mp):.3f}; Airy "
        f"{models['gap_ratio_first_over_second']['airy_alternating']:.3f}; massless string "
        f"{models['gap_ratio_first_over_second']['massless_string']:.3f}; two-kink (g2 sbar) "
        f"{models['gap_ratio_first_over_second']['two_kink_g2_sbar']:.3f}")
    tower["models"] = models

    # (7) the C-odd channel above M + M': level count against free M M' pairs
    codd = {}
    for ns in (14, 16, 18, 20):
        d_ = np.load(f"data/deep_levels_cgkinA_ns{ns}.npz")
        g_, ph_ = d_["gaps"], d_["phases"]
        free = [M + Mp]
        for j in range(1, ns // 4 + 1):
            k = 2 * np.pi * j / (ns // 2)
            if abs(k - np.pi) < 1e-9:
                continue
            e = np.sort(g_[np.abs(ph_ - k) < 1e-6])
            free.append(float(e[0] + e[1]))
        ex = sector(ns, -1, -1)[:, 0]
        ex = ex[ex > Mpp + 1e-3]
        codd[str(ns)] = dict(free_M_Mprime=[x for x in free if x < 3 * M],
                             exact_minus_minus=[float(x) for x in ex if x < 3 * M])
        log(f"(-,-) above M'' and below 3M = {3*M:.3f}, N_s = {ns}: exact "
            f"{np.round(codd[str(ns)]['exact_minus_minus'], 4)}; free M M' "
            f"{np.round(codd[str(ns)]['free_M_Mprime'], 4)}")
    tower["C_odd_channel"] = codd
    OUT["tower"] = tower

    # ----------------------------------------------------------- figure
    fig_out = make_figure(Es, nss, res, pB, dB, tK, ext, ER, GAM, summ["round2"]["E_cross"])
    OUT["figure"] = fig_out

    with open("data/round3_resonance_tower.json", "w") as fh:
        json.dump(OUT, fh, indent=1, default=float)
    log("wrote data/round3_resonance_tower.json")


def make_figure(Es, nss, res, pB, dB, tK, ext, ER, GAM, EX):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import UnivariateSpline
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from paper_style import OI, MARKERS

    L = nss // 2
    c = np.load("data/factorization_cgkA.npz")
    XMAX = 2.37
    old = Es < 2.2651                   # the 16 round-2 levels
    new = (Es > 2.2651) & (Es < XMAX - 0.02)
    shown_lv = old | new
    # refined density of states: dispersion B and the K-matrix slope.
    # (a) K2s fitted to the 16 levels (round 2); (b) the one-pole fit with a
    # quadratic background to the 19 levels below 2.36, used for the plot
    h = 1e-5
    t3 = np.array(ext["1 pole, bg 3, 1/p, E < 2.36"]["theta"])

    def rho_of(t, nbg):
        dpdE = np.array([2 * h / (float(E2(q + h)) - float(E2(q - h))) for q in pB])
        dddE = np.array([fold(dmod(q + h, t, 1, nbg) - dmod(q - h, t, 1, nbg))
                         / (float(E2(q + h)) - float(E2(q - h))) for q in pB])
        return L * dpdE / (2 * np.pi) + dddE / np.pi
    F2a = res * rho_of(tK, 2) / L
    F2b = res * rho_of(t3, 3) / L
    # cached values for the 16 old levels, matched by energy
    F2c = np.full(len(Es), np.nan)
    for i in np.flatnonzero(old):
        j = int(np.argmin(np.abs(c["E"] - Es[i])))
        assert abs(c["E"][j] - Es[i]) < 1e-6
        assert abs(c["res"][j] / res[i] - 1) < 1e-6
        F2c[i] = c["F2"][j]

    def scatter(F, m, deg=4, rel=True):
        o = np.argsort(Es[m])
        x, y = Es[m][o], F[m][o]
        r = (y - np.polyval(np.polyfit(x - 2.0, y, deg), x - 2.0)) / (y if rel else y.max())
        return float(np.sqrt(np.mean(r ** 2))), float(np.abs(r).max())
    out = dict(
        scatter_cached_16=scatter(F2c, old), scatter_refined_K2s_16=scatter(F2a, old),
        scatter_refined_plotted_16=scatter(F2b, old),
        scatter_refined_plotted_19=scatter(F2b, shown_lv),
        scatter_refined_plotted_19_degree6=scatter(F2b, shown_lv, 6),
        scatter_refined_plotted_16_degree6=scatter(F2b, old, 6),
        scatter_cached_16_degree6=scatter(F2c, old, 6),
        scatter_over_peak_cached_16=scatter(F2c, old, 4, False),
        scatter_over_peak_refined_K2s_16=scatter(F2a, old, 4, False),
        scatter_over_peak_refined_plotted_16=scatter(F2b, old, 4, False),
        scatter_over_peak_refined_plotted_19_degree6=scatter(F2b, shown_lv, 6, False),
        ratio_refined_over_cached=dict(min=float((F2b / F2c)[old].min()),
                                       max=float((F2b / F2c)[old].max())),
        note="rms and max of the relative residual of the markers about a quartic in E; "
             "'plotted' uses the slope of the one-pole fit with quadratic background "
             "to the 19 levels below 2.36")
    log(f"figure: marker scatter about a quartic, rms (max): cached "
        f"{out['scatter_cached_16'][0]:.3f} ({out['scatter_cached_16'][1]:.3f}); refined, "
        f"K2s slope, 16 levels {out['scatter_refined_K2s_16'][0]:.3f} "
        f"({out['scatter_refined_K2s_16'][1]:.3f}); refined as plotted, 16 levels "
        f"{out['scatter_refined_plotted_16'][0]:.3f} ({out['scatter_refined_plotted_16'][1]:.3f}), "
        f"19 levels {out['scatter_refined_plotted_19'][0]:.3f} "
        f"({out['scatter_refined_plotted_19'][1]:.3f}); sextic: cached 16 "
        f"{out['scatter_cached_16_degree6'][0]:.3f}, refined 16 "
        f"{out['scatter_refined_plotted_16_degree6'][0]:.3f}, refined 19 "
        f"{out['scatter_refined_plotted_19_degree6'][0]:.3f}; in units of the peak "
        f"height (quartic, 16): cached {out['scatter_over_peak_cached_16'][0]:.3f}, refined "
        f"{out['scatter_over_peak_refined_K2s_16'][0]:.3f}; (sextic, 19) "
        f"{out['scatter_over_peak_refined_plotted_19_degree6'][0]:.3f}")

    ER_, G_ = round(ER, 3), round(GAM, 3)
    ee = np.linspace(1.72, XMAX, 340)
    sig = 0.10
    shown = sorted(set(nss[shown_lv]))
    style = {v: (OI[i], MARKERS[i]) for i, v in enumerate(shown)}
    fig, (axd, ax) = plt.subplots(2, 1, sharex=True, figsize=(3.6, 4.3),
                                  constrained_layout=True, height_ratios=[1.0, 1.15])
    for a_ in (axd, ax):
        a_.axvspan(ER_ - G_ / 2, ER_ + G_ / 2, color="0.93", zorder=0)
        a_.axvline(ER_, ls=":", color="0.55", lw=0.9)
    # top: phase and the fit
    pe = np.array([p_of(e) for e in ee])
    dfit = np.unwrap(dmod(pe, t3, 1, 3), period=np.pi)
    axd.plot(ee, dfit, "-", color="0.35", lw=1.2, zorder=2)
    for v in shown:
        cc_, mk = style[v]
        m = (nss == v) & shown_lv
        axd.plot(Es[m], dB[m], mk, color=cc_, ms=5, lw=0, label=f"$N_x={v//2}$", zorder=6)
    axd.axhline(np.pi / 2, color="0.7", lw=0.6, ls=":")
    axd.text(1.735, np.pi / 2 + 0.07, r"$\pi/2$", fontsize=7, color="0.4")
    axd.set_ylabel(r"elastic phase shift $\delta(E)$")
    axd.set_ylim(0.99, 2.62)
    axd.legend(fontsize=6.2, ncol=3, loc="upper left", framealpha=0.9,
               columnspacing=0.7, handletextpad=0.35)
    # bottom
    curves = []
    for v in (20, 22, 24):
        dr = np.load(f"data/fact_raw_ns{v}.npz")
        el = dr["dE"] > 1.70
        rr, de = dr["res"][el], dr["dE"][el]
        curves.append(np.array([(rr * np.exp(-((de - e) ** 2) / (2 * sig ** 2))).sum()
                      / (np.sqrt(2 * np.pi) * sig) / (v // 2) for e in ee]))
    cv = np.array(curves)
    o = np.argsort(Es[shown_lv])
    xs, ys = Es[shown_lv][o], F2b[shown_lv][o]
    spl = UnivariateSpline(xs, ys, s=len(xs) * (0.03 * ys.max()) ** 2)
    ei = ee[(ee >= xs.min()) & (ee <= xs.max())]
    ax.plot(ei, spl(ei), "-", color="0.6", lw=0.8, zorder=2)
    ax.fill_between(ee, cv.min(0), cv.max(0), color="0.78", lw=0, zorder=1)
    ax.plot(ee, cv.mean(0), "-", color="0.35", lw=1.2, zorder=3, label=r"ED, $\sigma_E{=}0.10$")
    q = np.load("data/quench_SE_curves.npz")
    eq = ee[ee <= q["E"].max()]
    ax.plot(eq, np.interp(eq, q["E"], q["S10"]), "-", color=OI[0], lw=1.4, zorder=4,
            label=r"real time, $\sigma_E{=}0.10$")
    ax.plot(eq, np.interp(eq, q["E"], q["S05"]), "--", color=OI[0], lw=1.4, zorder=5,
            label=r"real time, $\sigma_E{=}0.05$")
    for v in shown:
        cc_, mk = style[v]
        m = (nss == v) & shown_lv
        ax.plot(Es[m], F2b[m], mk, color=cc_, ms=5, lw=0, zorder=6)
    ax.annotate(r"$E_R$", xy=(ER_, 0.0026), xytext=(ER_ + 0.012, 0.0018), fontsize=7.5,
                color="0.35", ha="left", va="bottom")
    ax.set_xlabel("$E$ (two-meson energy)")
    ax.set_ylabel(r"spectral density $\,|\langle n|O|0\rangle|^2\rho/N_x$")
    ax.set_xlim(1.72, XMAX)
    ax.set_ylim(0, 0.049)
    ax.legend(fontsize=6.2, loc="upper left", framealpha=0.9)
    fig.savefig("data/round3_factorization_cgkA.pdf", dpi=200)
    log(f"wrote data/round3_factorization_cgkA.pdf (band {ER_} +- {G_}/2 = "
        f"[{ER_-G_/2:.3f}, {ER_+G_/2:.3f}], axis to {XMAX})")
    # line-shape numbers with the refined markers
    out.update(band=[ER_ - G_ / 2, ER_ + G_ / 2], xmax=XMAX,
               peak_refined_marker=float(Es[shown_lv][np.argmax(F2b[shown_lv])]),
               peak_interpolant=float(ei[np.argmax(spl(ei))]),
               peak_height_interpolant=float(spl(ei).max()),
               peak_smeared_ED=float(ee[np.argmax(cv.mean(0))]),
               n_levels_plotted=int(shown_lv.sum()),
               realtime_curves_end_at=float(q["E"].max()))
    out["points"] = dict(E=Es.tolist(), ns=nss.tolist(), residue=res.tolist(),
                         F2_refined_plotted=F2b.tolist(), F2_refined_K2s=F2a.tolist(),
                         F2_cached=[None if np.isnan(x) else float(x) for x in F2c],
                         plotted=shown_lv.tolist())
    return out


if __name__ == "__main__":
    main()
