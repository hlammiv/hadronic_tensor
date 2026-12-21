"""Round-3 verifier: independent check of findings/symmetries.md and
findings/two_body.md.  Nothing is imported from htensor/ or from the scripts
under review; every operator is rebuilt from the Hamiltonian in the paper.

Parts (select with argv, default all):
  A  full 2^(2 N_s) space by bit arithmetic on random vectors, N_s = 4, 6, 12
     (links stored in the sigma^z basis here): S, R, T2 closed forms,
     fermionic T1, algebra, Gauss operators, currents.
  B  Q = 0 physical sector, own enumeration (links in the sigma^x basis),
     N_s = 10, 14, 18, 20: quantum numbers, doubled zone, matrix elements,
     Bethe-Salpeter amplitudes and node counts, k = pi doublets (N_s = 8).
  C  Trotter step against S, R, RS, T2 at N_s = 10 and 12.
  D  same-shot readout: 1+1D at N_s = 8 (random vectors, operator identities)
     and a 2 x 2 plaquette with Z_3 links and a Jordan-Wigner snake.
  E  two-body model from its formula; sbar by determinant; strong-coupling
     band at N_s = 10; comparison with exact levels of part B.

  OMP_NUM_THREADS=4 .venv/bin/python scripts/round3_verify_derivation.py A B C D E
  ... A A=12        adds the 2^24 full space (about 7 min, 3 GB, one thread)
  ... B B20         adds N_s = 20 to part B (about 2 min)
  VERIFY_OUT=<file> redirects the JSON (used to run A=12 and B20 side by side;
  their results were merged into the main file afterwards).
Output: data/round3_verify_derivation.json
Companion: scripts/round3_verify_extra.py -> data/round3_verify_extra.json
"""
import json
import os
import sys
import time
from itertools import combinations

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np                     # noqa: E402
import scipy.linalg as sla             # noqa: E402
import scipy.sparse as sp              # noqa: E402
import scipy.sparse.linalg as spla     # noqa: E402

M0, G2, ETA = 0.7, 1.1, 1.3
T0 = time.time()
OUTF = os.environ.get("VERIFY_OUT", "data/round3_verify_derivation.json")
OUT = {}
if os.path.exists(OUTF):
    OUT = json.load(open(OUTF))


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save():
    json.dump(OUT, open(OUTF, "w"), indent=1, default=float)


# =====================================================================
# Part A.  Full space, bit arithmetic.  Qubit 2n = matter n (bit 1 =
# occupied, Z = -1); qubit 2n+1 = link (n, n+1) in the sigma^z basis
# (bit 1 = sigma^z = -1; sigma^x flips the bit).
# =====================================================================
class Full:
    def __init__(self, ns, m0=M0, g2=G2, eta=ETA):
        self.ns, self.m0, self.g2, self.eta = ns, m0, g2, eta
        self.nq = 2 * ns
        self.dim = 1 << self.nq
        self.idx = np.arange(self.dim, dtype=np.int64)
        self.nu = 1 if ns % 4 == 0 else 0
        self.mmask = sum(1 << (2 * n) for n in range(ns))
        self._occ = [((self.idx >> (2 * n)) & 1).astype(np.int8) for n in range(ns)]
        self.nf = np.zeros(self.dim, dtype=np.int16)
        for o in self._occ:
            self.nf += o

    def mb(self, n):
        return 1 << (2 * (n % self.ns))

    def lb(self, n):
        return 1 << (2 * (n % self.ns) + 1)

    def occ(self, n):
        return self._occ[n % self.ns]

    def zl(self, n):                       # sigma^z eigenvalue of link n
        return 1 - 2 * ((self.idx >> (2 * (n % self.ns) + 1)) & 1)

    def Z(self, n):
        return 1 - 2 * self.occ(n).astype(np.int64)

    # ---- Hamiltonian pieces
    def hop(self, v, b, form, coef=1.0, current=False):
        """(eta/2)(a^dag_b a_{b+1} + h.c.) sigma^z_b, or the bond current
        (eta/2) i (a^dag_b a_{b+1} - h.c.) sigma^z_b."""
        ns = self.ns
        oa, ob = self.occ(b), self.occ(b + 1)
        differ = (oa != ob)
        amp = differ * self.zl(b) * (self.eta / 2) * coef
        if (b % ns) == ns - 1:
            if form == "jw":
                s = np.ones(self.dim, dtype=np.int64)
                for m in range(1, ns - 1):
                    s = s * self.Z(m)
                amp = amp * s
            else:
                amp = amp * (-1) ** (ns // 2 + 1)
        if current:
            # i (a^dag_b a_{b+1} - a^dag_{b+1} a_b): acting on a state with
            # (occ_b, occ_{b+1}) = (0,1) gives +i, on (1,0) gives -i.
            amp = amp * 1j * np.where(ob == 1, 1, -1)
        src = self.idx ^ (self.mb(b) | self.mb(b + 1))
        # out[src(i)] += amp(i) v(i)  <=>  out[j] = amp(src(j)) v(src(j))
        return (amp * v)[src]

    def H(self, v, form="loc", m0=None):
        m0 = self.m0 if m0 is None else m0
        ns = self.ns
        d = np.zeros(self.dim)
        for n in range(ns):
            d += -0.5 * m0 * (-1) ** n * self.Z(n)
        out = d * v
        for n in range(ns):
            out = out + 0.5 * self.g2 * v[self.idx ^ self.lb(n)]
            out = out + self.hop(v, n, form)
        return out

    def G(self, v, n):
        return ((-1) ** (n % self.ns if self.ns % 2 == 0 else n) * self.Z(n)) * v[self.idx ^ (self.lb(n - 1) | self.lb(n))] \
            if True else None

    def J0(self, v, n):
        return (0.5 * ((-1) ** (n % self.ns) - self.Z(n))) * v

    def J1(self, v, b, form="loc"):
        return self.hop(v, b, form, current=True)

    def proj_phys(self, v, sign=+1):
        for n in range(self.ns):
            v = 0.5 * (v + sign * self.G(v, n))
        return v

    # ---- relabelings.  A relabeling pi sends the content of qubit q to
    # qubit pi(q):  (P v)[j] = v[i], with bit_q(i) = bit_{pi(q)}(j).
    def relabel(self, v, pi, inverse=False):
        key = (tuple(pi), inverse)
        if not hasattr(self, "_rc"):
            self._rc = {}
        if key not in self._rc:
            src = np.zeros(self.dim, dtype=np.int64)
            for q in range(self.nq):
                if not inverse:
                    src |= ((self.idx >> pi[q]) & 1) << q
                else:
                    src |= ((self.idx >> q) & 1) << pi[q]
            self._rc[key] = src
        return v[self._rc[key]]

    def pi_shift(self, k):
        return [(q + 2 * k) % self.nq for q in range(self.nq)]

    def pi_refl(self):
        ns = self.ns
        pi = [0] * self.nq
        for n in range(ns):
            pi[2 * n] = 2 * ((-n) % ns)
            pi[2 * n + 1] = 2 * ((-n - 1) % ns) + 1
        return pi

    def Xall(self, v):
        return v[self.idx ^ self.mmask]

    def S(self, v, with_z0=None):
        z = self.nu if with_z0 is None else with_z0
        w = self.relabel(self.Xall(v), self.pi_shift(1))
        return (self.Z(0) * w) if z else w

    def Sinv(self, v):
        w = (self.Z(0) * v) if self.nu else v
        return self.Xall(self.relabel(w, self.pi_shift(1), inverse=True))

    def R(self, v):
        w = self.relabel(v, self.pi_refl())
        return (self.Z(0) * w) if self.nu else w

    def T2(self, v):
        w = self.relabel(v, self.pi_shift(2))
        if self.nu:
            s = -np.ones(self.dim, dtype=np.int64)
            for n in range(2, self.ns):
                s = s * self.Z(n)
            w = s * w
        return w

    def T1f(self, v):                     # fermionic one-site shift
        sgn = np.where((self.occ(self.ns - 1) == 1) & ((self.nf - 1) % 2 == 1), -1, 1)
        return self.relabel(sgn * v, self.pi_shift(1))

    def Q(self, v):
        q = np.zeros(self.dim)
        for n in range(self.ns):
            q += 0.5 * ((-1) ** n - self.Z(n))
        return q * v


def nrm(x):
    return float(np.linalg.norm(x))


def part_A():
    res = OUT.get("A_full_space", {})
    rng = np.random.default_rng(7)
    todo = [int(a[2:]) for a in sys.argv if a.startswith("A=")] or [4, 6]
    for ns in todo:
        F = Full(ns)
        log("A", ns, "built")
        sites = list(range(ns)) if ns < 12 else [0, 1, ns - 1]
        v = rng.standard_normal(F.dim) + 1j * rng.standard_normal(F.dim)
        v /= nrm(v)
        r = {"dim": F.dim, "nu": F.nu}
        Hl = lambda x: F.H(x, "loc")       # noqa: E731
        Hj = lambda x: F.H(x, "jw")        # noqa: E731
        vp = F.proj_phys(v)
        r["phys_weight_of_random_vector"] = nrm(vp) ** 2
        vp /= nrm(vp)
        # H commutes with G; H_jw = H_loc on phys
        r["comm_Hloc_G_max"] = max(nrm(Hl(F.G(v, n)) - F.G(Hl(v), n)) for n in sites)
        r["Hjw_minus_Hloc_on_phys"] = nrm(Hj(vp) - Hl(vp))
        r["Hjw_minus_Hloc_full"] = nrm(Hj(v) - Hl(v))
        for name, op in (("S", F.S), ("R", F.R), ("T2", F.T2)):
            r[f"comm_{name}_Hloc_full"] = nrm(op(Hl(v)) - Hl(op(v)))
            r[f"comm_{name}_Hloc_phys"] = nrm(op(Hl(vp)) - Hl(op(vp)))
            r[f"comm_{name}_Hjw_full"] = nrm(op(Hj(v)) - Hj(op(v)))
        # S with the opposite choice of Z_0
        Salt = lambda x: F.S(x, with_z0=1 - F.nu)     # noqa: E731
        r["comm_S_wrongZ0_Hloc_phys"] = nrm(Salt(Hl(vp)) - Hl(Salt(vp)))
        # unitarity / inverse
        r["Sinv_S_minus_1"] = nrm(F.Sinv(F.S(v)) - v)
        # Gauss operators
        r["S_G_n_minus_G_n+1_S_max"] = max(nrm(F.S(F.G(v, n)) - F.G(F.S(v), n + 1)) for n in sites)
        r["R_G_n_minus_G_-n_R_max"] = max(nrm(F.R(F.G(v, n)) - F.G(F.R(v), -n)) for n in sites)
        # algebra
        s2 = F.S(F.S(v)); t2 = F.T2(v)
        r["S2_minus_T2_full"] = nrm(s2 - t2)
        r["S2_minus_T2_phys"] = nrm(F.S(F.S(vp)) - F.T2(vp))
        r["S2_plus_T2_phys"] = nrm(F.S(F.S(vp)) + F.T2(vp))
        r["R2_minus_1_full"] = nrm(F.R(F.R(v)) - v)
        r["SRS_minus_R_full"] = nrm(F.S(F.R(F.S(v))) - F.R(v))      # R S R^-1 = S^-1
        r["SRS_minus_R_phys"] = nrm(F.S(F.R(F.S(vp))) - F.R(vp))
        r["RS_squared_minus_1_phys"] = nrm(F.R(F.S(F.R(F.S(vp)))) - vp)
        w = vp.copy()
        for _ in range(ns):
            w = F.S(w)
        r["S^Ns_minus_1_phys"] = nrm(w - vp)
        r["SQ_plus_QS_full"] = nrm(F.S(F.Q(v)) + F.Q(F.S(v)))
        # currents
        r["S_J0n_plus_J0n+1_S_max"] = max(nrm(F.S(F.J0(v, n)) + F.J0(F.S(v), n + 1)) for n in sites)
        r["S_J1b_plus_J1b+1_S_phys_max"] = max(
            nrm(F.S(F.J1(vp, b)) + F.J1(F.S(vp), b + 1)) for b in sites)
        r["S_J1b_plus_J1b+1_S_full_max"] = max(
            nrm(F.S(F.J1(v, b)) + F.J1(F.S(v), b + 1)) for b in sites)
        r["R_J0n_minus_J0-n_R_max"] = max(nrm(F.R(F.J0(v, n)) - F.J0(F.R(v), -n)) for n in sites)
        r["R_J1b_plus_J1(-b-1)_R_phys_max"] = max(
            nrm(F.R(F.J1(vp, b)) + F.J1(F.R(vp), -b - 1)) for b in sites)
        # continuity: i[H, J0(n)] = -(J1_n - J1_{n-1})
        n0 = 1
        lhs = 1j * (Hl(F.J0(vp, n0)) - F.J0(Hl(vp), n0))
        rhs = -(F.J1(vp, n0) - F.J1(vp, n0 - 1))
        r["continuity_residual_phys"] = nrm(lhs - rhs)
        # fermionic shift and particle-hole
        r["T1f_Hjw(m0)_minus_Hjw(-m0)_T1f_full"] = nrm(F.T1f(Hj(v)) - F.H(F.T1f(v), "jw", m0=-F.m0))
        r["T1f_Hjw(m0)_minus_Hjw(+m0)_T1f_full"] = nrm(F.T1f(Hj(v)) - Hj(F.T1f(v)))
        r["T1f_G_n_plus_G_n+1_T1f_max"] = max(nrm(F.T1f(F.G(v, n)) + F.G(F.T1f(v), n + 1)) for n in sites)
        r["Cph_Hloc(m0)_minus_Hloc(-m0)_Cph"] = nrm(F.Xall(Hl(v)) - F.H(F.Xall(v), "loc", m0=-F.m0))
        r["Cph_Hjw(m0)_minus_Hjw(-m0)_Cph"] = nrm(F.Xall(Hj(v)) - F.H(F.Xall(v), "jw", m0=-F.m0))
        r["Cph_G_plus_G_Cph_max"] = max(nrm(F.Xall(F.G(v, n)) + F.G(F.Xall(v), n)) for n in sites)
        w = F.T1f(vp)
        r["T1f_phys_weight_in_phys"] = nrm(F.proj_phys(w)) ** 2
        r["T1f_phys_weight_in_all_minus"] = nrm(F.proj_phys(w, sign=-1)) ** 2
        # fermionic S = T1f C_ph against the closed form on the physical sector
        Sf = lambda x: F.T1f(F.Xall(x))     # noqa: E731
        r["comm_Sf_Hjw_full"] = nrm(Sf(Hj(v)) - Hj(Sf(v)))
        r["Sf_minus_Sclosed_phys"] = nrm(Sf(vp) - F.S(vp))
        r["Sf_plus_Sclosed_phys"] = nrm(Sf(vp) + F.S(vp))
        # Dempsey-type link-corrected shift A = (prod_{even links} sigma^z) T1f
        def A(x, par=0):
            y = F.T1f(x)
            s = np.ones(F.dim, dtype=np.int64)
            for n in range(par, ns, 2):
                s = s * F.zl(n)
            return s * y
        w = A(vp)
        r["A_phys_weight_in_phys"] = nrm(F.proj_phys(w)) ** 2
        r["comm_A_Hjw_phys"] = nrm(A(Hj(vp)) - Hj(A(vp)))
        res[str(ns)] = r
        OUT["A_full_space"] = res
        save()
        log("A", ns, json.dumps({k: (f"{x:.2e}" if isinstance(x, float) else x) for k, x in r.items()}, indent=0))
        del F, v, vp


# =====================================================================
# Part B.  Q = 0 physical sector, own basis: (matter occupation, h), h =
# sigma^x on link N-1; sigma^x_l = h prod_{m<=l} s_m, s_m = (-1)^m Z_m.
# =====================================================================
class Sector:
    def __init__(self, ns, m0=M0, g2=G2, eta=ETA):
        self.ns, self.m0, self.g2, self.eta = ns, m0, g2, eta
        self.nu = 1 if ns % 4 == 0 else 0
        mats = []
        for c in combinations(range(ns), ns // 2):
            mats.append(sum(1 << i for i in c))
        mats = np.array(sorted(mats), dtype=np.int64)
        self.nm = len(mats)
        # index = position of matter code + nm * (h == -1)
        self.mat = np.concatenate([mats, mats])
        self.h = np.concatenate([np.ones(self.nm, dtype=np.int64), -np.ones(self.nm, dtype=np.int64)])
        self.mats = mats
        self.dim = 2 * self.nm
        self.occ = np.array([(self.mat >> n) & 1 for n in range(ns)], dtype=np.int64)   # (ns, dim)
        self.s = np.array([(-1) ** n * (1 - 2 * self.occ[n]) for n in range(ns)])
        self.sigx = self.h[None, :] * np.cumprod(self.s, axis=0)       # link l, l = 0..ns-1
        assert np.all(self.sigx[ns - 1] == self.h)

    def index(self, mat, h):
        i = np.searchsorted(self.mats, mat)
        assert np.all(self.mats[np.clip(i, 0, self.nm - 1)] == mat)
        return i + self.nm * (h == -1)

    def seam_sign(self):
        return (-1) ** (self.ns // 2 + 1)

    def hop_matrix(self, b, current=False):
        ns = self.ns
        a, c = b % ns, (b + 1) % ns
        differ = self.occ[a] != self.occ[c]
        col = np.nonzero(differ)[0]
        newmat = self.mat[col] ^ ((1 << a) | (1 << c))
        newh = self.h[col] * (-1 if a == ns - 1 else 1)
        row = self.index(newmat, newh)
        amp = np.full(len(col), self.eta / 2, dtype=complex)
        if a == ns - 1:
            amp *= self.seam_sign()
        if current:
            amp = amp * 1j * np.where(self.occ[c][col] == 1, 1, -1)
        return sp.coo_matrix((amp, (row, col)), shape=(self.dim, self.dim)).tocsr()

    def Hparts(self):
        d = 0.5 * self.g2 * self.sigx.sum(axis=0) + self.m0 * sum(
            (-1) ** n * self.occ[n] for n in range(self.ns))
        He = sum(self.hop_matrix(b) for b in range(0, self.ns, 2))
        Ho = sum(self.hop_matrix(b) for b in range(1, self.ns, 2))
        return d.astype(float), He.real.tocsr(), Ho.real.tocsr()

    def H(self):
        d, He, Ho = self.Hparts()
        return (sp.diags(d) + He + Ho).tocsr()

    def perm_op(self, newmat, newh, phase):
        row = self.index(newmat, newh)
        return sp.coo_matrix((phase.astype(float), (row, np.arange(self.dim))),
                             shape=(self.dim, self.dim)).tocsr()

    def S(self):
        ns = self.ns
        newmat = np.zeros(self.dim, dtype=np.int64)
        for n in range(ns):
            newmat |= (1 - self.occ[n]) << ((n + 1) % ns)
        newh = self.sigx[ns - 2]
        ph = (1 - 2 * (newmat & 1)) ** self.nu
        return self.perm_op(newmat, newh, ph)

    def R(self):
        ns = self.ns
        newmat = np.zeros(self.dim, dtype=np.int64)
        for n in range(ns):
            newmat |= self.occ[n] << ((-n) % ns)
        newh = self.sigx[0]              # sigma'_{-l-1} = sigma_l, l = 0 -> link ns-1
        ph = (1 - 2 * (newmat & 1)) ** self.nu
        return self.perm_op(newmat, newh, ph)

    def T2(self):
        ns = self.ns
        newmat = np.zeros(self.dim, dtype=np.int64)
        for n in range(ns):
            newmat |= self.occ[n] << ((n + 2) % ns)
        newh = self.sigx[ns - 3]
        ph = np.ones(self.dim, dtype=np.int64)
        if self.nu:
            ph = -ph
            for n in range(2, ns):
                ph = ph * (1 - 2 * ((newmat >> n) & 1))
        return self.perm_op(newmat, newh, ph)

    def J0diag(self, n):
        n = n % self.ns
        return self.occ[n] - 0.5 * (1 - (-1) ** n)

    def bilinear(self, a, r):
        """psi^dag_a U(a, a+r) psi_{a+r}, path not crossing the seam."""
        ns = self.ns
        b = a + r
        assert 0 <= a < ns and 0 <= b < ns and (min(a, b) >= 0) and max(a, b) <= ns - 1
        ok = (self.occ[a] == 0) & (self.occ[b] == 1)
        col = np.nonzero(ok)[0]
        lo, hi = min(a, b), max(a, b)
        sgn = np.ones(len(col), dtype=np.int64)
        for m in range(lo + 1, hi):
            sgn = sgn * (1 - 2 * self.occ[m][col])
        newmat = self.mat[col] ^ ((1 << a) | (1 << b))
        row = self.index(newmat, self.h[col])        # links lo..hi-1 flip, h fixed
        return sp.coo_matrix((sgn.astype(float), (row, col)), shape=(self.dim, self.dim)).tocsr()


def resolve(vals, vecs, ops, tol=1e-7):
    """Within each degenerate cluster, diagonalize the first operator in
    ops; return per-state eigenvalues of all ops (expectation values)."""
    n = len(vals)
    V = vecs.astype(complex).copy()
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(vals[j] - vals[i]) < tol:
            j += 1
        if j - i > 1:
            blk = V[:, i:j]
            m = blk.conj().T @ (ops[0] @ blk)
            w, u = np.linalg.eig(m)
            # orthonormalize (m is normal, eigenvectors orthogonal unless
            # degenerate in ops[0] too)
            u, _ = np.linalg.qr(u)
            V[:, i:j] = blk @ u
        i = j
    ev = [np.array([np.vdot(V[:, k], op @ V[:, k]) for k in range(n)]) for op in ops]
    return V, ev


def band_analysis(ns, nev, dense=False, tag=""):
    Sx = Sector(ns)
    H = Sx.H()
    S, R, T2 = Sx.S(), Sx.R(), Sx.T2()
    r = {"dim": Sx.dim, "nu": Sx.nu}
    r["comm_S_H"] = float(abs(S @ H - H @ S).max())
    r["comm_R_H"] = float(abs(R @ H - H @ R).max())
    r["comm_T2_H"] = float(abs(T2 @ H - H @ T2).max())
    r["S2_minus_T2"] = float(abs(S @ S - T2).max())
    r["RSR_minus_Sinv"] = float(abs(R @ S @ R - S.T).max())
    r["R2_minus_1"] = float(abs(R @ R - sp.identity(Sx.dim)).max())
    log("B", ns, "dim", Sx.dim, {k: v for k, v in r.items()})
    if dense:
        vals, vecs = np.linalg.eigh(H.toarray())
        vals, vecs = vals[:nev], vecs[:, :nev]
    else:
        vals, vecs = spla.eigsh(H, k=nev, which="SA", tol=1e-12, ncv=max(3 * nev, 120))
        o = np.argsort(vals)
        vals, vecs = vals[o], vecs[:, o]
    gaps = vals - vals[0]
    V, (sS, sT, sR) = resolve(vals, vecs, [S, T2, R])
    sv = sS[0]
    r["e0"] = float(vals[0])
    r["S_vac"] = [float(sv.real), float(sv.imag)]
    r["R_vac"] = float(sR[0].real)
    # bare vacuum weight and pair number
    bare = sum(1 << n for n in range(1, ns, 2))
    ib = Sx.index(np.array([bare]), np.array([-1]))[0]
    r["bare_vacuum_weight_in_vacuum"] = float(abs(V[ib, 0]) ** 2)
    npair = Sx.occ[0::2].sum(axis=0)
    r["vacuum_pair_number"] = float(np.sum(abs(V[:, 0]) ** 2 * npair))
    r["vacuum_sigx_mean"] = float(np.sum(abs(V[:, 0]) ** 2 * Sx.sigx.mean(axis=0)))
    # one-meson band: the ns levels after the vacuum
    band = list(range(1, ns + 1))
    r["band_gap_range"] = [float(gaps[1]), float(gaps[ns])]
    r["next_level_above_band"] = float(gaps[ns + 1])
    u = np.angle(sS[band] / sv)                     # S / S_vac = e^{iu}
    k = np.angle(sT[band] / sT[0])
    r["band_abs_S_min"] = float(abs(sS[band]).min())
    jj = np.round(u / (2 * np.pi / ns)).astype(int) % ns
    r["band_S_eigenvalues_distinct"] = bool(len(set(jj.tolist())) == ns)
    r["band_S_phase_grid_error"] = float(abs(np.exp(1j * u) - np.exp(2j * np.pi * jj / ns)).max())
    # lower/upper branch at each k: S = -e^{ik/2} (lower) or +e^{ik/2}
    rows = []
    kvals = sorted(set(np.round(k, 8).tolist()))
    err_lab = 0.0
    for kv in kvals:
        ids = [band[i] for i in range(ns) if abs(k[i] - kv) < 1e-6 or abs(abs(k[i] - kv) - 2 * np.pi) < 1e-6]
        ids = sorted(ids, key=lambda i: gaps[i])
        row = {"k": kv, "E": [float(gaps[i]) for i in ids],
               "S_over_Svac_times_exp(-ik/2)": [complex(sS[i] / sv * np.exp(-0.5j * kv)) for i in ids]}
        if abs(abs(kv) - np.pi) > 1e-6 and len(ids) == 2:
            err_lab = max(err_lab, abs(sS[ids[0]] / sv * np.exp(-0.5j * kv) + 1),
                          abs(sS[ids[1]] / sv * np.exp(-0.5j * kv) - 1))
        row["S_over_Svac_times_exp(-ik/2)"] = [[float(z.real), float(z.imag)] for z in row["S_over_Svac_times_exp(-ik/2)"]]
        rows.append(row)
    r["branch_rows"] = rows
    r["label_error_lower=-e^{ik/2}_upper=+e^{ik/2}"] = float(err_lab)
    # doubled-zone dispersion: x = u + pi (x = 0 at M)
    x = np.mod(u + np.pi + 1e-9, 2 * np.pi) - 1e-9
    o = np.argsort(x)
    r["doubled_zone"] = {"x": x[o].tolist(), "E": gaps[np.array(band)[o]].tolist()}
    # P = 0 levels with S, R
    p0 = [i for i in range(len(vals)) if abs(sT[i] / sT[0] - 1) < 1e-6]
    r["P0_levels"] = [{"gap": float(gaps[i]), "S": float((sS[i] / sv).real), "R": float((sR[i] / sR[0]).real)} for i in p0]
    log("B", ns, "P0 levels (gap, S, R):", [(round(d["gap"], 5), round(d["S"], 3), round(d["R"], 3)) for d in r["P0_levels"]][:10])
    # staggered matrix element form among band states (+ vacuum)
    dev, big = 0.0, 0.0
    J0 = [Sx.J0diag(n) for n in range(ns)]
    Vb = V[:, band]
    M0mat = Vb.conj().T @ (J0[0][:, None] * Vb)
    s = sS[band]
    for n in range(1, ns):
        Mn = Vb.conj().T @ (J0[n][:, None] * Vb)
        pred = ((-np.outer(s, s.conj())) ** n) * M0mat
        dev = max(dev, float(abs(Mn - pred).max()))
        predw = ((-np.outer(s.conj(), s)) ** n) * M0mat
        big = max(big, float(abs(Mn - predw).max()))
    r["staggered_ME_max_dev"] = dev
    r["staggered_ME_opposite_sign_dev"] = big
    # forward amplitudes
    vacJ0 = float(np.sum(abs(V[:, 0]) ** 2 * J0[0]))
    r["vac_J0_site0"] = vacJ0
    diag = np.real(np.diag(M0mat))
    lower = []
    for row in rows:
        i = [b for b in band if abs(gaps[b] - row["E"][0]) < 1e-9][0]
        lower.append((row["k"], float(ns / 2 * diag[band.index(i)]), float(ns / 2 * (diag[band.index(i)] - vacJ0))))
    r["Nx_J0_lower_branch_(k, raw, connected)"] = lower
    iMp = [b for b in band if abs(gaps[b] - gaps[band].max()) < 1e-9][0]
    r["Nx_J0_conn_at_EMp0"] = float(ns / 2 * (diag[band.index(iMp)] - vacJ0))
    # density on the vacuum at staggered momentum p = pi, and general p
    dens = []
    for j in range(1, ns // 2 + 1):
        p = 2 * np.pi * j / ns
        w = sum(np.exp(-1j * p * n) * (J0[n] - 0.0) for n in range(ns)) * V[:, 0]
        w = w - V[:, 0] * np.vdot(V[:, 0], w)
        n2 = float(np.vdot(w, w).real)
        ov = abs(Vb.conj().T @ w) ** 2
        ib = int(np.argmax(ov))
        dens.append({"p": p, "norm2": n2, "top_frac": float(ov[ib] / n2), "top_gap": float(gaps[band[ib]]),
                     "S_top_over_Svac": [float((s[ib] / sv).real), float((s[ib] / sv).imag)],
                     "minus_exp(ip)": [float(-np.cos(p)), float(-np.sin(p))]})
    r["density_on_vacuum"] = dens
    # total bond current between M(k) and M'(k)
    J1tot = sum(Sx.hop_matrix(b, current=True) for b in range(ns))
    r["J1_hermitian"] = float(abs(J1tot - J1tot.conj().T).max())
    j1 = []
    for row in rows:
        ids = [b for b in band if min(abs(gaps[b] - e) for e in row["E"]) < 1e-9
               and abs(np.angle(sT[b] / sT[0] * np.exp(-1j * row["k"]))) < 1e-6]
        ids = sorted(ids, key=lambda i: gaps[i])
        if len(ids) != 2:
            continue
        w = J1tot @ V[:, ids[0]]
        n2 = float(np.vdot(w, w).real)
        j1.append({"k": row["k"], "frac_on_Mp": float(abs(np.vdot(V[:, ids[1]], w)) ** 2 / n2),
                   "frac_on_M": float(abs(np.vdot(V[:, ids[0]], w)) ** 2 / n2)})
    r["J1_total_M_to_Mp"] = j1
    # Bethe-Salpeter amplitudes for P = 0 levels
    a = (ns // 2) - ((ns // 2) % 2)             # even site near the middle
    rs = [x for x in (-7, -5, -3, -1, 1, 3, 5, 7) if 0 <= a + x <= ns - 1]
    chi = {}
    ops = {x: Sx.bilinear(a, x) for x in rs}
    for i in p0[1:9]:
        vec = V[:, i].real if np.abs(V[:, i].imag).max() < 1e-9 else V[:, i]
        c = np.array([np.vdot(vec, ops[x] @ V[:, 0]) for x in rs])
        ph = c[np.argmax(abs(c))]
        c = (c / (ph / abs(ph))).real
        env = c * np.array([(-1) ** ((abs(x) - 1) // 2) for x in rs])
        pos = [env[rs.index(x)] for x in rs if x > 0]
        nodes = int(sum(1 for q in range(len(pos) - 1) if pos[q] * pos[q + 1] < 0 and min(abs(pos[q]), abs(pos[q + 1])) > 1e-6))
        chi[f"{gaps[i]:.5f}"] = {"S": float((sS[i] / sv).real), "r": rs, "chi_envelope": env.tolist(),
                                 "nodes_r>0": nodes,
                                 "chi(-1)/chi(1)": float(env[rs.index(-1)] / env[rs.index(1)])}
    r["bethe_salpeter"] = chi
    log("B", ns, "BS:", {k: (v["S"], v["nodes_r>0"], round(v["chi(-1)/chi(1)"], 3), np.round(v["chi_envelope"][len(rs) // 2:], 4).tolist()) for k, v in chi.items()})
    OUT.setdefault("B_sector", {})[f"{ns}{tag}"] = r
    save()
    return Sx, vals, V, sS, sT, sR


def part_B():
    # N_s = 10: the paper's A(k,k); dM/dm0
    for ns, nev, dense in ((10, 60, True), (14, 60, True), (18, 44, False), (20, 46, False)):
        if ns == 20 and "B20" not in sys.argv:
            continue
        Sx, vals, V, sS, sT, sR = band_analysis(ns, nev, dense)
        r = OUT["B_sector"][f"{ns}"]
        log("B", ns, "e0", r["e0"], "S_vac", r["S_vac"], "R_vac", r["R_vac"],
            "bare vac weight", r["bare_vacuum_weight_in_vacuum"], "npair", r["vacuum_pair_number"])
        log("B", ns, "band", r["band_gap_range"], "next", r["next_level_above_band"],
            "distinct", r["band_S_eigenvalues_distinct"], "label err", r["label_error_lower=-e^{ik/2}_upper=+e^{ik/2}"])
        log("B", ns, "staggered ME dev", r["staggered_ME_max_dev"], "opposite", r["staggered_ME_opposite_sign_dev"])
        log("B", ns, "vac J0", r["vac_J0_site0"], "lower branch", r["Nx_J0_lower_branch_(k, raw, connected)"],
            "E_Mp(0) conn", r["Nx_J0_conn_at_EMp0"])
        log("B", ns, "density", [(round(d["p"], 3), round(d["top_frac"], 4), round(d["top_gap"], 4)) for d in r["density_on_vacuum"]])
        log("B", ns, "J1", [(round(d["k"], 3), round(d["frac_on_Mp"], 4), d["frac_on_M"]) for d in r["J1_total_M_to_Mp"]])
        if ns in (14,):
            # dM/dm0 by finite difference at k = 0
            h = 1e-4
            g = []
            for m in (M0 - h, M0 + h):
                w = np.linalg.eigvalsh(Sector(ns, m0=m).H().toarray())
                g.append(w[1] - w[0])
            r["dM_dm0_fd"] = float((g[1] - g[0]) / (2 * h))
            r["Ns_J0_conn_k0"] = float(2 * r["Nx_J0_lower_branch_(k, raw, connected)"][[abs(x[0]) < 1e-9 for x in r["Nx_J0_lower_branch_(k, raw, connected)"]].index(True)][2])
            log("B", ns, "dM/dm0 fd", r["dM_dm0_fd"], "N_s J0 conn", r["Ns_J0_conn_k0"])
            save()
    # k = pi doublets on the full spectrum, N_s = 8, several couplings
    kp = {}
    for name, (m0, g2, eta) in {"production": (0.7, 1.1, 1.3), "dhk": (1.0, 0.6, 1.0), "cgkel": (0.1, 2.0, 1.0),
                                "cgkinA": (0.1, 0.4, 1.0), "generic": (0.37, 0.83, 1.21)}.items():
        Sx = Sector(8, m0, g2, eta)
        H = Sx.H().toarray()
        T2 = Sx.T2().toarray()
        w, U = np.linalg.eig(T2)
        sel = np.abs(w + 1) < 1e-8
        Q, _ = np.linalg.qr(U[:, sel])
        hk = Q.conj().T @ H @ Q
        e = np.linalg.eigvalsh(0.5 * (hk + hk.conj().T))
        pair = np.abs(e[1::2] - e[0::2]).max() if len(e) % 2 == 0 else np.inf
        gap = np.abs(e[2::2] - e[1:-1:2]).min()
        kp[name] = {"dim_k_pi": int(sel.sum()), "max_split_in_pairs": float(pair), "min_gap_between_pairs": float(gap)}
    OUT["B_kpi_doublets_ns8"] = kp
    log("B kpi doublets ns8", kp)
    save()


# =====================================================================
# Part C.  Trotter step.
# =====================================================================
def part_C():
    res = {}
    for ns in (10, 12):
        Sx = Sector(ns)
        d, He, Ho = Sx.Hparts()
        S, R, T2 = Sx.S().toarray(), Sx.R().toarray(), Sx.T2().toarray()
        we, Ue = np.linalg.eigh(He.toarray())
        wo, Uo = np.linalg.eigh(Ho.toarray())
        rr = {}
        for dt in (0.5, 0.25, 0.125):
            Ud = np.exp(-0.5j * dt * d)
            Ee = (Ue * np.exp(-0.5j * dt * we)) @ Ue.T
            Eo = (Uo * np.exp(-1j * dt * wo)) @ Uo.T
            U = (Ud[:, None] * Ee) @ Eo @ (Ee * Ud[None, :])
            # swapped step
            Ee2 = (Ue * np.exp(-1j * dt * we)) @ Ue.T
            Eo2 = (Uo * np.exp(-0.5j * dt * wo)) @ Uo.T
            Usw = (Ud[:, None] * Eo2) @ Ee2 @ (Eo2 * Ud[None, :])
            f = lambda X: float(np.linalg.norm(U @ X - X @ U, 2))     # noqa: E731
            rr[dt] = {"comm_U_S": f(S), "comm_U_R": f(R), "comm_U_RS": f(R @ S), "comm_U_T2": f(T2),
                      "S_U_Sdag_minus_swapped": float(np.linalg.norm(S @ U @ S.T - Usw, 2))}
            log("C", ns, dt, rr[dt])
        res[ns] = rr
    OUT["C_trotter"] = res
    save()


# =====================================================================
# Part D.  Same-shot readout.
# =====================================================================
def part_D():
    res = {}
    # ---- 1+1D, N_s = 8, full space, random vectors (links in sigma^z basis)
    ns = 8
    F = Full(ns)
    rng = np.random.default_rng(3)
    v = rng.standard_normal(F.dim) + 1j * rng.standard_normal(F.dim)
    v /= nrm(v)

    def cz(x, b):                      # CZ between matter b+1 and link b (sigma^z basis)
        s = np.where((F.occ(b + 1) == 1) & (((F.idx >> (2 * (b % ns) + 1)) & 1) == 1), -1, 1)
        return s * x

    def siswap(x, b, sign=+1):         # exp(-i sign (pi/4)(XX+YY)/2) on matter b, b+1
        differ = F.occ(b) != F.occ(b + 1)
        src = F.idx ^ (F.mb(b) | F.mb(b + 1))
        c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
        return np.where(differ, c * x - 1j * sign * s * x[src], x)

    def V(x, bonds):
        for b in bonds:
            x = cz(x, b)
        for b in bonds:
            x = siswap(x, b)
        return x

    def Vdag(x, bonds):
        for b in bonds:
            x = siswap(x, b, sign=-1)
        for b in bonds:
            x = cz(x, b)
        return x

    def sx(x, l):
        return x[F.idx ^ F.lb(l)]

    out = {}
    for par, form in ((0, "loc"), (1, "loc"), (1, "jw")):
        bonds = list(range(par, ns, 2))
        # V J V^dag against +-(eta/4)(Z_b - Z_{b+1})
        devp, devm = 0.0, 0.0
        for b in bonds:
            lhs = V(F.J1(Vdag(v, bonds), b, form), bonds)
            dz = (F.eta / 4) * (F.Z(b) - F.Z(b + 1))
            coef = (-1) ** (ns // 2 + 1) if (b == ns - 1) else 1
            if form == "jw" and b == ns - 1:
                st = np.ones(F.dim, dtype=np.int64)
                for m in range(1, ns - 1):
                    st = st * F.Z(m)
                coef = st
            devp = max(devp, nrm(lhs - coef * dz * v))
            devm = max(devm, nrm(lhs + coef * dz * v))
        # V G_n V^dag is a product of Z (matter) and sigma^x (links): check it
        # equals the predicted string.
        gdev = 0.0
        for n in range(ns):
            lhs = V(F.G(Vdag(v, bonds), n), bonds)
            sign = (-1) ** n
            y = sx(sx(v, n - 1), n)
            if (n % ns) in bonds:              # n is the left end of a rotated bond
                pred = sign * F.Z(n) * F.Z(n + 1) * y
            else:                              # n is the right end
                pred = sign * y
            gdev = max(gdev, nrm(lhs - pred))
        out[f"parity{par}_{form}"] = {"J1_minus_plus(eta/4)(Zb-Zb+1)": devp, "J1_minus_minus(eta/4)(Zb-Zb+1)": devm,
                                      "G_rotated_is_predicted_diagonal_string": gdev}
    res["1p1D_ns8"] = out
    log("D 1+1D", out)
    del F

    # ---- 2 x 2 plaquette, Z_3 links, Jordan-Wigner snake
    N = 3
    om = np.exp(2j * np.pi / N)
    I2, Zm = np.eye(2), np.diag([1.0, -1.0])
    am = np.array([[0, 1], [0, 0]], dtype=complex)        # annihilate (|1> occupied)
    Ul = np.roll(np.eye(N), 1, axis=0)                    # U|e> = |e+1>
    El = np.diag(np.arange(N)).astype(float)
    nsite, nlink = 4, 4
    dims = [2] * nsite + [N] * nlink

    def emb(ops):
        m = np.array([[1.0 + 0j]])
        for i, d in enumerate(dims):
            m = np.kron(m, ops.get(i, np.eye(d)))
        return m

    def psi(j):
        ops = {m: Zm for m in range(j)}
        ops[j] = am
        return emb(ops)

    def num(j):
        return emb({j: np.diag([0.0, 1.0])})

    # snake order: 0 (0,0), 1 (1,0), 2 (1,1), 3 (0,1).  links (a -> b):
    links = {"A": (0, 1), "B": (1, 2), "C": (3, 2), "D": (0, 3)}
    lpos = {"A": 4, "B": 5, "C": 6, "D": 7}
    stag = {0: 0, 1: 1, 2: 0, 3: 1}                        # (x + y) mod 2
    hopop = {k: psi(a).conj().T @ emb({lpos[k]: Ul}) @ psi(b) for k, (a, b) in links.items()}
    J = {k: 1j * (h - h.conj().T) for k, h in hopop.items()}
    Gexp = {}
    for x in range(nsite):
        e = -(num(x) - stag[x] * np.eye(num(x).shape[0]))
        for k, (a, b) in links.items():
            if a == x:
                e = e + emb({lpos[k]: El})
            if b == x:
                e = e - emb({lpos[k]: El})
        Gexp[x] = np.diag(om ** np.round(np.diag(e).real))
    r2 = {}
    r2["comm_G_J_max"] = float(max(abs(Gexp[x] @ J[k] - J[k] @ Gexp[x]).max() for x in Gexp for k in J))
    r2["J_offdiag_max"] = {k: float(abs(J[k] - np.diag(np.diag(J[k]))).max()) for k in J}

    def ctrl_inc(k):
        a, b = links[k]
        P0 = emb({b: np.diag([1.0, 0.0])})
        P1 = emb({b: np.diag([0.0, 1.0])})
        return P0 + P1 @ emb({lpos[k]: Ul})

    def siswap2(k):
        a, b = links[k]
        aa, ab = emb({a: am}), emb({b: am})                # no string
        hxy = aa.conj().T @ ab + ab.conj().T @ aa          # (XX+YY)/2
        return sla.expm(-1j * (np.pi / 4) * hxy)

    def offd(Mx):
        return float(abs(Mx - np.diag(np.diag(Mx))).max())

    for combo in (("B", "D"), ("A", "C"), ("D",), ("A", "D")):
        Vt = np.eye(J["A"].shape[0], dtype=complex)
        for k in combo:
            Vt = ctrl_inc(k) @ Vt
        for k in combo:
            Vt = siswap2(k) @ Vt
        rr = {}
        for k in combo:
            Jr = Vt @ J[k] @ Vt.conj().T
            a, b = links[k]
            lo, hi = min(a, b), max(a, b)
            string = emb({m: Zm for m in range(lo + 1, hi)})
            pred = string @ (emb({a: Zm}) - emb({b: Zm})) / 2
            rr[f"J_{k}_offdiag"] = offd(Jr)
            rr[f"J_{k}_minus_pred"] = float(min(abs(Jr - pred).max(), abs(Jr + pred).max()))
        rr["G_offdiag_max"] = max(offd(Vt @ Gexp[x] @ Vt.conj().T) for x in Gexp)
        r2["+".join(combo)] = rr
    res["2x2_Z3_snake"] = r2
    log("D 2x2 Z3", r2)
    OUT["D_same_shot"] = res
    save()


# =====================================================================
# Part E.  Two-body model.
# =====================================================================
def eps(k, m0, eta):
    return np.sqrt(m0 ** 2 + eta ** 2 * np.sin(k) ** 2)


def fp(p, m0, eta, nmax, nq=8192):
    q = 2 * np.pi * np.arange(nq) / nq
    e = eps(p / 2 + q, m0, eta) + eps(p / 2 - q, m0, eta)
    c = np.fft.rfft(e).real / nq                 # (1/2pi) int e cos(q n)
    return c[:nmax + 1]


def two_body(p, m0, g2, eta, sigma, rmax=201, nlev=4):
    r = np.arange(1, rmax + 1, 2)
    f = fp(p, m0, eta, 2 * rmax + 2)
    Kd = f[np.abs(r[:, None] - r[None, :])]
    Ks = f[r[:, None] + r[None, :]]
    Hm = Kd - Ks + np.diag(sigma * r)
    w, U = np.linalg.eigh(Hm)
    return w[:nlev], U[:, :nlev], (Kd, Ks, r, f)


def sbar_numeric(m0, eta, L=400, lengths=(40, 41, 80, 81, 120)):
    # free staggered sea; antiperiodic hop on the ring if L/2 is even
    h = np.zeros((L, L))
    for n in range(L):
        h[n, (n + 1) % L] = h[(n + 1) % L, n] = eta / 2
        h[n, n] = m0 * (-1) ** n
    if (L // 2) % 2 == 0:
        h[L - 1, 0] = h[0, L - 1] = -eta / 2
    w, U = np.linalg.eigh(h)
    occ = U[:, : L // 2]
    C = occ @ occ.T                                  # <psi^dag_m psi_n>
    out = {}
    for ell in lengths:
        for start in (100, 101):
            sl = slice(start, start + ell)
            d = np.linalg.det(np.eye(ell) - 2 * C[sl, sl])
            out[f"{ell}@{start}"] = float(abs(d) ** 0.5)
    return out


def part_E():
    res = {}
    pts = {"production": (0.7, 1.1, 1.3), "dhk": (1.0, 0.6, 1.0), "cgkel": (0.1, 2.0, 1.0),
           "cgkinA": (0.1, 0.4, 1.0), "cgkinB": (0.2, 0.4, 1.0)}
    for name, (m0, g2, eta) in pts.items():
        sb = (m0 ** 2 / (m0 ** 2 + eta ** 2)) ** 0.125
        sig = g2 * sb
        w_pi, U_pi, (Kd, Ks, r, f) = two_body(np.pi, m0, g2, eta, sig)
        w_0, U_0, (Kd0, Ks0, r0, f0) = two_body(0.0, m0, g2, eta, sig)
        Uu = np.diag((-1.0) ** ((r - 1) // 2))
        ident = float(abs((Kd - Ks) - Uu @ (Kd0 + Ks0) @ Uu).max())
        rr = {"sbar_closed": sb, "sigma": sig, "S_odd_p_pi": w_pi.tolist(), "S_even_p_0": w_0.tolist(),
              "identity_residual": ident, "odd_harmonics_max": float(abs(f[1::2]).max())}
        if name in ("production", "cgkinA"):
            rr["sbar_numeric"] = sbar_numeric(m0, eta)
        # Airy and strong-coupling closed forms
        z_even = [1.01879, 3.24820, 4.82010]         # zeros of Ai'(-z)
        z_odd = [2.33811, 4.08795, 5.52056]          # zeros of Ai(-z)
        sc = (sig ** 2 * eta ** 2 / m0) ** (1 / 3)
        rr["airy_S_odd"] = [2 * m0 + sc * z for z in z_even]
        rr["airy_S_even"] = [2 * m0 + sc * z for z in z_odd]
        D = 2 * m0 + g2
        t = eta ** 2 / (4 * D)
        rr["SC2_M_EMp0"] = [D + 2 * t, D + 6 * t]
        res[name] = rr
        log("E", name, {k: (np.round(v, 5).tolist() if isinstance(v, list) else v) for k, v in rr.items()})
    # Airy limit of the model at sigma = 0.01 (production m0, eta)
    m0, g2, eta = pts["production"]
    wa, _, _ = two_body(np.pi, m0, g2, eta, 0.01, rmax=1601, nlev=2)
    wb, _, _ = two_body(0.0, m0, g2, eta, 0.01, rmax=1601, nlev=2)
    sc = (0.01 ** 2 * eta ** 2 / m0) ** (1 / 3)
    res["airy_limit_sigma0.01"] = {"model_S_odd": wa.tolist(), "formula_S_odd": [2 * m0 + sc * z for z in (1.01879, 3.24820)],
                                   "model_S_even": wb.tolist(), "formula_S_even": [2 * m0 + sc * z for z in (2.33811, 4.08795)]}
    log("E airy", res["airy_limit_sigma0.01"])
    # band of the model over the doubled zone at N_s = 18 momenta, against part B
    if "B_sector" in OUT and "18" in OUT["B_sector"]:
        dz = OUT["B_sector"]["18"]["doubled_zone"]
        x = np.array(dz["x"]); E = np.array(dz["E"])
        sig = g2 * (m0 ** 2 / (m0 ** 2 + eta ** 2)) ** 0.125
        mod = np.array([two_body(np.pi - xx, m0, g2, eta, sig, nlev=1)[0][0] for xx in x])
        D = 2 * m0 + g2; t = eta ** 2 / (4 * D)
        sc2 = D + 4 * t - 2 * t * np.cos(x)
        res["band_ns18"] = {"x": x.tolist(), "exact": E.tolist(), "model": mod.tolist(),
                            "rms_abs_model": float(np.sqrt(np.mean((mod - E) ** 2))),
                            "rms_rel_model": float(np.sqrt(np.mean(((mod - E) / E) ** 2))),
                            "rms_rel_SC2": float(np.sqrt(np.mean(((sc2 - E) / E) ** 2))),
                            "width_exact": float(E.max() - E.min()), "width_model": float(mod.max() - mod.min())}
        log("E band ns18", {k: v for k, v in res["band_ns18"].items() if k.startswith(("rms", "width"))})
    # strong coupling, second order in eta, N_s = 10
    scr = {}
    for et in (0.1, 0.2):
        Sx = Sector(10, 0.7, 1.1, et)
        w = np.linalg.eigvalsh(Sx.H().toarray())
        gaps = w - w[0]
        D = 2 * 0.7 + 1.1; t = et ** 2 / (4 * D)
        band = gaps[1:11]
        scr[et] = {"exact_min": float(band.min()), "exact_max": float(band.max()),
                   "SC2_min": D + 2 * t, "SC2_max": D + 6 * t,
                   "resid_min": float(band.min() - (D + 2 * t)), "resid_max": float(band.max() - (D + 6 * t))}
    scr["ratio_min"] = scr[0.2]["resid_min"] / scr[0.1]["resid_min"]
    scr["ratio_max"] = scr[0.2]["resid_max"] / scr[0.1]["resid_max"]
    res["strong_coupling_ns10"] = scr
    log("E strong coupling ns10", scr)
    # bare one-pair sector is flat: project H on bare one-pair configurations, N_s = 10
    Sx = Sector(10)
    H = Sx.H()
    npair = Sx.occ[0::2].sum(axis=0)
    one = np.nonzero((npair == 1) & (Sx.sigx.sum(axis=0) < 0))[0]     # one pair, short string
    Hs = H[one][:, one].toarray()
    e0b = H[Sx.index(np.array([sum(1 << n for n in range(1, 10, 2))]), np.array([-1]))[0]].toarray().ravel()
    ib = Sx.index(np.array([sum(1 << n for n in range(1, 10, 2))]), np.array([-1]))[0]
    Eb = H[ib, ib]
    res["bare_one_pair_ns10"] = {"n_states": int(len(one)), "max_offdiag": float(abs(Hs - np.diag(np.diag(Hs))).max()),
                                 "diag_minus_bare_vac_values": sorted(set(np.round(np.diag(Hs) - Eb, 10).tolist()))}
    log("E bare one-pair", res["bare_one_pair_ns10"])
    OUT["E_two_body"] = res
    save()


if __name__ == "__main__":
    parts = [a for a in sys.argv[1:] if a in "ABCDE"] or list("ABCDE")
    for p in parts:
        log("=== part", p)
        {"A": part_A, "B": part_B, "C": part_C, "D": part_D, "E": part_E}[p]()
    log("done")
