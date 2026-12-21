"""Round-3 symmetry analysis (items TD-10, TD-11, TD-13 of the coauthor lists).

Independent construction of the discrete symmetries of the 1+1D Z2 gauge
theory with one-component staggered fermions, from the qubit Hamiltonian of
the paper (Model section) and nothing else, followed by a comparison with
what htensor/ and scripts/round2_mstar.py implement.

Basis used here (own enumeration, not htensor's): one integer code per
product state, matter site n on bit 2n in the Z basis (bit 1 = occupied,
Z = -1), link (n, n+1) on bit 2n+1 in the X basis (bit 1 = sigma^x = -1).
Every operator below is a signed bit permutation ("monomial") or a Pauli
string applied to codes.

Parts
  A  full 2^(2 N_s) space, N_s = 8 and 10: operators T1, C_ph, S = T1 C_ph,
     R, T2; commutators with H and with the Gauss projector; mutual algebra.
     Two Hamiltonians: H_JW (seam hop with its Jordan-Wigner string, exact
     fermionic PBC) and H_loc (seam hop with coefficient (-1)^(N_s/2+1) eta
     and no string, the circuit form).
  B  comparison with the code on the Q = 0 gauge-fixed basis: GFSpace
     translation, PhysicalBasis reflection, the S of round2_mstar.py, the
     stored reflection tags of data/deep_levels_ns*.npz.
  C  TD-13 on exact eigenstates, N_s = 8..16: S eigenvalues over the
     doubled zone, action of S and of the bare shift T1 on the first branch,
     selection rules of the currents (transformation under S), the
     operators that do connect the two branches.

Outputs: data/round3_symmetries.json

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_symmetries.py
"""
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np                                   # noqa: E402
import scipy.sparse as sp                            # noqa: E402
import scipy.sparse.linalg as spla                   # noqa: E402

PROD = (0.7, 1.1, 1.3)            # (m0, g2, eta)
T0 = time.time()
OUT = {"couplings": dict(m0=PROD[0], g2=PROD[1], eta=PROD[2])}


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ===================================================================== codes
def mq(n, ns):
    return 2 * (n % ns)


def lq(n, ns):
    return 2 * (n % ns) + 1


def bit(c, q):
    return (c >> q) & 1


def popcount_matter(c, ns):
    k = np.zeros(c.shape, dtype=np.int64)
    for n in range(ns):
        k += bit(c, mq(n, ns))
    return k


def pauli_apply(c, ops, ns):
    """Pauli string {qubit: 'X'|'Y'|'Z'} on codes: (new codes, phase).
    Matter qubits in the Z basis, link qubits in the X basis."""
    ph = np.ones(c.shape, dtype=complex)
    new = c.copy()
    for q, p in ops.items():
        b = bit(c, q)
        s = 1 - 2 * b
        if q % 2 == 0:                        # matter, Z basis
            if p == "Z":
                ph = ph * s
            elif p == "X":
                new = new ^ (1 << q)
            else:                             # Y|0> = i|1>, Y|1> = -i|0>
                ph = ph * (1j * s)
                new = new ^ (1 << q)
        else:                                 # link, X basis
            if p == "X":
                ph = ph * s
            elif p == "Z":
                new = new ^ (1 << q)
            else:                             # sigma^y|+> = -i|->, |-> -> i|+>
                ph = ph * (-1j * s)
                new = new ^ (1 << q)
    return new, ph


class Basis:
    """A set of codes closed under the operators of interest."""

    def __init__(self, codes, ns):
        self.c = np.sort(np.asarray(codes, dtype=np.int64))
        self.ns = ns
        self.dim = len(self.c)

    def find(self, new):
        i = np.searchsorted(self.c, new)
        i = np.clip(i, 0, self.dim - 1)
        ok = self.c[i] == new
        return i, ok

    def monomial(self, fn, strict=True):
        """Sparse matrix of |c> -> ph(c) |f(c)>."""
        new, ph = fn(self.c)
        i, ok = self.find(new)
        if strict and not ok.all():
            raise ValueError("operator leaves the basis")
        col = np.arange(self.dim)[ok]
        return sp.coo_matrix((ph[ok], (i[ok], col)),
                             shape=(self.dim, self.dim)).tocsr(), float(ok.mean())

    def pauli_sum(self, terms, strict=False):
        M = sp.csr_matrix((self.dim, self.dim), dtype=complex)
        for ops, coef in terms:
            m, _ = self.monomial(lambda c: tuple(
                x if j == 0 else coef * x
                for j, x in enumerate(pauli_apply(c, ops, self.ns))), strict=strict)
            M = M + m
        return M


# ============================================================ Hamiltonian
def seam_string(ns):
    return {mq(n, ns): "Z" for n in range(1, ns - 1)}


def hop_terms(ns, b, eta, form):
    """(eta/4)(XX + YY) sigma^z on bond b.  form = 'jw': seam bond carries
    the JW string; 'loc': seam bond carries the sign (-1)^(ns/2+1)."""
    a, bb, l = mq(b, ns), mq(b + 1, ns), lq(b, ns)
    extra, sgn = {}, 1.0
    if b % ns == ns - 1:
        if form == "jw":
            extra = seam_string(ns)
        else:
            sgn = (-1.0) ** (ns // 2 + 1)
    return [({a: "X", bb: "X", l: "Z", **extra}, sgn * eta / 4),
            ({a: "Y", bb: "Y", l: "Z", **extra}, sgn * eta / 4)]


def cur_terms(ns, b, eta, form):
    """J^1_{b+1/2} = (eta/4)(Y_b X_{b+1} - X_b Y_{b+1}) sigma^z."""
    a, bb, l = mq(b, ns), mq(b + 1, ns), lq(b, ns)
    extra, sgn = {}, 1.0
    if b % ns == ns - 1:
        if form == "jw":
            extra = seam_string(ns)
        else:
            sgn = (-1.0) ** (ns // 2 + 1)
    return [({a: "Y", bb: "X", l: "Z", **extra}, sgn * eta / 4),
            ({a: "X", bb: "Y", l: "Z", **extra}, -sgn * eta / 4)]


def h_terms(ns, m0, g2, eta, form):
    t = [({lq(n, ns): "X"}, g2 / 2) for n in range(ns)]
    t += [({mq(n, ns): "Z"}, -(m0 / 2) * (-1) ** n) for n in range(ns)]
    for b in range(ns):
        t += hop_terms(ns, b, eta, form)
    return t


def gauss_diag(c, ns, n):
    """Eigenvalue of G_n = (-1)^n Z_n sigma^x_{n-1,n} sigma^x_{n,n+1}."""
    return ((-1) ** (n % ns)) * (1 - 2 * bit(c, mq(n, ns))) \
        * (1 - 2 * bit(c, lq(n - 1, ns))) * (1 - 2 * bit(c, lq(n, ns)))


# ====================================================== symmetry operators
def perm_bits(c, mapping):
    new = np.zeros_like(c)
    for q, q2 in mapping.items():
        new |= bit(c, q) << q2
    return new


def cyc(ns, s):
    """Cyclic relabeling by s staggered sites: matter n -> n+s, link n -> n+s."""
    mp = {mq(n, ns): mq(n + s, ns) for n in range(ns)}
    mp.update({lq(n, ns): lq(n + s, ns) for n in range(ns)})
    return lambda c: (perm_bits(c, mp), np.ones(c.shape, dtype=complex))


def refl_map(ns, c0=0):
    """Site-centred reflection about site c0: matter n -> 2 c0 - n,
    link (n, n+1) -> (2 c0 - n - 1, 2 c0 - n)."""
    mp = {mq(n, ns): mq(2 * c0 - n, ns) for n in range(ns)}
    mp.update({lq(n, ns): lq(2 * c0 - n - 1, ns) for n in range(ns)})
    return mp


def zsign(c, q):
    return (1 - 2 * bit(c, q)).astype(complex)


def op_cph(ns):
    """Particle-hole conjugation C_ph = prod_n X_n on matter, links untouched:
    psi_n -> (-1)^n psi_n^dag."""
    mask = sum(1 << mq(n, ns) for n in range(ns))
    return lambda c: (c ^ mask, np.ones(c.shape, dtype=complex))


def op_T1_f(ns):
    """Fermionic one-site shift psi_n -> psi_{n+1}, links n -> n+1.  The
    particle wrapping from site ns-1 to site 0 passes the other N_f - 1."""
    cy = cyc(ns, 1)

    def f(c):
        k = popcount_matter(c, ns)
        ph = np.where(bit(c, mq(ns - 1, ns)) == 1, (-1.0) ** (k - 1), 1.0).astype(complex)
        return cy(c)[0], ph
    return f


def op_T1_loc(ns):
    """Circuit-form shift: T1 = Z_0^[ns = 0 mod 4] * (cyclic shift by one
    staggered site), Z_0 applied after the shift."""
    cy = cyc(ns, 1)

    def f(c):
        new = cy(c)[0]
        ph = zsign(new, mq(0, ns)) if ns % 4 == 0 else np.ones(c.shape, dtype=complex)
        return new, ph
    return f


def compose(*fs):
    """compose(f, g, ...)(c): rightmost acts first."""
    def h(c):
        ph = np.ones(c.shape, dtype=complex)
        for f in reversed(fs):
            c, p = f(c)
            ph = ph * p
        return c, ph
    return h


def op_R_f(ns, c0=0):
    """Fermionic reflection psi_n -> psi_{2 c0 - n}: sign = parity of the
    permutation that restores ascending site order."""
    mp = refl_map(ns, c0)
    img = [(2 * c0 - n) % ns for n in range(ns)]

    def f(c):
        par = np.zeros(c.shape, dtype=np.int64)
        for i in range(ns):
            for j in range(i + 1, ns):
                if img[i] > img[j]:
                    par ^= bit(c, mq(i, ns)) & bit(c, mq(j, ns))
        return perm_bits(c, mp), (1.0 - 2.0 * par).astype(complex)
    return f


def op_R_loc(ns):
    """Circuit-form reflection about site 0:
    R = Z_0^[ns = 0 mod 4] * (qubit relabeling n -> -n, link n -> -n-1)."""
    mp = refl_map(ns, 0)

    def f(c):
        new = perm_bits(c, mp)
        ph = zsign(new, mq(0, ns)) if ns % 4 == 0 else np.ones(c.shape, dtype=complex)
        return new, ph
    return f


def op_T2_paper(ns):
    """Eq. (physical-translation) of the paper with C_2 the forward shift
    by two staggered sites: C_2 for ns = 2 mod 4,
    -(prod_{n=2}^{ns-1} Z_n) C_2 for ns = 0 mod 4."""
    cy = cyc(ns, 2)

    def f(c):
        new = cy(c)[0]
        if ns % 4 == 0:
            ph = -np.ones(c.shape, dtype=complex)
            for n in range(2, ns):
                ph = ph * zsign(new, mq(n, ns))
        else:
            ph = np.ones(c.shape, dtype=complex)
        return new, ph
    return f


def op_links_z(ns, parity):
    """prod of sigma^z on the links of given parity (flips their X value)."""
    mask = sum(1 << lq(n, ns) for n in range(ns) if n % 2 == parity)
    return lambda c: (c ^ mask, np.ones(c.shape, dtype=complex))


def nrm(M):
    M = sp.csr_matrix(M)
    return float(abs(M).max()) if M.nnz else 0.0


# ================================================================ part A
def part_A(ns):
    log(f"A: full space, N_s = {ns} (dim 2^{2 * ns})")
    m0, g2, eta = PROD
    full = Basis(np.arange(1 << (2 * ns), dtype=np.int64), ns)
    c = full.c
    Hjw = full.pauli_sum(h_terms(ns, m0, g2, eta, "jw"))
    Hjw_neg = full.pauli_sum(h_terms(ns, -m0, g2, eta, "jw"))
    Hloc = full.pauli_sum(h_terms(ns, m0, g2, eta, "loc"))
    G = [gauss_diag(c, ns, n) for n in range(ns)]
    phys = np.ones(c.shape, dtype=bool)
    for g in G:
        phys &= g == 1
    allminus = np.ones(c.shape, dtype=bool)
    for g in G:
        allminus &= g == -1
    P = sp.diags(phys.astype(float)).tocsr()
    Pm = sp.diags(allminus.astype(float)).tocsr()
    Gd = [sp.diags(g.astype(float)).tocsr() for g in G]
    res = dict(dim_full=int(full.dim), dim_phys=int(phys.sum()))
    k = popcount_matter(c, ns)
    res["Pf_on_phys"] = sorted(set(((-1) ** k[phys]).tolist()))
    res["Q_values_on_phys"] = sorted(set((k[phys] - ns // 2).tolist()))

    res["H"] = dict(
        comm_Hjw_G=max(nrm(Hjw @ g - g @ Hjw) for g in Gd),
        comm_Hloc_G=max(nrm(Hloc @ g - g @ Hloc) for g in Gd),
        Hjw_minus_Hloc_on_phys=nrm((Hjw - Hloc) @ P),
        Hjw_minus_Hloc_full=nrm(Hjw - Hloc),
        Hjw_imag=float(abs(Hjw.imag).max()),
    )

    M = lambda f: full.monomial(f)[0]                    # noqa: E731
    T1f, T1l = M(op_T1_f(ns)), M(op_T1_loc(ns))
    C = M(op_cph(ns))
    Rf, Rl = M(op_R_f(ns)), M(op_R_loc(ns))
    T2p = M(op_T2_paper(ns))
    Sf = (T1f @ C).tocsr()
    Sl = (T1l @ C).tocsr()
    dag = lambda A: A.conj().T.tocsr()                   # noqa: E731

    # --- how each generator acts on H and on the Gauss operators
    res["T1_f"] = dict(
        T1_Hjw_m0_T1dag_minus_Hjw_minus_m0=nrm(T1f @ Hjw @ dag(T1f) - Hjw_neg),
        comm_with_Hjw=nrm(T1f @ Hjw - Hjw @ T1f),
        maps_G_n_to_minus_G_n_plus_1=max(
            nrm(T1f @ Gd[n] @ dag(T1f) + Gd[(n + 1) % ns]) for n in range(ns)),
        phys_to_all_minus_sector=nrm(T1f @ P @ dag(T1f) - Pm),
    )
    res["C_ph"] = dict(
        C_Hjw_m0_C_minus_Hjw_minus_m0=nrm(C @ Hjw @ dag(C) - Hjw_neg),
        C_Hloc_m0_C_minus_Hloc_minus_m0=nrm(
            C @ Hloc @ dag(C) - full.pauli_sum(h_terms(ns, -m0, g2, eta, "loc"))),
        maps_G_n_to_minus_G_n=max(nrm(C @ Gd[n] @ dag(C) + Gd[n]) for n in range(ns)),
        C_squared_minus_1=nrm(C @ C - sp.identity(full.dim)),
    )
    res["S_f"] = dict(
        comm_Hjw_full_space=nrm(Sf @ Hjw - Hjw @ Sf),
        maps_G_n_to_G_n_plus_1=max(
            nrm(Sf @ Gd[n] @ dag(Sf) - Gd[(n + 1) % ns]) for n in range(ns)),
        comm_P=nrm(Sf @ P - P @ Sf),
    )
    res["S_loc"] = dict(
        comm_Hloc_on_phys=nrm(P @ (Sl @ Hloc - Hloc @ Sl) @ P),
        comm_Hloc_full_space=nrm(Sl @ Hloc - Hloc @ Sl),
        comm_Hjw_on_phys=nrm(P @ (Sl @ Hjw - Hjw @ Sl) @ P),
        comm_P=nrm(Sl @ P - P @ Sl),
        maps_G_n_to_G_n_plus_1=max(
            nrm(Sl @ Gd[n] @ dag(Sl) - Gd[(n + 1) % ns]) for n in range(ns)),
        without_Z0_comm_Hloc_on_phys=nrm(
            P @ ((M(cyc(ns, 1)) @ C) @ Hloc - Hloc @ (M(cyc(ns, 1)) @ C)) @ P),
    )
    # S_loc against S_f on the physical sector: equal up to a sign per Q
    D = (dag(Sf) @ Sl @ P).tocsr()
    dvals = D.diagonal()[phys]
    res["S_loc"]["Sf_dag_Sloc_on_phys_is_diagonal"] = nrm(D - sp.diags(D.diagonal()))
    res["S_loc"]["Sf_dag_Sloc_values_by_Q"] = {
        str(int(q)): sorted(set(np.round(dvals[(k[phys] - ns // 2) == q].real, 12).tolist()))
        for q in sorted(set((k[phys] - ns // 2).tolist()))}

    res["R_f"] = dict(
        comm_Hjw_full_space=nrm(Rf @ Hjw - Hjw @ Rf),
        maps_G_n_to_G_minus_n=max(
            nrm(Rf @ Gd[n] @ dag(Rf) - Gd[(-n) % ns]) for n in range(ns)),
        R_squared_minus_1=nrm(Rf @ Rf - sp.identity(full.dim)),
    )
    res["R_loc"] = dict(
        comm_Hloc_on_phys=nrm(P @ (Rl @ Hloc - Hloc @ Rl) @ P),
        comm_Hloc_full_space=nrm(Rl @ Hloc - Hloc @ Rl),
        comm_P=nrm(Rl @ P - P @ Rl),
        R_squared_minus_1=nrm(Rl @ Rl - sp.identity(full.dim)),
    )
    D = (dag(Rf) @ Rl @ P).tocsr()
    dvals = D.diagonal()[phys]
    res["R_loc"]["Rf_dag_Rloc_on_phys_is_diagonal"] = nrm(D - sp.diags(D.diagonal()))
    res["R_loc"]["Rf_dag_Rloc_values_by_Q"] = {
        str(int(q)): sorted(set(np.round(dvals[(k[phys] - ns // 2) == q].real, 12).tolist()))
        for q in sorted(set((k[phys] - ns // 2).tolist()))}
    # bond-centred reflection alone is not a symmetry (it exchanges sublattices)
    mpb = {mq(n, ns): mq(1 - n, ns) for n in range(ns)}
    mpb.update({lq(n, ns): lq(-n, ns) for n in range(ns)})
    Rb = M(lambda cc: (perm_bits(cc, mpb), np.ones(cc.shape, dtype=complex)))
    res["bond_reflection_alone"] = dict(
        maps_G_n_to_minus_G_1_minus_n=max(
            nrm(Rb @ Gd[n] @ dag(Rb) + Gd[(1 - n) % ns]) for n in range(ns)))

    res["T2_paper"] = dict(
        comm_Hloc_on_phys=nrm(P @ (T2p @ Hloc - Hloc @ T2p) @ P),
        comm_Hloc_full_space=nrm(T2p @ Hloc - Hloc @ T2p),
        comm_P=nrm(T2p @ P - P @ T2p),
    )

    # --- algebra on the physical sector
    I = sp.identity(full.dim, format="csr")
    Sl2 = (Sl @ Sl).tocsr()
    powS = I
    for _ in range(ns):
        powS = (powS @ Sl).tocsr()
    powT = I
    for _ in range(ns // 2):
        powT = (powT @ T2p).tocsr()
    Qd = sp.diags((k - ns // 2).astype(float)).tocsr()
    RSR = (Rl @ Sl @ dag(Rl)).tocsr()
    RS = (Rl @ Sl).tocsr()
    alg = dict(
        S2_minus_T2paper_on_phys=nrm((Sl2 - T2p) @ P),
        S2_plus_T2paper_on_phys=nrm((Sl2 + T2p) @ P),
        S2_minus_T2paper_full=nrm(Sl2 - T2p),
        Sf2_vs_T1f2=nrm(Sf @ Sf - T1f @ T1f),
        S_to_Ns_minus_1_on_phys=nrm((powS - I) @ P),
        S_to_Ns_plus_1_on_phys=nrm((powS + I) @ P),
        T2_to_Nx_minus_1_on_phys=nrm((powT - I) @ P),
        RSRdag_minus_Sdag_on_phys=nrm((RSR - dag(Sl)) @ P),
        RSRdag_plus_Sdag_on_phys=nrm((RSR + dag(Sl)) @ P),
        RS_squared_minus_1_on_phys=nrm((RS @ RS - I) @ P),
        RS_squared_plus_1_on_phys=nrm((RS @ RS + I) @ P),
        R_T2_Rdag_minus_T2dag_on_phys=nrm((Rl @ T2p @ dag(Rl) - dag(T2p)) @ P),
        S_Q_Sdag_plus_Q=nrm(Sl @ Qd @ dag(Sl) + Qd),
        R_Q_Rdag_minus_Q=nrm(Rl @ Qd @ dag(Rl) - Qd),
        S_real=float(abs(Sl.imag).max()), R_real=float(abs(Rl.imag).max()),
    )
    res["algebra"] = alg

    # --- transformation of local operators under S and R (on phys, H_loc form)
    def J0(n):
        return sp.diags(0.5 * ((-1) ** (n % ns) - (1 - 2 * bit(c, mq(n, ns)))).astype(float)).tocsr()

    def J1(b):
        return full.pauli_sum(cur_terms(ns, b % ns, eta, "loc"))

    def hop(b):
        return full.pauli_sum(hop_terms(ns, b % ns, 1.0, "loc"))

    def ex(n):
        return sp.diags((1 - 2 * bit(c, lq(n, ns))).astype(float)).tocsr()

    tr = {}
    tr["S_J0n_Sdag_plus_J0_n_plus_1"] = max(
        nrm((Sl @ J0(n) @ dag(Sl) + J0(n + 1)) @ P) for n in range(ns))
    tr["S_J1b_Sdag_plus_J1_b_plus_1"] = max(
        nrm((Sl @ J1(b) @ dag(Sl) + J1(b + 1)) @ P) for b in range(ns))
    tr["S_J1b_Sdag_minus_J1_b_plus_1"] = max(
        nrm((Sl @ J1(b) @ dag(Sl) - J1(b + 1)) @ P) for b in range(ns))
    tr["S_hop_b_Sdag_minus_hop_b_plus_1"] = max(
        nrm((Sl @ hop(b) @ dag(Sl) - hop(b + 1)) @ P) for b in range(ns))
    tr["S_sigx_n_Sdag_minus_sigx_n_plus_1"] = max(
        nrm((Sl @ ex(n) @ dag(Sl) - ex(n + 1)) @ P) for n in range(ns))
    tr["R_J0n_Rdag_minus_J0_minus_n"] = max(
        nrm((Rl @ J0(n) @ dag(Rl) - J0(-n)) @ P) for n in range(ns))
    tr["R_J1b_Rdag_plus_J1_minus_b_minus_1"] = max(
        nrm((Rl @ J1(b) @ dag(Rl) + J1(-b - 1)) @ P) for b in range(ns))
    tr["R_hop_b_Rdag_minus_hop_minus_b_minus_1"] = max(
        nrm((Rl @ hop(b) @ dag(Rl) - hop(-b - 1)) @ P) for b in range(ns))
    # staggered (mass) operator and total charge
    stag = sum(((-1) ** n) * (J0(n) - 0.5 * (-1) ** n * sp.identity(full.dim)) for n in range(ns))
    tr["S_mass_op_Sdag_minus_mass_op"] = nrm(Sl @ stag @ dag(Sl) - stag)
    res["transformations_on_phys"] = tr
    log(f"   S_loc: [H_loc,S] on phys {res['S_loc']['comm_Hloc_on_phys']:.1e}, "
        f"full space {res['S_loc']['comm_Hloc_full_space']:.2e}; "
        f"S^2 - T2 on phys {alg['S2_minus_T2paper_on_phys']:.1e}; "
        f"S^Ns -/+ 1: {alg['S_to_Ns_minus_1_on_phys']:.1e}/{alg['S_to_Ns_plus_1_on_phys']:.1e}")
    log(f"   R_loc: [H_loc,R] on phys {res['R_loc']['comm_Hloc_on_phys']:.1e}; "
        f"R S R^-1 -/+ S^-1: {alg['RSRdag_minus_Sdag_on_phys']:.1e}/"
        f"{alg['RSRdag_plus_Sdag_on_phys']:.1e}")
    return res


# ============================================================== Q=0 sector
def q0_codes(ns):
    """Codes of the G_n = +1, Q = 0 sector, enumerated from the Gauss law:
    e_n = e_{n-1} (-1)^n Z_n."""
    z = np.arange(1 << ns, dtype=np.int64)
    pc = np.zeros_like(z)
    for n in range(ns):
        pc += (z >> n) & 1
    z = z[pc == ns // 2]
    codes = []
    for h in (0, 1):
        code = np.zeros_like(z)
        e = np.full(z.shape, 1 - 2 * h, dtype=np.int64)       # e_0
        for n in range(ns):
            zn = (z >> n) & 1
            code |= zn << mq(n, ns)
            if n >= 1:
                e = e * ((-1) ** n) * (1 - 2 * zn)
            code |= ((1 - e) // 2) << lq(n, ns)
        codes.append(code)
    codes = np.concatenate(codes)
    for n in range(ns):
        assert np.all(gauss_diag(codes, ns, n) == 1)
    return codes


class Sector:
    def __init__(self, ns, coup=PROD):
        self.ns = ns
        m0, g2, eta = coup
        self.b = b = Basis(q0_codes(ns), ns)
        self.H = b.pauli_sum(h_terms(ns, m0, g2, eta, "loc"))
        assert abs(self.H.imag).max() < 1e-13
        self.H = self.H.real.tocsr()
        mono = lambda f: b.monomial(f, strict=True)[0]       # noqa: E731
        self.S = mono(compose(op_T1_loc(ns), op_cph(ns))).real.tocsr()
        self.R = mono(op_R_loc(ns)).real.tocsr()
        self.T2 = mono(op_T2_paper(ns)).real.tocsr()
        self.eta = eta

    def J0(self, n):
        ns = self.ns
        return 0.5 * ((-1) ** (n % ns) - (1 - 2 * bit(self.b.c, mq(n, ns)))).astype(float)

    def J1(self, bnd):
        return self.b.pauli_sum(cur_terms(self.ns, bnd % self.ns, self.eta, "loc"))

    def hop(self, bnd):
        return self.b.pauli_sum(hop_terms(self.ns, bnd % self.ns, 1.0, "loc"))

    def low(self, nlev):
        if self.b.dim <= 7000:
            w, v = np.linalg.eigh(self.H.toarray())
            return w[:nlev], v[:, :nlev]
        w, v = spla.eigsh(self.H, k=nlev, which="SA", tol=1e-13, ncv=max(3 * nlev, 60))
        o = np.argsort(w)
        return w[o], v[:, o]

    def resolve(self, w, v, tol=1e-7):
        """Simultaneous eigenvectors of H and S: (E, s, vecs)."""
        E, s, vecs = [], [], []
        i = 0
        while i < len(w):
            j = i + 1
            while j < len(w) and w[j] - w[i] < tol:
                j += 1
            blk = v[:, i:j]
            sb = blk.conj().T @ (self.S @ blk)
            ev, U = np.linalg.eig(sb)
            # S is unitary on the cluster: orthonormalize eigenvectors
            Uq, _ = np.linalg.qr(U)
            if j - i > 1 and np.abs(np.abs(ev) - 1).max() < 1e-6 \
                    and np.abs(Uq.conj().T @ sb @ Uq - np.diag(np.diag(Uq.conj().T @ sb @ Uq))).max() > 1e-8:
                # degenerate S eigenvalues inside the cluster: fall back to schur
                from scipy.linalg import schur
                Tm, Uq = schur(sb, output="complex")
            sb2 = Uq.conj().T @ sb @ Uq
            for m in range(j - i):
                E.append(w[i:j].mean())
                s.append(sb2[m, m])
                vecs.append(blk @ Uq[:, m])
            i = j
        return np.array(E), np.array(s), vecs


# ================================================================ part B
def part_B(ns):
    """Compare with htensor (GFSpace.translation, PhysicalBasis.reflection)
    and with the S of scripts/round2_mstar.py (logic reproduced here: site
    shift with particle-hole conjugation, signs fixed on a spanning tree of
    the hop graph)."""
    from scipy.sparse.csgraph import breadth_first_order
    from htensor import Z2Lattice
    from htensor.gaugefixed import PhysicalBasis
    from htensor.gf_engine import GFHamiltonian, GFSpace

    log(f"B: code comparison, N_s = {ns}")
    sec = Sector(ns)
    lat = Z2Lattice(ns, pbc=True)
    s = GFSpace(lat)
    # GF row -> my code -> my row
    code = np.zeros(s.dim, dtype=np.int64)
    for n in range(ns):
        code |= ((s.z >> n) & 1) << mq(n, ns)
        code |= ((1 - s.es[n].astype(np.int64)) // 2) << lq(n, ns)
    row, ok = sec.b.find(code)
    assert ok.all() and len(set(row.tolist())) == s.dim
    Pm = sp.coo_matrix((np.ones(s.dim), (row, np.arange(s.dim))),
                       shape=(s.dim, s.dim)).tocsr()       # mine <- gf
    to_mine = lambda A: (Pm @ A @ Pm.T).tocsr()          # noqa: E731
    Hc = GFHamiltonian(s, *PROD)
    dim = s.dim
    hopsum = sp.csr_matrix((dim, dim))
    for b in range(ns):
        I, J, sh, _ = s.bond_pairs(b)
        Mh = sp.coo_matrix((0.5 * sh.astype(float), (I, J)), shape=(dim, dim))
        hopsum = hopsum + (Mh + Mh.T)
    Hmat = (sp.diags(Hc.diag) + PROD[2] * hopsum).tocsr()
    res = dict(dim=int(dim), H_code_minus_H_mine=nrm(to_mine(Hmat) - sec.H))
    t, phi = s.translation()
    T2c = sp.coo_matrix((phi.astype(float), (t, np.arange(dim))), shape=(dim, dim)).tocsr()
    res["T2_code_minus_T2_paper"] = nrm(to_mine(T2c) - sec.T2)
    res["T2_code_minus_T2_paper_dagger"] = nrm(to_mine(T2c) - sec.T2.T)
    # round2_mstar S
    mask = (1 << ns) - 1
    zc = (~s.z) & mask
    z2 = ((zc << 1) | (zc >> (ns - 1))) & mask
    h2 = ((1 - s.es[ns - 1]) // 2).astype(np.int64)
    tt = s.lut[(z2 << 1) | h2]
    Pp = sp.coo_matrix((np.ones(dim), (tt, np.arange(dim))), shape=(dim, dim)).tocsr()
    Hp = (Pp @ hopsum @ Pp.T).tocsr()
    order, pred = breadth_first_order(abs(hopsum), 0, directed=False)
    o = order[1:]
    p = pred[o]
    ratio = np.asarray(hopsum[o, p]).ravel() / np.asarray(Hp[o, p]).ravel()
    d = np.zeros(dim)
    d[order[0]] = 1.0
    for j, pj, r in zip(o, p, ratio):
        d[j] = d[pj] * r
    Sc = (sp.diags(d) @ Pp).tocsr()
    res["S_code_minus_S_mine"] = nrm(to_mine(Sc) - sec.S)
    res["S_code_plus_S_mine"] = nrm(to_mine(Sc) + sec.S)
    # reflection: which variant does select_reflection pick, and is it mine
    pb = PhysicalBasis(lat)
    sel = np.flatnonzero(pb.q == 0)
    assert np.array_equal(pb.z[sel], s.z) and np.array_equal(pb.h[sel], s.h)
    variants = {}
    for shift in (0, 1, 2):
        for stag in (False, True):
            try:
                Rv = pb.reflection(shift, stag)[sel][:, sel].tocsr()
            except ValueError:
                variants[f"shift={shift},stag={stag}"] = "leaves the physical sector"
                continue
            inQ0 = float(abs(Rv).sum(axis=0).min())
            com = nrm(Rv @ Hmat - Hmat @ Rv)
            variants[f"shift={shift},stag={stag}"] = dict(
                maps_Q0_to_Q0=bool(inQ0 > 0.5), comm_H=com,
                minus_mine=nrm(to_mine(Rv) - sec.R), plus_mine=nrm(to_mine(Rv) + sec.R))
    res["reflection_variants"] = variants
    # stored tags
    try:
        dl = np.load(f"data/deep_levels_ns{ns}.npz")
        w, v = sec.low(40)
        E, sv, vecs = sec.resolve(w, v)
        # P = 0 states: T2 = 1
        tags = []
        r0 = None
        for e, x in zip(E, vecs):
            t2 = np.vdot(x, sec.T2 @ x)
            if abs(t2 - 1) < 1e-8:
                r = np.vdot(x, sec.R @ x).real
                if r0 is None:
                    r0 = r
                tags.append((float(e - E[0]), float(r / r0)))
        st = [(float(g), float(r * dl["refl"][0])) for g, r in zip(dl["gaps"], dl["refl"])
              if np.isfinite(r)]
        nmatch = min(len(tags), len(st), 12)
        res["deep_levels_refl_tags"] = dict(
            n_compared=nmatch,
            max_gap_diff=float(max(abs(tags[i][0] - st[i][0]) for i in range(nmatch))),
            max_R_diff=float(max(abs(tags[i][1] - st[i][1]) for i in range(nmatch))),
            mine=tags[:nmatch], stored=st[:nmatch])
    except FileNotFoundError:
        res["deep_levels_refl_tags"] = "no stored file"
    log(f"   H diff {res['H_code_minus_H_mine']:.1e}; T2_code - T2_paper "
        f"{res['T2_code_minus_T2_paper']:.1e}, - T2_paper^dag "
        f"{res['T2_code_minus_T2_paper_dagger']:.1e}; S_code -/+ mine "
        f"{res['S_code_minus_S_mine']:.1e}/{res['S_code_plus_S_mine']:.1e}")
    return res


# ================================================================ part C
def part_C(ns):
    log(f"C: eigenstates, N_s = {ns}")
    sec = Sector(ns)
    nx = ns // 2
    nlev = 1 + ns + 6
    w, v = sec.low(nlev + 6)
    E, sv, vecs = sec.resolve(w, v)
    res = dict(dim=int(sec.b.dim), e0=float(E[0]))
    res["checks"] = dict(
        comm_H_S=nrm(sec.H @ sec.S - sec.S @ sec.H),
        comm_H_R=nrm(sec.H @ sec.R - sec.R @ sec.H),
        S2_minus_T2=nrm(sec.S @ sec.S - sec.T2),
        RSRt_minus_St=nrm(sec.R @ sec.S @ sec.R.T - sec.S.T))
    s0 = sv[0]
    res["S_vacuum"] = [float(s0.real), float(s0.imag)]
    res["R_vacuum"] = float(np.vdot(vecs[0], sec.R @ vecs[0]).real)
    # the ns lowest excited levels: one-meson states
    band = []
    for i in range(1, 1 + ns):
        u = float(np.angle(sv[i] / s0))                 # S = s_vac e^{iu}
        k = float(np.angle(np.vdot(vecs[i], sec.T2 @ vecs[i])))
        band.append(dict(gap=float(E[i] - E[0]), u_S=u, k_T2=k,
                         abs_S=float(abs(sv[i]))))
    res["gap_to_next_level_above_band"] = float(E[1 + ns] - E[0])
    j_u = sorted(int(round(b_["u_S"] * ns / (2 * np.pi))) % ns for b_ in band)
    res["band_u_values_are_all_distinct_multiples_of_2pi_over_Ns"] = bool(j_u == list(range(ns)))
    res["band"] = sorted(band, key=lambda x: (x["u_S"] % (2 * np.pi)))
    # branch assignment by energy at fixed |k|: lower = M, upper = M'
    byk = {}
    for i in range(1, 1 + ns):
        kk = np.angle(np.vdot(vecs[i], sec.T2 @ vecs[i]))
        key = int(round(kk * nx / (2 * np.pi))) % nx
        byk.setdefault(key, []).append(i)
    rel = []
    td13 = []
    for key, idx in sorted(byk.items()):
        idx = sorted(idx, key=lambda i: E[i])
        if len(idx) != 2:
            continue
        iM, iMp = idx
        kk = 2 * np.pi * key / nx
        deg = abs(E[iM] - E[iMp]) < 1e-7
        uM = np.angle(sv[iM] / s0)
        uMp = np.angle(sv[iMp] / s0)
        rel.append(dict(k=kk, E_M=float(E[iM] - E[0]), E_Mp=float(E[iMp] - E[0]),
                        u_M=float(uM), u_Mp=float(uMp),
                        u_Mp_minus_u_M_mod_2pi=float((uMp - uM) % (2 * np.pi)),
                        degenerate=bool(deg)))
        xM, xMp = vecs[iM], vecs[iMp]
        SxM = sec.S @ xM
        td13.append(dict(
            k=kk,
            abs_Mp_S_M=float(abs(np.vdot(xMp, SxM))),
            abs_M_S_M=float(abs(np.vdot(xM, SxM))),
        ))
    res["branches"] = rel
    res["TD13_S_on_first_branch"] = td13

    # naive gauge-fixed shift: bare cyclic shift, returned to the G = +1
    # sector by sigma^z on the links of one parity
    T1bare = op_T1_loc(ns)
    naive = {}
    for par in (0, 1):
        try:
            A = sec.b.monomial(compose(op_links_z(ns, par), T1bare), strict=True)[0]
        except ValueError:
            naive[f"links_parity_{par}"] = "leaves the sector"
            continue
        rows = []
        Vb = np.array([vecs[i] for i in range(1, 1 + ns)]).T        # band states
        for key, idx in sorted(byk.items()):
            idx = sorted(idx, key=lambda i: E[i])
            if len(idx) != 2:
                continue
            iM, iMp = idx
            y = A @ vecs[iM]
            ov = np.abs(Vb.conj().T @ y) ** 2
            ovk = np.abs(np.array([np.vdot(vecs[iMp], y), np.vdot(vecs[iM], y)])) ** 2
            rows.append(dict(k=2 * np.pi * key / nx,
                             weight_on_Mp_same_k=float(ovk[0]),
                             weight_on_M_same_k=float(ovk[1]),
                             weight_on_whole_band=float(ov.sum()),
                             weight_on_vacuum=float(abs(np.vdot(vecs[0], y)) ** 2),
                             energy_expectation_gap=float(np.vdot(y, sec.H @ y).real - E[0])))
        naive[f"links_parity_{par}"] = dict(
            comm_with_H=nrm(A @ sec.H - sec.H @ A), rows=rows)
    res["TD13_naive_shift_with_link_fix"] = naive

    # what does connect the branches: operators odd under S at zero momentum
    J1tot = sum(sec.J1(b) for b in range(ns))
    hop_stag = sum(((-1) ** b) * sec.hop(b) for b in range(ns))
    conn = []
    for key, idx in sorted(byk.items()):
        idx = sorted(idx, key=lambda i: E[i])
        if len(idx) != 2:
            continue
        iM, iMp = idx
        row = dict(k=2 * np.pi * key / nx)
        for name, O in (("J1_total", J1tot), ("staggered_hop", hop_stag)):
            y = O @ vecs[iM]
            n2 = float(np.vdot(y, y).real)
            row[name] = dict(
                norm2=n2,
                frac_on_Mp=float(abs(np.vdot(vecs[iMp], y)) ** 2 / n2) if n2 > 1e-20 else None,
                frac_on_M=float(abs(np.vdot(vecs[iM], y)) ** 2 / n2) if n2 > 1e-20 else None)
        conn.append(row)
    res["operators_connecting_M_and_Mp_at_same_k"] = conn

    # densities acting on the vacuum: rho(p) = sum_n e^{-ipn} J0(n) creates
    # the band state with doubled-zone label fixed by S
    vac = vecs[0]
    dens = []
    for j in range(ns):
        p = 2 * np.pi * j / ns
        d = sum(np.exp(-1j * p * n) * sec.J0(n) for n in range(ns))
        y = d * vac
        y = y - vac * np.vdot(vac, y)
        n2 = float(np.vdot(y, y).real)
        if n2 < 1e-20:
            dens.append(dict(p=p, norm2=n2))
            continue
        ov = [abs(np.vdot(vecs[i], y)) ** 2 / n2 for i in range(1, 1 + ns)]
        im = int(np.argmax(ov))
        dens.append(dict(p=p, norm2=n2, band_fraction=float(sum(ov)),
                         top_state_gap=float(E[1 + im] - E[0]),
                         top_state_u_S=float(np.angle(sv[1 + im] / s0)),
                         top_state_fraction=float(ov[im])))
    res["density_on_vacuum"] = dens

    # exactness of the staggered matrix-element form: for S eigenstates
    # <b|J0(n)|a> = (-1)^n e^{i (u_a - u_b) n} <b|J0(0)|a>
    worst, scale = 0.0, 0.0
    for ia in range(1, 1 + ns):
        for ib in range(1, 1 + ns):
            m = np.array([np.vdot(vecs[ib], sec.J0(n) * vecs[ia]) for n in range(ns)])
            ph = sv[ia] / sv[ib]                         # e^{i(u_a - u_b)}
            # S J0(n) S^-1 = -J0(n+1)  =>  m[n+1] = -(s_b / s_a) ... determine both
            pred1 = m[0] * (-ph) ** np.arange(ns)
            pred2 = m[0] * (-np.conj(ph)) ** np.arange(ns)
            dev = min(np.abs(m - pred1).max(), np.abs(m - pred2).max())
            worst = max(worst, float(dev))
            scale = max(scale, float(np.abs(m).max()))
    res["staggered_matrix_element_form"] = dict(max_deviation=worst, max_element=scale)
    # diagonal element: <M(k)|J0(n)|M(k)> = (-1)^n A / N_s ... report A
    diag = []
    for i in range(1, 1 + ns):
        m = np.array([np.vdot(vecs[i], sec.J0(n) * vecs[i]).real
                      - np.vdot(vac, sec.J0(n) * vac).real for n in range(ns)])
        diag.append(dict(gap=float(E[i] - E[0]), u_S=float(np.angle(sv[i] / s0)),
                         J0_site0=float(m[0]), J0_site1=float(m[1]),
                         unit_cell_sum=float(m[0] + m[1]),
                         A_times=float(m[0] * nx)))
    res["diagonal_density_in_band_states"] = diag

    # P = 0 levels with (R, S) labels
    p0 = []
    r0 = res["R_vacuum"]
    for e, s_, x in zip(E, sv, vecs):
        if abs(np.vdot(x, sec.T2 @ x) - 1) < 1e-8:
            p0.append(dict(gap=float(e - E[0]), S=float((s_ / s0).real),
                           R=float(np.vdot(x, sec.R @ x).real / r0)))
    res["P0_levels"] = p0[:8]
    log(f"   band: {ns} levels, u distinct: "
        f"{res['band_u_values_are_all_distinct_multiples_of_2pi_over_Ns']}; "
        f"max |<M'|S|M>| = {max(t['abs_Mp_S_M'] for t in td13):.1e}; "
        f"staggered-form deviation {worst:.1e}")
    return res, (E, sv, vecs, sec)


def part_C_fullspace(ns):
    """Bare T1 on an exact one-meson eigenstate, in the full space."""
    log(f"C': bare shift in the full space, N_s = {ns}")
    m0, g2, eta = PROD
    sec = Sector(ns)
    w, v = sec.low(4)
    full = Basis(np.arange(1 << (2 * ns), dtype=np.int64), ns)
    psi = np.zeros(full.dim)
    psi[sec.b.c] = v[:, 1]                       # M(k = 0)
    vacf = np.zeros(full.dim)
    vacf[sec.b.c] = v[:, 0]
    Hjw = full.pauli_sum(h_terms(ns, m0, g2, eta, "jw"))
    Hneg = full.pauli_sum(h_terms(ns, -m0, g2, eta, "jw"))
    T1 = full.monomial(op_T1_f(ns))[0]
    c = full.c
    phys = np.ones(c.shape, dtype=bool)
    allm = np.ones(c.shape, dtype=bool)
    for n in range(ns):
        g = gauss_diag(c, ns, n)
        phys &= g == 1
        allm &= g == -1
    y = T1 @ psi
    out = dict(
        check_M_is_eigenstate_of_Hjw=float(np.linalg.norm(Hjw @ psi - w[1] * psi)),
        weight_of_T1_M_in_physical_sector=float(np.linalg.norm(y[phys]) ** 2),
        weight_of_T1_M_in_all_G_minus_sector=float(np.linalg.norm(y[allm]) ** 2),
        residual_as_eigenstate_of_H_at_minus_m0=float(np.linalg.norm(Hneg @ y - w[1] * y)),
        residual_as_eigenstate_of_H_at_plus_m0=float(np.linalg.norm(Hjw @ y - w[1] * y)),
        energy_expectation_in_H_plus_m0_minus_E0=float(np.vdot(y, Hjw @ y).real - w[0]),
    )
    # lowest levels of H(+m0) inside the all-minus sector, for reference
    idx = np.flatnonzero(allm & (popcount_matter(c, ns) == ns // 2))
    Hs = Hjw[idx][:, idx]
    ws = np.linalg.eigvalsh(Hs.toarray().real) if len(idx) <= 3000 else \
        np.sort(spla.eigsh(Hs.real, k=4, which="SA")[0])
    out["lowest_levels_of_H_plus_m0_in_all_G_minus_sector_minus_E0"] = [
        float(x - w[0]) for x in ws[:4]]
    return out


# ==================================================================== main
if __name__ == "__main__":
    OUT["A_full_space"] = {str(ns): part_A(ns) for ns in (8, 10)}
    OUT["B_code_comparison"] = {str(ns): part_B(ns) for ns in (8, 10, 12)}
    OUT["C_eigenstates"] = {}
    bands = {}
    for ns in (8, 10, 12, 14, 16):
        r, (E, sv, vecs, sec) = part_C(ns)
        OUT["C_eigenstates"][str(ns)] = r
        bands[ns] = [(b["u_S"], b["gap"]) for b in r["band"]]
        del vecs, sec
    OUT["C_bare_T1_full_space"] = {str(ns): part_C_fullspace(ns) for ns in (8, 10)}

    # one dispersion over the doubled zone: cosine series through the
    # N_s = 16 band (in the continuity variable x = u_S + pi, x = 0 at M)
    def series(ns):
        u = np.array([b[0] for b in bands[ns]])
        g = np.array([b[1] for b in bands[ns]])
        x = (u + np.pi) % (2 * np.pi)
        x = np.where(x > np.pi + 1e-9, 2 * np.pi - x, x)
        xs, idx = np.unique(np.round(x, 9), return_index=True)
        return xs, g[idx]
    xs, gs = series(16)
    nn = np.arange(len(xs))
    coef = np.linalg.solve(np.cos(np.outer(xs, nn)), gs)
    chk = {}
    for ns in (10, 12, 14):
        x2, g2_ = series(ns)
        chk[str(ns)] = float(np.abs(np.cos(np.outer(x2, nn)) @ coef - g2_).max())
    OUT["doubled_zone_dispersion"] = dict(
        cos_coefficients_from_Ns16=coef.tolist(),
        max_deviation_at_other_volumes=chk,
        E_at_x0=float(coef.sum()), E_at_xpi=float(coef @ ((-1.0) ** nn)))
    # --- link-corrected shift (the Z2 analogue of Dempsey et al.,
    # arXiv:2206.05308, Eqs. (Translation), (LnChange)): A = W T1 with W the
    # product of sigma^z on the links of one parity.  A H(m0) A^dag - H(m0)
    # = m0 * X + Y with X, Y fixed operators; is there an m0 where it vanishes?
    ms = {}
    for ns in (8, 10):
        s1 = Sector(ns, (1.0, PROD[1], PROD[2]))
        s0 = Sector(ns, (0.0, PROD[1], PROD[2]))
        row = {}
        for par in (0, 1):
            A = s0.b.monomial(compose(op_links_z(ns, par), op_T1_loc(ns)), strict=True)[0]
            D0 = (A @ s0.H @ A.conj().T - s0.H).toarray()        # Y
            D1 = (A @ s1.H @ A.conj().T - s1.H).toarray() - D0   # X
            m_best = -float(np.real(np.vdot(D1, D0)) / np.real(np.vdot(D1, D1)))
            resid = np.linalg.norm(D0 + m_best * D1) / np.linalg.norm(D0)
            # same question on the low-energy subspace is not asked: this is
            # the operator statement
            row[f"links_parity_{par}"] = dict(
                best_m0=m_best, relative_residual_at_best_m0=float(resid),
                norm_Y=float(np.linalg.norm(D0)), norm_X=float(np.linalg.norm(D1)))
        ms[str(ns)] = row
    OUT["link_corrected_shift_mass_scan"] = ms

    # --- the staggered diagonal matrix element is the scalar charge:
    # N_s <k|J0(0)|k>_conn = dE(k)/dm0 (Hellmann-Feynman), central difference
    hf = {}
    for ns in (10, 12):
        h = 1e-4
        gaps = []
        for dm in (-h, h):
            sec = Sector(ns, (PROD[0] + dm, PROD[1], PROD[2]))
            w, v = sec.low(4)
            gaps.append((w[1] - w[0], w[2] - w[0] if ns else None))
        dM = (gaps[1][0] - gaps[0][0]) / (2 * h)
        r = OUT["C_eigenstates"][str(ns)]["diagonal_density_in_band_states"][0]
        hf[str(ns)] = dict(dM_dm0_finite_difference=float(dM),
                           Ns_times_J0_site0_conn=float(r["J0_site0"] * ns),
                           A_kk_at_k0=float(r["A_times"]))
    OUT["scalar_charge_check"] = hf
    with open("data/round3_symmetries.json", "w") as f:
        json.dump(OUT, f, indent=1)
    log("wrote data/round3_symmetries.json")


# ------------------------------------------------------------------ addendum
def trotter_symmetry(ns=8, dts=(0.5, 0.25, 0.125)):
    """Which symmetries does the second-order step of the paper,
    U = U_d(dt/2) U_e(dt/2) U_o(dt) U_e(dt/2) U_d(dt/2), preserve?  T2 maps
    even bonds to even bonds; S and the site-centred R exchange even and odd
    bonds.  Dense, Q = 0 sector."""
    from scipy.linalg import expm
    m0, g2, eta = PROD
    sec = Sector(ns)
    b = sec.b
    d_terms = [({lq(n, ns): "X"}, g2 / 2) for n in range(ns)] \
        + [({mq(n, ns): "Z"}, -(m0 / 2) * (-1) ** n) for n in range(ns)]
    Hd = b.pauli_sum(d_terms).toarray()
    He = sum(b.pauli_sum(hop_terms(ns, bb, eta, "loc")) for bb in range(0, ns, 2)).toarray()
    Ho = sum(b.pauli_sum(hop_terms(ns, bb, eta, "loc")) for bb in range(1, ns, 2)).toarray()
    S, R, T2 = sec.S.toarray(), sec.R.toarray(), sec.T2.toarray()
    out = {}
    for dt in dts:
        U = expm(-0.5j * dt * Hd) @ expm(-0.5j * dt * He) @ expm(-1j * dt * Ho) \
            @ expm(-0.5j * dt * He) @ expm(-0.5j * dt * Hd)
        out[str(dt)] = dict(
            comm_U_T2=float(np.linalg.norm(U @ T2 - T2 @ U, 2)),
            comm_U_S=float(np.linalg.norm(U @ S - S @ U, 2)),
            comm_U_R=float(np.linalg.norm(U @ R - R @ U, 2)),
            comm_U_RS=float(np.linalg.norm(U @ (R @ S) - (R @ S) @ U, 2)),
            S_U_Sdag_equals_step_with_e_o_swapped=float(np.linalg.norm(
                S @ U @ S.T - expm(-0.5j * dt * Hd) @ expm(-0.5j * dt * Ho) @ expm(-1j * dt * He)
                @ expm(-0.5j * dt * Ho) @ expm(-0.5j * dt * Hd), 2)))
    return out


if __name__ == "__main__":
    OUT["trotter_step_symmetry_Ns8"] = trotter_symmetry()
    with open("data/round3_symmetries.json", "w") as f:
        json.dump(OUT, f, indent=1)
    log("trotter_step_symmetry: " + json.dumps(OUT["trotter_step_symmetry_Ns8"]))
